from __future__ import annotations

from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import linen as nn

from simmer.modules.siglip import SIGLIP2_CONFIGS, SigLIPViT
from simmer.modules.vit.attention import Attention, RMSNorm, RopeFn
from simmer.modules.vit.mlp import SiGLUMLP
from simmer.modules.vit.packing import gather_kept_tokens, make_attention_mask, scatter_kept_tokens
from simmer.modules.vit.patch_embed import PatchEmbed3D
from simmer.modules.vit.rope import apply_rope, build_rope_3d_cache


def _adaln_bias_init(key: jax.Array, shape: tuple[int, ...], dtype: Any = jnp.float32) -> jax.Array:
    """Initialize the AdaLN offsets to identity modulation: zero scales and shifts, unit gates."""
    del key
    zeros, ones = jnp.zeros(shape[0] // 6, dtype=dtype), jnp.ones(shape[0] // 6, dtype=dtype)
    return jnp.concatenate([zeros, zeros, ones, zeros, zeros, ones])  # (scale, shift, gate) for attention and MLP


def _encode_keyframes(
    video: jt.Float[jax.Array, "B T N ps_h ps_w C"],
    image_encoder: SigLIPViT,
    spatial_coords: jt.Float[jax.Array, "B N 2"],
    keyframe_interval: int,
    freeze_image_encoder: bool,
    padding_mask: jt.Bool[jax.Array, "B N"] | None = None,
) -> jt.Float[jax.Array, "B TN D_img"]:
    """Encode every ``keyframe_interval``-th frame and give each frame the image tokens of its nearest keyframe."""
    B, T, N = video.shape[:3]
    keyframes = jnp.arange(0, T, keyframe_interval)
    K = len(keyframes)

    images = video[:, keyframes].reshape(B * K, *video.shape[2:]) * 2.0 - 1.0  # SigLIP2 expects [-1, 1]
    tokens = image_encoder(
        images,
        spatial_coords=jnp.repeat(spatial_coords, K, axis=0),
        padding_mask=jnp.repeat(padding_mask, K, axis=0) if padding_mask is not None else None,
    )
    if freeze_image_encoder:
        tokens = jax.lax.stop_gradient(tokens)

    nearest = jnp.argmin(jnp.abs(jnp.arange(T)[:, None] - keyframes[None, :]), axis=-1)
    return tokens.reshape(B, K, N, -1)[:, nearest].reshape(B, T * N, -1)


class ModulatedTransformerBlock(nn.Module):
    """Pre-norm transformer block with shared-AdaLN modulation plus a learnable per-block offset.

    Attributes:
        dim: Token embedding dimension.
        num_heads: Number of attention heads.
        mlp_hidden_dim: Hidden dimension of the SiGLU MLP.
        qk_norm: Whether to apply query/key normalization in attention.
        dropout_rate: Dropout probability applied in the MLP.
    """

    dim: int
    num_heads: int
    mlp_hidden_dim: int
    qk_norm: bool = True
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(
        self,
        x: jt.Float[jax.Array, "B N D"],
        shared_mod: jt.Float[jax.Array, "B N sixD"],
        rope_fn: RopeFn,
        mask: jt.Bool[jax.Array, "B 1 1 N"] | None = None,
        deterministic: bool = True,
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply attention, then the MLP, each scaled, shifted and gated by the modulation."""
        offset = self.param("adaln_offset", _adaln_bias_init, (6 * self.dim,))
        scale1, shift1, gate1, scale2, shift2, gate2 = jnp.split(shared_mod + offset, 6, axis=-1)

        h = (1 + scale1) * RMSNorm(name="attn_norm")(x) + shift1
        h = Attention(dim=self.dim, num_heads=self.num_heads, qk_norm=self.qk_norm, name="attn")(h, rope_fn, mask)
        x = x + gate1 * h

        h = (1 + scale2) * RMSNorm(name="mlp_norm")(x) + shift2
        h = SiGLUMLP(dim=self.dim, hidden_dim=self.mlp_hidden_dim, dropout_rate=self.dropout_rate, name="mlp")(
            h, deterministic=deterministic
        )
        return x + gate2 * h


class ImageConditionedVideoViT(nn.Module):
    """Encode video with a ViT conditioned on the tokens of a frozen image encoder.

    Every frame is encoded by SigLIP2. A lightweight spatiotemporal ViT over the raw patches is modulated by these
    image tokens (one shared AdaLN projection, PixArt-alpha style), and its gated output is added to them.

    Attributes:
        rope_base_grid_t: Number of frames at training time.
        rope_base_grid_h: Grid height at training time.
        rope_base_grid_w: Grid width at training time.
        patch_size_h: Patch height.
        patch_size_w: Patch width.
        embed_dim: Token dimension of the ViT.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_ratio: Ratio of MLP hidden dim to embedding dim.
        qk_norm: Whether to apply query/key normalization in attention.
        dropout_rate: Dropout probability applied in the MLP.
        preserve_cond_dim: If the image tokens are wider than ``embed_dim``, keep their dimension and project the output
            of the ViT to it, instead of projecting the image tokens down.
        image_encoder_variant: SigLIP2 variant.
        keyframe_interval: Stride between the frames given to the image encoder.
        freeze_image_encoder: Whether to stop gradients through the image encoder.
        attention_backend: ``"gather_dense"`` drops the masked tokens before the transformer, ``"dense"`` keeps them
            and masks them in attention.
        num_kept: Number of kept tokens per video, required by ``"gather_dense"`` if there is a token mask.
        return_gathered: With ``"gather_dense"``, return only the kept tokens instead of the full sequence with zeros.
    """

    rope_base_grid_t: int
    rope_base_grid_h: int
    rope_base_grid_w: int

    patch_size_h: int = 16
    patch_size_w: int = 16

    embed_dim: int = 768
    depth: int = 8
    num_heads: int = 12
    mlp_ratio: float = 8.0 / 3.0
    qk_norm: bool = True
    dropout_rate: float = 0.0

    preserve_cond_dim: bool = False
    image_encoder_variant: str = "SigLIP2-B/16-256"
    keyframe_interval: int = 1
    freeze_image_encoder: bool = True

    attention_backend: Literal["dense", "gather_dense"] = "dense"
    num_kept: int | None = None
    return_gathered: bool = True

    @nn.compact
    def __call__(
        self,
        video: jt.Float[jax.Array, "B T N ps_h ps_w C"],
        spatial_coords: jt.Float[jax.Array, "B N 2"],
        token_mask: jt.Bool[jax.Array, "B TN"] | None = None,
        padding_mask: jt.Bool[jax.Array, "B N"] | None = None,
        positions_t: jt.Float[jax.Array, "B T"] | None = None,
        deterministic: bool = True,
        force_dense: bool = False,
    ) -> jt.Float[jax.Array, "B N_out D"]:
        """Encode video patches.

        Args:
            video: Pixel patches in ``[0, 1]``.
            spatial_coords: Half-pixel-center normalized (y, x) coordinates of the patches of a frame.
            token_mask: Optional mask, True = keep.
            padding_mask: Optional spatial padding mask, True = valid.
            positions_t: Temporal positions of the frames. Default: evenly spaced from 0 to 1.
            deterministic: If True, disable dropout.
            force_dense: Never drop tokens, whatever the attention backend.

        Returns:
            tokens: ``T * N`` token embeddings per video, or ``num_kept`` if the masked tokens are dropped.
        """
        B, T, N = video.shape[:3]
        x = PatchEmbed3D(self.patch_size_h, self.patch_size_w, self.embed_dim, name="patch_embed")(video)

        image_encoder = SigLIPViT(**SIGLIP2_CONFIGS[self.image_encoder_variant], name="image_encoder")
        cond = _encode_keyframes(
            video, image_encoder, spatial_coords, self.keyframe_interval, self.freeze_image_encoder, padding_mask
        )
        cond_dim = cond.shape[-1]
        project_output = self.preserve_cond_dim and cond_dim != self.embed_dim
        if cond_dim != self.embed_dim and not project_output:
            cond = nn.Dense(self.embed_dim, kernel_init=nn.initializers.xavier_uniform(), name="cond_proj")(cond)

        if positions_t is None:
            positions_t = jnp.broadcast_to(jnp.arange(T, dtype=jnp.float32) / max(T - 1, 1), (B, T))
        cos, sin = jax.vmap(
            lambda pos_t, coords: build_rope_3d_cache(
                pos_t,
                coords,
                self.embed_dim // self.num_heads,
                self.rope_base_grid_t,
                self.rope_base_grid_h,
                self.rope_base_grid_w,
            )
        )(positions_t, spatial_coords)

        attn_mask = kept_indices = None
        full_cond = cond
        if token_mask is not None and self.attention_backend == "gather_dense" and not force_dense:
            if self.num_kept is None:
                raise ValueError("num_kept must be set for the gather_dense attention backend")
            x, kept_indices = gather_kept_tokens(x, token_mask, self.num_kept)
            cond, cos, sin = (y[jnp.arange(B)[:, None], kept_indices] for y in (cond, cos, sin))
        elif token_mask is not None:
            attn_mask = make_attention_mask(token_mask)

        # zero init: the blocks start with identity modulation
        shared_mod = nn.Dense(6 * self.embed_dim, kernel_init=nn.initializers.zeros, name="shared_adaln_proj")(cond)
        for i in range(self.depth):
            x = ModulatedTransformerBlock(
                dim=self.embed_dim,
                num_heads=self.num_heads,
                mlp_hidden_dim=int(self.embed_dim * self.mlp_ratio),
                qk_norm=self.qk_norm,
                dropout_rate=self.dropout_rate,
                name=f"block_{i}",
            )(x, shared_mod, partial(apply_rope, cos=cos, sin=sin), attn_mask, deterministic)
        x = RMSNorm(name="final_norm")(x)

        if kept_indices is not None and not self.return_gathered:
            x, cond = scatter_kept_tokens(x, kept_indices, T * N), full_cond
        if project_output:
            x = nn.Dense(cond_dim, kernel_init=nn.initializers.xavier_uniform(), name="out_proj")(x)
        output_gate = self.param("output_gate", nn.initializers.constant(0.1), (x.shape[-1],))
        return cond + output_gate * x
