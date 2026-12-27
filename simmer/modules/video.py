from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

from simmer.modules.adapter import BaseAdapter, init_named_adapters
from simmer.modules.siglip import load_siglip2_params
from simmer.modules.types import AdaptedEncoderOutput, EncoderOutput, PatchVideoInput
from simmer.modules.vit.conditioned_vit import ImageConditionedVideoViT
from simmer.modules.vit.patch_embed import build_spatial_coords_jax


class VideoViTModel:
    """Video encoder: a spatiotemporal ViT conditioned on a frozen SigLIP2 image encoder."""

    def __init__(
        self,
        backbone: str = "fast_cond_vit",
        vit_patch_size_t: int = 1,
        vit_patch_size_h: int = 16,
        vit_patch_size_w: int = 16,
        vit_embed_dim: int = 768,
        vit_depth: int = 12,
        vit_num_heads: int = 12,
        vit_mlp_ratio: float = 4.0,
        vit_qk_norm: bool = True,
        vit_dropout_rate: float = 0.0,
        vit_attention_backend: Literal["dense", "gather_dense"] = "dense",
        vit_pack_kwargs: dict[str, Any] | None = None,
        backbone_kwargs: dict[str, Any] | None = None,
        image_backbone_checkpoint: str = "auto",
        init_num_frames: int = 8,
        init_height: int = 256,
        init_width: int = 256,
    ) -> None:
        """Build the backbone, initialize its parameters and load the pretrained image encoder.

        Args:
            backbone: Only ``"fast_cond_vit"`` is supported.
            vit_patch_size_t: Only 1 is supported.
            vit_patch_size_h: Patch height in pixels.
            vit_patch_size_w: Patch width in pixels.
            vit_embed_dim: ViT token dimension.
            vit_depth: Number of transformer blocks.
            vit_num_heads: Number of attention heads.
            vit_mlp_ratio: Ratio of the MLP hidden dimension to the token dimension.
            vit_qk_norm: Whether to normalize queries and keys before attention.
            vit_dropout_rate: Dropout rate of the MLPs.
            vit_attention_backend: ``"dense"``, or ``"gather_dense"`` to drop the masked tokens.
            vit_pack_kwargs: ``num_kept``, the number of tokens that ``"gather_dense"`` keeps.
            backbone_kwargs: More arguments of ``ImageConditionedVideoViT``.
            image_backbone_checkpoint: Only ``"auto"`` is supported, the official SigLIP2 weights.
            init_num_frames: Number of frames of a training video, sets the temporal scale of the positions.
            init_height: Frame height of a training video in pixels.
            init_width: Frame width of a training video in pixels.
        """
        if backbone != "fast_cond_vit" or vit_patch_size_t != 1 or image_backbone_checkpoint != "auto":
            raise ValueError("Unsupported video backbone, temporal patch size or image encoder checkpoint")

        grid_h, grid_w = init_height // vit_patch_size_h, init_width // vit_patch_size_w
        self._vit = ImageConditionedVideoViT(
            rope_base_grid_t=init_num_frames,
            rope_base_grid_h=grid_h,
            rope_base_grid_w=grid_w,
            patch_size_h=vit_patch_size_h,
            patch_size_w=vit_patch_size_w,
            embed_dim=vit_embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            mlp_ratio=vit_mlp_ratio,
            qk_norm=vit_qk_norm,
            dropout_rate=vit_dropout_rate,
            attention_backend=vit_attention_backend,
            num_kept=(vit_pack_kwargs or {}).get("num_kept"),
            **(backbone_kwargs or {}),
        )

        params: Any = self._vit.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, init_num_frames, grid_h * grid_w, vit_patch_size_h, vit_patch_size_w, 3)),
            spatial_coords=build_spatial_coords_jax(grid_h, grid_w)[None],
        )["params"]
        siglip2_params = load_siglip2_params(self._vit.image_encoder_variant)
        if jax.tree.map(np.shape, siglip2_params) != jax.tree.map(np.shape, params["image_encoder"]):
            raise ValueError("The SigLIP2 weights do not match the image encoder")
        self._params = jax.tree.map(np.asarray, {**params, "image_encoder": siglip2_params})

    @property
    def params(self) -> dict[str, Any]:
        """The parameter tree ``{"encoder": ...}``."""
        return {"encoder": self._params}

    def encode(
        self,
        params: jt.PyTree[jax.typing.ArrayLike],
        video_input: PatchVideoInput,
        rng: jax.Array | None = None,
        train: bool = False,
    ) -> EncoderOutput:
        """Encode video patches into token features.

        Args:
            params: Parameter tree containing the ``"encoder"`` subtree.
            video_input: Video patches with masks and coordinates.
            rng: Unused.
            train: Whether to run in training mode.

        Returns:
            output: Features ``[B, N, D]``, with an all-ones token mask if the masked tokens were dropped.
        """
        del rng
        features: Any = self._vit.apply(
            {"params": params["encoder"]},
            video_input.video,
            spatial_coords=video_input.spatial_coords,
            token_mask=video_input.token_mask,
            padding_mask=video_input.padding_mask,
            positions_t=video_input.positions_t,
            deterministic=not train,
            force_dense=video_input.force_dense,
        )
        dropped = video_input.token_mask is not None and video_input.token_mask.shape != features.shape[:2]
        return EncoderOutput(
            features=features, token_mask=jnp.ones(features.shape[:2], dtype=jnp.bool_) if dropped else None
        )


class AdaptedVideoModel:
    """Wrap a video encoder with named adapters.

    The parameter tree is the tree of the encoder with an additional ``"adapters"`` subtree ``{name: ...}``.
    """

    def __init__(self, base: VideoViTModel, adapters: dict[str, BaseAdapter]) -> None:
        """Store the encoder and initialize the parameters of the adapters."""
        self._base = base
        self._adapters = adapters
        self._adapter_params = init_named_adapters(adapters)

    @property
    def params(self) -> dict[str, Any]:
        """The parameter tree ``{"encoder": ..., "adapters": ...}``."""
        return {**self._base.params, "adapters": self._adapter_params}

    def encode(
        self,
        params: jt.PyTree[jax.typing.ArrayLike],
        video_input: PatchVideoInput,
        rng: jax.Array | None = None,
        train: bool = False,
    ) -> AdaptedEncoderOutput:
        """Encode video and apply all adapters.

        Args:
            params: Parameter tree with the ``"encoder"`` and ``"adapters"`` subtrees.
            video_input: Video patches with masks and coordinates.
            rng: Optional PRNG key, forwarded to the encoder.
            train: Whether to run in training mode.

        Returns:
            output: The embeddings of every adapter, the features of the encoder and their mask.
        """
        out = self._base.encode(params, video_input, rng, train)
        mask = out.token_mask if out.token_mask is not None else video_input.token_mask
        embeddings: dict[str, Any] = {
            name: adapter.apply({"params": params["adapters"][name]}, out.features, token_mask=mask)
            for name, adapter in self._adapters.items()
        }
        return AdaptedEncoderOutput(embeddings=embeddings, features=out.features, token_mask=out.token_mask)
