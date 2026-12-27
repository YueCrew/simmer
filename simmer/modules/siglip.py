from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from flax import linen as nn
from flax.traverse_util import unflatten_dict

from simmer.modules.constants import PADDING_COORD
from simmer.modules.vit.packing import make_attention_mask

logger = logging.getLogger(__name__)

SIGLIP2_CONFIGS: dict[str, dict[str, Any]] = {
    "SigLIP2-B/16-256": dict(width=768, depth=12, num_heads=12, mlp_dim=3072, patch_size=16, image_size=256),
    "SigLIP2-L/16-256": dict(width=1024, depth=24, num_heads=16, mlp_dim=4096, patch_size=16, image_size=256),
    "SigLIP2-g/16-256": dict(width=1536, depth=40, num_heads=16, mlp_dim=6144, patch_size=16, image_size=256),
}

# official weights, released with big_vision
_SIGLIP2_URL = "https://storage.googleapis.com/big_vision/siglip2/"
_SIGLIP2_FILES: dict[str, str] = {
    "SigLIP2-B/16-256": "siglip2_b16_256.npz",
    "SigLIP2-L/16-256": "siglip2_l16_256.npz",
    "SigLIP2-g/16-256": "siglip2_g-opt16_256.npz",
}


class SigLIPMlpBlock(nn.Module):
    """Two-layer GELU MLP.

    Attributes:
        mlp_dim: MLP hidden dimension.
    """

    mlp_dim: int

    @nn.compact
    def __call__(self, x: jt.Float[jax.Array, "B N D"]) -> jt.Float[jax.Array, "B N D"]:
        """Apply the MLP."""
        h = nn.gelu(nn.Dense(self.mlp_dim, name="Dense_0")(x))
        return nn.Dense(x.shape[-1], name="Dense_1")(h)


class SigLIPEncoderBlock(nn.Module):
    """Pre-norm transformer block.

    Attributes:
        num_heads: Number of attention heads.
        mlp_dim: MLP hidden dimension.
    """

    num_heads: int
    mlp_dim: int

    @nn.compact
    def __call__(
        self, x: jt.Float[jax.Array, "B N D"], mask: jt.Bool[jax.Array, "B 1 1 N"] | None = None
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply self-attention, then the MLP."""
        y = nn.LayerNorm(name="LayerNorm_0")(x)
        y = nn.MultiHeadDotProductAttention(num_heads=self.num_heads, name="MultiHeadDotProductAttention_0")(
            y, y, mask=mask
        )
        x = x + cast(jax.Array, y)
        y = nn.LayerNorm(name="LayerNorm_1")(x)
        return x + SigLIPMlpBlock(mlp_dim=self.mlp_dim, name="MlpBlock_0")(y)


class SigLIPEncoder(nn.Module):
    """Stack of transformer blocks with a final LayerNorm.

    Attributes:
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_dim: MLP hidden dimension.
    """

    depth: int
    num_heads: int
    mlp_dim: int

    @nn.compact
    def __call__(
        self, x: jt.Float[jax.Array, "B N D"], mask: jt.Bool[jax.Array, "B 1 1 N"] | None = None
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply all blocks and the final LayerNorm."""
        for i in range(self.depth):
            x = SigLIPEncoderBlock(num_heads=self.num_heads, mlp_dim=self.mlp_dim, name=f"encoderblock_{i}")(x, mask)
        return nn.LayerNorm(name="encoder_norm")(x)


class SigLIPViT(nn.Module):
    """SigLIP2 image encoder without pooling head. The parameter names are those of big_vision.

    Attributes:
        patch_size: Spatial patch size (square patches).
        width: Token dimension.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_dim: MLP hidden dimension.
        image_size: Training resolution, sets the size of the learned positional embedding.
    """

    patch_size: int
    width: int
    depth: int
    num_heads: int
    mlp_dim: int
    image_size: int

    @nn.compact
    def __call__(
        self,
        patches: jt.Float[jax.Array, "B N ps ps C"],
        spatial_coords: jt.Float[jax.Array, "B N 2"],
        padding_mask: jt.Bool[jax.Array, "B N"] | None = None,
    ) -> jt.Float[jax.Array, "B N D"]:
        """Encode image patches into token embeddings.

        Args:
            patches: Pixel patches in ``[-1, 1]``.
            spatial_coords: Half-pixel-center normalized (y, x) coordinates of the patches.
            padding_mask: Optional mask, True = valid patch.

        Returns:
            tokens: One token per patch.
        """
        ps = self.patch_size
        b, n = patches.shape[:2]
        x = nn.Conv(self.width, kernel_size=(ps, ps), strides=(ps, ps), padding="VALID", name="embedding")(
            patches.reshape(b * n, *patches.shape[2:])
        ).reshape(b, n, self.width)

        grid = self.image_size // ps
        pos_emb = self.param("pos_embedding", nn.initializers.normal(stddev=0.02), (1, grid * grid, self.width))
        pos_2d = pos_emb.reshape(grid, grid, self.width)
        x = x + jax.vmap(lambda coords: _sample_pos_embedding(pos_2d, coords))(spatial_coords)

        mask = make_attention_mask(padding_mask) if padding_mask is not None else None
        return SigLIPEncoder(self.depth, self.num_heads, self.mlp_dim, name="Transformer")(x, mask)


def _sample_pos_embedding(
    pos_2d: jt.Float[jax.Array, "grid grid D"], spatial_coords: jt.Float[jax.Array, "N 2"]
) -> jt.Float[jax.Array, "N D"]:
    """Sample a learned 2D positional embedding bilinearly.

    Args:
        pos_2d: Positional embedding of a square grid.
        spatial_coords: Normalized (y, x) coordinates in (0, 1), or ``PADDING_COORD`` for padding tokens.

    Returns:
        pos: Positional embedding of every token, zero for padding tokens.
    """
    grid = pos_2d.shape[0]
    yx = jnp.clip(spatial_coords * grid - 0.5, 0, grid - 1)
    y0, x0 = jnp.floor(yx).astype(jnp.int32).T
    y1, x1 = jnp.minimum(y0 + 1, grid - 1), jnp.minimum(x0 + 1, grid - 1)
    wy, wx = (yx - jnp.floor(yx)).T[..., None]
    pos = (
        (1 - wy) * (1 - wx) * pos_2d[y0, x0]
        + (1 - wy) * wx * pos_2d[y0, x1]
        + wy * (1 - wx) * pos_2d[y1, x0]
        + wy * wx * pos_2d[y1, x1]
    )
    is_padding = (spatial_coords == PADDING_COORD).all(axis=-1, keepdims=True)
    return jnp.where(is_padding, 0.0, pos)


def load_siglip2_params(variant: str) -> dict[str, Any]:
    """Load the official SigLIP2 image encoder weights, downloaded to ``~/.cache/simmer/siglip2`` on first use.

    Args:
        variant: A key of ``SIGLIP2_CONFIGS``.

    Returns:
        params: The parameters of ``SigLIPViT``.
    """
    path = Path.home() / ".cache/simmer/siglip2" / _SIGLIP2_FILES[variant]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s to %s", variant, path)
        partial_path = f"{path}.{os.getpid()}"
        urllib.request.urlretrieve(_SIGLIP2_URL + path.name, partial_path)
        os.replace(partial_path, path)

    params: dict[str, np.ndarray] = {}
    stacked = "Transformer/encoderblock/"  # the weights of all blocks, stacked on the first axis
    with np.load(path) as data:
        for key in data.files:
            # skip the text encoder and the pooling head
            if not key.startswith("params/img/") or "MAPHead_0" in key:
                continue
            name = key.removeprefix("params/img/")
            if name.startswith(stacked):
                for i, weight in enumerate(data[key]):
                    params[f"Transformer/encoderblock_{i}/{name.removeprefix(stacked)}"] = weight
            else:
                params[name] = data[key]
    return unflatten_dict(params, sep="/")
