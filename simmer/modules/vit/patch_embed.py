import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import linen as nn


def build_spatial_coords_jax(grid_h: int, grid_w: int) -> jt.Float[jax.Array, "N 2"]:
    """Build the half-pixel-center normalized (y, x) coordinates of a patch grid, in row-major order."""
    indices = jnp.arange(grid_h * grid_w)
    return jnp.stack([(indices // grid_w + 0.5) / grid_h, (indices % grid_w + 0.5) / grid_w], axis=-1)


class PatchEmbed3D(nn.Module):
    """Project the patches of every frame linearly to a token sequence.

    Attributes:
        patch_size_h: Expected patch height in pixels.
        patch_size_w: Expected patch width in pixels.
        embed_dim: Output token embedding dimension.
    """

    patch_size_h: int
    patch_size_w: int
    embed_dim: int

    @nn.compact
    def __call__(self, x: jt.Float[jax.Array, "B T N ps_h ps_w C"]) -> jt.Float[jax.Array, "B TN D"]:
        """Flatten and project the patches."""
        B, T, N, ps_h, ps_w, C = x.shape
        if (ps_h, ps_w) != (self.patch_size_h, self.patch_size_w):
            raise ValueError(f"Patch size ({ps_h}, {ps_w}) != expected ({self.patch_size_h}, {self.patch_size_w})")
        return nn.Dense(self.embed_dim, kernel_init=nn.initializers.xavier_uniform(), name="proj")(
            x.reshape(B, T * N, ps_h * ps_w * C)
        )
