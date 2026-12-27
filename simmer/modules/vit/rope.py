import jax
import jax.numpy as jnp
import jaxtyping as jt

from simmer.modules.constants import PADDING_COORD


def _rotate_half(x: jax.Array) -> jax.Array:
    """Split the last axis in two halves and map ``[x1, x2]`` to ``[-x2, x1]``."""
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def _inverse_frequencies(dim: int, base: float) -> jax.Array:
    """Return the ``dim // 2`` frequencies ``base^(-2i/dim)``."""
    return base ** (-jnp.arange(0, dim // 2, dtype=jnp.float32) * 2.0 / dim)


def build_rope_3d_cache(
    positions_t: jt.Float[jax.Array, " T"],
    spatial_coords: jt.Float[jax.Array, "N 2"],
    head_dim: int,
    base_grid_t: int,
    base_grid_h: int,
    base_grid_w: int,
    base: float = 10000.0,
) -> tuple[jt.Float[jax.Array, "TN D"], jt.Float[jax.Array, "TN D"]]:
    """Compute (cos, sin) tables for 3D factorized RoPE.

    One third of the head dimension encodes time, one third height and one third width. Positions are scaled to the
    grid of the training resolution. Padding tokens (coordinates ``PADDING_COORD``) are not rotated.

    Args:
        positions_t: Temporal positions of the T frames, evenly spaced from 0 to 1 at training time.
        spatial_coords: Normalized (y, x) coordinates in (0, 1) of the N tokens of a frame.
        head_dim: Head dimension D (must be even).
        base_grid_t: Number of frames at training time.
        base_grid_h: Grid height at training time.
        base_grid_w: Grid width at training time.
        base: Frequency base.

    Returns:
        cos: Cosine table, ordered by frame, then by spatial token.
        sin: Sine table.
    """
    # even split sizes, the width takes the remainder
    d_t = d_h = int(round(head_dim / 3)) // 2 * 2
    d_w = head_dim - d_t - d_h

    grid_t = positions_t.shape[0]
    pos_t = positions_t * (base_grid_t - 1)
    pos_h = spatial_coords[:, 0] * base_grid_h - 0.5
    pos_w = spatial_coords[:, 1] * base_grid_w - 0.5

    n_spatial = spatial_coords.shape[0]
    angles = jnp.concatenate(
        [
            jnp.repeat(jnp.outer(pos_t, _inverse_frequencies(d_t, base)), n_spatial, axis=0),
            jnp.tile(jnp.outer(pos_h, _inverse_frequencies(d_h, base)), (grid_t, 1)),
            jnp.tile(jnp.outer(pos_w, _inverse_frequencies(d_w, base)), (grid_t, 1)),
        ],
        axis=-1,
    )  # [TN, D/2]
    angles = jnp.concatenate([angles, angles], axis=-1)  # twice, to match _rotate_half

    is_padding = jnp.tile((spatial_coords == PADDING_COORD).all(axis=-1), grid_t)
    angles = jnp.where(is_padding[:, None], 0.0, angles)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(
    q: jt.Float[jax.Array, "B N H D"],
    k: jt.Float[jax.Array, "B N H D"],
    cos: jt.Float[jax.Array, "B N D"],
    sin: jt.Float[jax.Array, "B N D"],
) -> tuple[jt.Float[jax.Array, "B N H D"], jt.Float[jax.Array, "B N H D"]]:
    """Rotate queries and keys by the tables of ``build_rope_3d_cache``."""
    cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    q_rot = (q * cos + _rotate_half(q) * sin).astype(q.dtype)
    k_rot = (k * cos + _rotate_half(k) * sin).astype(k.dtype)
    return q_rot, k_rot
