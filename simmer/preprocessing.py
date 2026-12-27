from __future__ import annotations

import einops
import jax
import jax.numpy as jnp
import jaxtyping as jt

from simmer.modules.types import PatchVideoInput
from simmer.modules.vit.patch_embed import build_spatial_coords_jax


def patchify(
    frames: jt.Float[jax.Array, "B T H W C"],
    patch_h: int = 16,
    patch_w: int = 16,
) -> jt.Float[jax.Array, "B T N ph pw C"]:
    """Split frames into row-major spatial patches ``[B, T, N, ph, pw, C]``.

    Patch ``n`` corresponds to grid cell ``(n // Wp, n % Wp)`` (h-outer, w-inner), matching
    ``build_spatial_coords_jax``.

    Args:
        frames: RGB frames of shape ``[B, T, H, W, C]`` with ``H``/``W`` divisible by the patch size.
        patch_h: Spatial patch height.
        patch_w: Spatial patch width.

    Returns:
        patches: Row-major spatial patches of shape ``[B, T, N, ph, pw, C]``.
    """
    _, _, h, w, _ = frames.shape
    if h % patch_h or w % patch_w:
        raise ValueError(f"Frame size {h}x{w} not divisible by patch {patch_h}x{patch_w}")
    return einops.rearrange(
        frames,
        "b t (hp ph) (wp pw) c -> b t (hp wp) ph pw c",
        ph=patch_h,
        pw=patch_w,
    )


def build_video_input(
    frames: jt.Float[jax.Array, "B T H W C"],
    positions_t: jt.Float[jax.Array, " T"] | None = None,
    token_mask: jt.Bool[jax.Array, "B TN"] | None = None,
    patch_h: int = 16,
    patch_w: int = 16,
) -> PatchVideoInput:
    """Build the input of the video encoder.

    Args:
        frames: RGB frames in ``[0, 1]`` with ``H``/``W`` divisible by the patch size.
        positions_t: Temporal positions of the frames. Default: evenly spaced from 0 to 1, as in training.
        token_mask: True for the tokens to keep, in training. Default: keep every token.
        patch_h: Patch height.
        patch_w: Patch width.

    Returns:
        video_input: The patchified input.
    """
    b, t, h, w, _ = frames.shape
    hp, wp = h // patch_h, w // patch_w
    coords = build_spatial_coords_jax(hp, wp).astype(frames.dtype)
    spatial_coords = jnp.broadcast_to(coords, (b, hp * wp, 2))
    return PatchVideoInput(
        video=patchify(frames, patch_h, patch_w),
        spatial_coords=spatial_coords,
        positions_t=None if positions_t is None else jnp.broadcast_to(positions_t, (b, t)),
        token_mask=token_mask,
        force_dense=token_mask is None,
    )
