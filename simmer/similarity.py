from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping as jt


def l2_normalize(x: jax.Array, eps: float = 1e-12) -> jax.Array:
    """L2-normalize a tensor along its last axis."""
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + eps)


def mean_max_similarity(
    text_emb: jt.Float[jax.Array, "B_t N_t D"],
    video_emb: jt.Float[jax.Array, "B_v N_v D"],
    text_mask: jt.Bool[jax.Array, "B_t N_t"] | None = None,
    video_mask: jt.Bool[jax.Array, "B_v N_v"] | None = None,
) -> jt.Float[jax.Array, "B_t B_v"]:
    """Score every text against every video by late interaction, in float32.

        score(text, video) = mean_i max_j cos(text_token_i, video_token_j)

    Every text token finds its best-matching video token. The scores are averaged over the valid text tokens.

    Args:
        text_emb: Token embeddings of the texts.
        video_emb: Token embeddings of the videos.
        text_mask: Optional mask, True for valid tokens.
        video_mask: Optional mask, True for valid tokens.

    Returns:
        sims: The similarity matrix.
    """
    t = l2_normalize(text_emb.astype(jnp.float32))
    v = l2_normalize(video_emb.astype(jnp.float32))
    weights = jnp.ones(t.shape[:2]) if text_mask is None else text_mask.astype(jnp.float32)

    def _single_text_sim(tokens: jax.Array, w: jax.Array) -> jax.Array:
        sims = jnp.einsum("id,bnd->ibn", tokens, v)  # [N_t, B_v, N_v]
        if video_mask is not None:
            sims = jnp.where(video_mask[None], sims, -1e9)
        return (sims.max(axis=-1) * w[:, None]).sum(axis=0) / jnp.maximum(w.sum(), 1.0)  # [B_v]

    return jax.vmap(_single_text_sim)(t, weights)
