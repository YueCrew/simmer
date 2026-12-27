import jax
import jax.numpy as jnp
import jaxtyping as jt


def gather_kept_tokens(
    features: jt.Float[jax.Array, "B N D"],
    token_mask: jt.Bool[jax.Array, "B N"],
    num_kept: int,
) -> tuple[jt.Float[jax.Array, "B K D"], jt.Int[jax.Array, "B K"]]:
    """Gather only the kept tokens from each example.

    Args:
        features: Token features.
        token_mask: Boolean mask, True = keep.
        num_kept: Number of tokens K to keep per example (static for JIT).

    Returns:
        gathered: The kept token features.
        kept_indices: Their positions in ``[0, N)``.
    """
    N = features.shape[1]
    kept_indices = jax.vmap(lambda m: jnp.nonzero(m, size=num_kept, fill_value=N - 1)[0])(token_mask)
    return jax.vmap(lambda f, idx: f[idx])(features, kept_indices), kept_indices


def scatter_kept_tokens(
    gathered: jt.Float[jax.Array, "B K D"],
    kept_indices: jt.Int[jax.Array, "B K"],
    seq_len: int,
) -> jt.Float[jax.Array, "B N D"]:
    """Undo ``gather_kept_tokens``. Positions that were not kept are filled with zeros.

    Args:
        gathered: Gathered token features.
        kept_indices: Positions of the gathered tokens.
        seq_len: Original sequence length N.

    Returns:
        features: The scattered token features.
    """

    def _scatter_one(g: jax.Array, idx: jax.Array) -> jax.Array:
        return jnp.zeros((seq_len, g.shape[-1]), dtype=g.dtype).at[idx].set(g)

    return jax.vmap(_scatter_one)(gathered, kept_indices)


def make_attention_mask(token_mask: jt.Bool[jax.Array, "B N"]) -> jt.Bool[jax.Array, "B 1 1 N"]:
    """Expand a per-token mask (True = keep) so that it broadcasts over heads and query positions."""
    return token_mask[:, None, None, :]
