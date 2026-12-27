import jax
import jax.numpy as jnp
import jaxtyping as jt
from flax import linen as nn


class SiGLUMLP(nn.Module):
    """SiGLU feed-forward layer: down_proj(silu(gate) * up).

    Attributes:
        dim: Output feature dimension.
        hidden_dim: Hidden feature dimension of the gate/up projection.
        dropout_rate: Dropout rate applied between the projections.
    """

    dim: int
    hidden_dim: int
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(
        self,
        x: jt.Float[jax.Array, "B N D"],
        deterministic: bool = True,
    ) -> jt.Float[jax.Array, "B N D"]:
        """Apply gate_up_proj -> silu-gate -> down_proj."""
        gate_and_value = nn.Dense(
            features=self.hidden_dim * 2,
            use_bias=False,
            kernel_init=nn.initializers.xavier_uniform(),
            name="gate_up_proj",
        )(x)
        gate, value = jnp.split(gate_and_value, 2, axis=-1)
        x = nn.silu(gate) * value
        if self.dropout_rate > 0.0:
            x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return nn.Dense(
            features=self.dim,
            use_bias=False,
            kernel_init=nn.initializers.xavier_uniform(),
            name="down_proj",
        )(x)
