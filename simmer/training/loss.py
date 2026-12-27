from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np

from simmer.similarity import mean_max_similarity

MIN_TEMPERATURE = 0.01
INIT_LOSS_PARAMS = {
    "log_temperature": np.array([math.log(MIN_TEMPERATURE)], dtype=np.float32),
    "bias": np.array([-10.0], dtype=np.float32),
}


def siglip_loss(
    video_emb: jt.Float[jax.Array, "B N_v D"],
    text_emb: jt.Float[jax.Array, "BK N_t D"],
    text_mask: jt.Bool[jax.Array, "BK N_t"],
    loss_params: dict[str, jax.typing.ArrayLike],
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Sigmoid contrastive loss between B videos and their K captions each.

    The K captions of a video are its positives, the captions of all other videos in the batch its negatives.

    Args:
        video_emb: Token embeddings of the videos.
        text_emb: Token embeddings of the captions, ordered by video.
        text_mask: True for valid text tokens.
        loss_params: The learned temperature and bias, see ``INIT_LOSS_PARAMS``.

    Returns:
        loss: The loss.
        metrics: Values to log.
    """
    B, num_captions = len(video_emb), len(text_emb) // len(video_emb)
    temperature = jnp.clip(jnp.exp(loss_params["log_temperature"]), MIN_TEMPERATURE, 1.0).squeeze()
    bias = loss_params["bias"].squeeze()

    logits = mean_max_similarity(text_emb, video_emb, text_mask).T / temperature + bias  # [B, BK]
    positive = jnp.arange(B)[:, None] == jnp.arange(B * num_captions) // num_captions
    loss = -jax.nn.log_sigmoid(jnp.where(positive, logits, -logits)).sum(axis=1).mean() / num_captions

    accuracy = positive[jnp.arange(B), logits.argmax(axis=1)].mean()
    return loss, {"loss": loss, "video_to_text_acc": accuracy, "temperature": temperature, "bias": bias}
