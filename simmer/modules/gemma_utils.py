from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from gemma import gm
from gemma.gm.nn import _modules as _gemma_modules


def init_gemma(model_class: str, text_only: bool, max_length: int, load_checkpoint: bool) -> tuple[Any, Any]:
    """Build a Gemma 3 model and its parameters.

    Args:
        model_class: Name of the model in ``gemma.gm.nn`` (e.g., ``"Gemma3_270M"``).
        text_only: Whether to leave out the vision encoder.
        max_length: Sequence length used for initialization.
        load_checkpoint: Load the pretrained instruction-tuned weights. If False, the parameters are random.

    Returns:
        model: The Gemma model.
        params: Its parameters, as numpy arrays on the host.
    """
    model_ctor = getattr(gm.nn, model_class)
    # the 270M and 1B models have no vision encoder and no such argument
    kwargs = {"text_only": text_only} if "text_only" in inspect.signature(model_ctor).parameters else {}
    model = model_ctor(dtype=jnp.float32, **kwargs)
    params = model.init(
        jax.random.PRNGKey(42),
        tokens=jnp.zeros((1, max_length), dtype=jnp.int32),
        return_last_only=False,
        return_hidden_states=True,
    )["params"]
    if load_checkpoint:
        checkpoint = gm.ckpts.CheckpointPath[f"{model_class.upper()}_IT"]
        params = gm.ckpts.load_params(checkpoint, params=params, text_only=text_only)
    return model, jax.tree.map(np.asarray, params)


def gemma_tokenize(
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    add_bos: bool,
) -> tuple[jt.Int[np.ndarray, "B L"], jt.Bool[np.ndarray, "B L"]]:
    """Tokenize texts and pad or truncate them to ``max_length`` tokens.

    Args:
        tokenizer: The Gemma tokenizer.
        texts: Texts to tokenize.
        max_length: Sequence length L.
        add_bos: Whether to prepend the beginning-of-sequence token.

    Returns:
        token_ids: Padded token IDs.
        paddings: True for valid tokens, False for padding.
    """
    token_ids = np.full((len(texts), max_length), int(tokenizer.special_tokens.PAD), dtype=np.int32)
    paddings = np.zeros((len(texts), max_length), dtype=np.bool_)
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_bos=add_bos, add_eos=True)[:max_length]
        token_ids[i, : len(ids)] = ids
        paddings[i, : len(ids)] = True
    return token_ids, paddings


def _apply_final_norm(x: jax.Array, scale: jax.Array) -> jax.Array:
    """Apply Gemma's RMSNorm, which parameterizes the scale as ``1 + scale``."""
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-06) * (1 + scale)


def extract_hidden_states_from_layers(
    model: Any,
    params: Any,
    token_ids: jt.Int[jax.Array, "B L"],
    layer_indices: Sequence[int] = (-2,),
    combine: Literal["single", "average", "concatenate"] = "single",
) -> jt.Float[jax.Array, "B L D"]:
    """Run Gemma and return the hidden states of some of its layers, normalized by the final norm.

    Args:
        model: The Gemma model.
        params: Its parameters.
        token_ids: Token IDs.
        layer_indices: Layers to return. Negative indices count from the last layer.
        combine: Return the ``"single"`` selected layer, the ``"average"`` of the layers, or ``"concatenate"`` them
            along the feature axis.

    Returns:
        hidden: Hidden states in float32.
    """
    _, state = model.apply(
        {"params": params},
        tokens=token_ids,
        return_last_only=False,
        return_hidden_states=True,
        capture_intermediates=lambda module, method: isinstance(module, _gemma_modules.Block) and method == "__call__",
        mutable=["intermediates"],
    )
    num_layers = model.config.num_layers
    layers = []
    for i in layer_indices:
        # a block returns (cache, hidden states)
        _, hidden = state["intermediates"][f"layer_{range(num_layers)[i]}"]["__call__"][0]
        layers.append(_apply_final_norm(hidden, params["final_norm"]["scale"]))

    if combine == "single":
        (result,) = layers
    elif combine == "average":
        result = jnp.stack(layers).mean(axis=0)
    elif combine == "concatenate":
        result = jnp.concatenate(layers, axis=-1)
    else:
        raise ValueError(f"Unknown combine mode: {combine!r}")
    return result.astype(jnp.float32)
