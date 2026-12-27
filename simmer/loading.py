from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from huggingface_hub import snapshot_download
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.numpy import load_file

from simmer import SIMMER_CACHE_DIR

logger = logging.getLogger(__name__)

HF_ORG = "YueCrew"

# the only weights a checkpoint does not contain: the frozen SigLIP2 image encoder, downloaded from its official release
FROZEN_PREFIX = "video/encoder/image_encoder/"


def resolve_checkpoint_dir(name_or_path: str | Path) -> Path:
    """Find a checkpoint: a local path, then ``.cache/<name>``, then download ``YueCrew/<name>`` from Hugging Face.

    Args:
        name_or_path: Model name (e.g., ``"simmer-b-cd"``) or path to a checkpoint directory.

    Returns:
        ckpt_dir: Directory holding ``config.yaml`` and ``model.safetensors``.
    """
    cached = SIMMER_CACHE_DIR / name_or_path
    for path in (Path(name_or_path), cached):
        if (path / "config.yaml").exists() and (path / "model.safetensors").exists():
            return path
    return Path(snapshot_download(f"{HF_ORG}/{name_or_path}", local_dir=cached))


def load_weights(ckpt_dir: Path) -> dict[str, np.ndarray]:
    """Load the weights of a checkpoint as a flat dictionary with ``/``-separated keys."""
    return {key.replace(".", "/"): value for key, value in load_file(ckpt_dir / "model.safetensors").items()}


def merge_params(init: dict[str, Any], loaded: dict[str, np.ndarray], dtype: Any) -> dict[str, Any]:
    """Overlay checkpoint weights on the model's initial parameters.

    Args:
        init: Nested parameters, holding the pretrained SigLIP2 weights.
        loaded: Flat checkpoint weights with ``/``-separated keys.
        dtype: Target dtype.

    Returns:
        params: The merged nested parameters.

    Raises:
        ValueError: If any weight other than SigLIP2 is missing, unexpected, or has the wrong shape.
    """
    flat: dict[str, Any] = flatten_dict(init, sep="/")
    missing = [k for k in flat if k not in loaded and not k.startswith(FROZEN_PREFIX)]
    unexpected = [k for k in loaded if k not in flat]
    mismatched = [k for k in loaded if k in flat and np.shape(flat[k]) != loaded[k].shape]
    if missing or unexpected or mismatched:
        raise ValueError(f"Bad checkpoint: missing {missing}, unexpected {unexpected}, wrong shape {mismatched}")
    return unflatten_dict({k: jnp.asarray(loaded.get(k, v), dtype) for k, v in flat.items()}, sep="/")


def build_model_and_params(name_or_path: str | Path, dtype: Any = jnp.float32) -> tuple[Any, Any, dict[str, Any]]:
    """Instantiate the two encoders of a checkpoint and load their weights.

    Args:
        name_or_path: Model name or path to a checkpoint directory.
        dtype: Dtype of the loaded parameters.

    Returns:
        video_model: The video encoder.
        text_model: The text encoder.
        params: The ``{"video": ..., "text": ...}`` parameters.
    """
    ckpt_dir = resolve_checkpoint_dir(name_or_path)
    logger.info("Loading %s", ckpt_dir)
    cfg: Any = OmegaConf.load(ckpt_dir / "config.yaml")
    video_model = instantiate(cfg.model.video_model, _convert_="all")
    text_model = instantiate(cfg.model.text_model, _convert_="all")

    loaded = {k: v for k, v in load_weights(ckpt_dir).items() if not k.startswith("loss/")}
    params = merge_params({"video": video_model.params, "text": text_model.params}, loaded, dtype)
    return video_model, text_model, params
