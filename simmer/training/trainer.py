from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import optax
from flax import struct
from flax.traverse_util import flatten_dict, unflatten_dict
from hydra.utils import instantiate
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from omegaconf import DictConfig, OmegaConf
from safetensors.numpy import load_file, save_file

from simmer import SIMMER_ROOT
from simmer.loading import FROZEN_PREFIX, load_weights, merge_params, resolve_checkpoint_dir
from simmer.modules.types import TextInput
from simmer.preprocessing import build_video_input
from simmer.training.data import VideoCaptionBatches
from simmer.training.loss import INIT_LOSS_PARAMS, siglip_loss
from simmer.video import build_video_loader

logger = logging.getLogger(__name__)

type Params = dict[str, Any]  # flat, with "/"-separated keys


@struct.dataclass
class TrainState:
    """Everything that changes during training.

    Attributes:
        step: Number of steps done.
        params: Trainable parameters, in float32.
        opt_state: State of the optimizer.
        ema: Exponential moving average of the parameters. None if disabled.
    """

    step: Any
    params: Params
    opt_state: Any
    ema: Params | None


def build_models(model_config: DictConfig, load_gemma: bool) -> tuple[Any, Any, dict[str, Any]]:
    """Build the encoders and their initial parameters, with the pretrained SigLIP2 image encoder.

    Args:
        model_config: Config of the two encoders, as in the ``config.yaml`` of a checkpoint.
        load_gemma: Whether to load the pretrained Gemma 3 into the text encoder.

    Returns:
        video_model: The video encoder.
        text_model: The text encoder.
        params: The nested parameters, including those of the loss.
    """
    cfg: Any = model_config.model
    video_model = instantiate(cfg.video_model, _convert_="all")
    text_model = instantiate(cfg.text_model, base={"load_checkpoint": load_gemma}, _convert_="all")
    params = {"video": video_model.params, "text": text_model.params, "loss": {"contrastive": INIT_LOSS_PARAMS}}
    return video_model, text_model, params


def make_optimizer(cfg: DictConfig) -> optax.GradientTransformation:
    """Build AdamW with gradient clipping and a lower learning rate for the pretrained text encoder."""
    schedule = optax.warmup_constant_schedule(0.0, cfg.lr, cfg.warmup_steps) if cfg.warmup_steps else cfg.lr
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adamw(schedule, weight_decay=cfg.weight_decay),
        optax.masked(
            optax.scale(cfg.text_encoder_lr_scale),
            lambda params: {key: key.startswith("text/encoder/") for key in params},
        ),
    )


def tube_mask(
    rng: jax.Array, batch_size: int, num_frames: int, num_patches: int, num_kept: int
) -> jt.Bool[jax.Array, "B TN"]:
    """Choose random patches to keep, the same in all frames of a video. ``num_kept`` counts all frames."""
    rank = jax.random.uniform(rng, (batch_size, num_patches)).argsort(axis=1).argsort(axis=1)
    return jnp.tile(rank < num_kept // num_frames, (1, num_frames))


def contrastive_loss(
    video_model: Any,
    text_model: Any,
    params: Params,
    frames: jt.Float[jax.Array, "B T H W 3"],
    token_mask: jt.Bool[jax.Array, "B TN"],
    tokens: TextInput,
    dtype: Any = jnp.bfloat16,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Embed videos and captions and compute the loss. The encoders run in ``dtype``, the loss in float32."""
    p: Any = unflatten_dict({key: value.astype(dtype) for key, value in params.items()}, sep="/")
    video_input = build_video_input(frames.astype(dtype), token_mask=token_mask)
    (video_emb,) = video_model.encode(p["video"], video_input, train=True).embeddings.values()
    (text_emb,) = text_model.encode(p["text"], tokens, train=True).embeddings.values()
    return siglip_loss(video_emb, text_emb, tokens.paddings, p["loss"]["contrastive"])


def make_train_step(
    loss_fn: Callable[..., tuple[jax.Array, dict[str, jax.Array]]],
    optimizer: optax.GradientTransformation,
    num_kept: int,
    ema_decay: float | None,
    seed: int,
) -> Callable[..., tuple[TrainState, dict[str, jax.Array]]]:
    """Build the function that does one training step.

    Args:
        loss_fn: ``contrastive_loss`` of two encoders, as a function of the parameters, frames, token mask and tokens.
        optimizer: The optimizer.
        num_kept: Number of video tokens to keep in tube masking.
        ema_decay: Decay of the average of the parameters. None to disable it.
        seed: Random seed of the masks.
    """

    def _train_step(
        state: TrainState, frozen: Params, frames: jax.Array, tokens: TextInput
    ) -> tuple[TrainState, dict[str, jax.Array]]:
        rng = jax.random.fold_in(jax.random.PRNGKey(seed), state.step)
        B, T, H, W, _ = frames.shape
        token_mask = tube_mask(rng, B, T, (H // 16) * (W // 16), num_kept)

        grads, metrics = jax.grad(lambda p: loss_fn(p | frozen, frames, token_mask, tokens), has_aux=True)(state.params)
        grads = jax.tree.map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
        updates, opt_state = optimizer.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)

        step, ema = state.step + 1, state.ema
        if ema_decay is not None:
            decay = jnp.minimum(ema_decay, (1 + step) / (10 + step))  # a shorter average at the start
            ema = jax.tree.map(lambda e, p: decay * e + (1 - decay) * p, ema, params)
        return TrainState(step, params, opt_state, ema), metrics | {"grad_norm": optax.global_norm(grads)}

    return _train_step


def save_checkpoint(output_dir: Path, state: TrainState, model_config: DictConfig) -> None:
    """Write the model in the format of the released checkpoints, and the state needed to resume.

    The weights of the model are the moving average if there is one. The previous checkpoint is replaced.
    """
    state = jax.device_get(state)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(model_config, output_dir / "config.yaml")
    weights = state.params if state.ema is None else state.ema
    leaves = jax.tree_util.tree_leaves_with_path(state)
    for name, tensors in {
        "model": {key.replace("/", "."): value for key, value in weights.items()},
        "train_state": {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves},
    }.items():
        path = output_dir / f"{name}.safetensors"
        save_file(tensors, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    logger.info("Saved step %d to %s", state.step, output_dir)


def restore_checkpoint(output_dir: Path, state: TrainState) -> TrainState:
    """Continue from the checkpoint in ``output_dir``, if there is one."""
    path = output_dir / "train_state.safetensors"
    if not path.exists():
        return state
    saved = load_file(path)
    state = jax.tree_util.tree_map_with_path(lambda key, _: saved[jax.tree_util.keystr(key)], state)
    logger.info("Resuming from step %d", state.step)
    return state


def train(cfg: DictConfig) -> None:
    """Train a model on all devices of all hosts. See ``configs/pretrain.yaml`` for the settings."""
    is_main = jax.process_index() == 0
    if cfg.batch_size % jax.device_count():
        raise ValueError(f"batch_size={cfg.batch_size} is not divisible by the {jax.device_count()} devices")
    mesh = Mesh(np.array(jax.devices()), ("batch",))
    replicated, split = NamedSharding(mesh, P()), NamedSharding(mesh, P("batch"))

    def _to_devices(tree: Any, sharding: NamedSharding) -> Any:
        return jax.tree.map(lambda x: jax.make_array_from_process_local_data(sharding, np.asarray(x)), tree)

    model_config: Any = OmegaConf.load(SIMMER_ROOT / "configs" / "model" / f"{cfg.model}.yaml")
    video_config = model_config.model.video_model.base
    video_model, text_model, params = build_models(model_config, load_gemma=cfg.init is None)
    if is_main and cfg.init is not None:
        params = merge_params(params, load_weights(resolve_checkpoint_dir(cfg.init)), jnp.float32)
    params = flatten_dict(params, sep="/")
    # the frozen weights are only used in bfloat16
    frozen = {key: jnp.asarray(value, jnp.bfloat16) for key, value in params.items() if key.startswith(FROZEN_PREFIX)}
    trainable = {key: value for key, value in params.items() if key not in frozen}

    optimizer = make_optimizer(cfg)
    state = TrainState(
        step=np.int32(0),
        params=trainable,
        opt_state=optimizer.init(trainable),
        ema=None if cfg.ema_decay is None else trainable,
    )
    output_dir = Path(cfg.output_dir)
    if is_main:
        state = restore_checkpoint(output_dir, state)
    state = multihost_utils.broadcast_one_to_all(state)  # the other hosts do not need the checkpoints
    start_step = int(state.step)
    state, frozen = _to_devices(state, replicated), _to_devices(frozen, replicated)

    dataset = VideoCaptionBatches(
        cfg.data_dir,
        cfg.caption_types,
        cfg.captions_per_video,
        cfg.batch_size,
        num_frames=video_config.init_num_frames,
        resolution=video_config.init_height,
        seed=cfg.seed,
        start_step=start_step,
        process_index=jax.process_index(),
        process_count=jax.process_count(),
    )
    batches = iter(build_video_loader(dataset, cfg.num_workers))
    train_step = jax.jit(
        make_train_step(
            lambda *args: contrastive_loss(video_model, text_model, *args),
            optimizer,
            video_config.vit_pack_kwargs.num_kept,
            cfg.ema_decay,
            cfg.seed,
        ),
        donate_argnums=0,
        out_shardings=replicated,
    )

    run = None
    if is_main and cfg.wandb_project:
        import wandb  # noqa: PLC0415

        run = wandb.init(project=cfg.wandb_project, name=output_dir.name, config=OmegaConf.to_container(cfg))
    logger.info("Training on %d devices, %d videos and captions", jax.device_count(), dataset.num_rows)

    metrics: dict[str, Any] = {}
    last_step, last_time = start_step, time.monotonic()
    for step in range(start_step + 1, cfg.num_steps + 1):
        frames, captions = next(batches)
        batch = _to_devices((np.asarray(frames), text_model.tokenize(captions)), split)
        jax.block_until_ready(metrics)  # the next batch is prepared while the devices compute
        state, metrics = train_step(state, frozen, *batch)

        if step % cfg.log_every == 0 or step == cfg.num_steps:
            values = {key: float(value) for key, value in jax.device_get(metrics).items()}
            now = time.monotonic()
            values["seconds_per_step"] = (now - last_time) / (step - last_step)
            last_step, last_time = step, now
            if is_main:
                logger.info("step %d  %s", step, "  ".join(f"{key} {value:.4g}" for key, value in values.items()))
            if run is not None:
                run.log(values, step=step)
        if is_main and (step % cfg.save_every == 0 or step == cfg.num_steps):
            save_checkpoint(output_dir, state, model_config)
    multihost_utils.sync_global_devices("done")
