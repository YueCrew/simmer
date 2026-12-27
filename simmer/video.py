from __future__ import annotations

import multiprocessing
import os
import random
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import decord
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

type FrameSamplingMethod = Literal["max_stride", "segment_random"]


def select_frame_indices(
    total: int,
    num_frames: int,
    method: FrameSamplingMethod = "max_stride",
    rng: random.Random | None = None,
) -> list[int]:
    """Choose ``num_frames`` frame indices from a video of ``total`` frames.

    ``"max_stride"`` spaces them evenly from the first to the last frame (evaluation), ``"segment_random"`` draws one
    random frame from each of ``num_frames`` equal segments (training).
    """
    if method == "max_stride":
        step = (total - 1) / max(num_frames - 1, 1)
        return [round(i * step) for i in range(num_frames)]
    if method == "segment_random":
        rng = rng or random.Random()
        bounds = [int(i * total / num_frames) for i in range(num_frames + 1)]
        return [rng.randrange(start, max(start + 1, end)) for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    raise ValueError(f"Unknown frame sampling method: {method!r}")


def select_interval_indices(frame_times: np.ndarray, interval: Sequence[float], num_frames: int) -> list[int]:
    """Choose the frames on screen at ``num_frames`` evenly spaced times in ``interval``.

    Args:
        frame_times: ``[total, 2]`` start and end time of every frame, in seconds.
        interval: ``(start, end)`` in seconds, clipped to the video.
        num_frames: Number of frames to choose.
    """
    start = max(interval[0], float(frame_times[0, 0]))
    end = min(interval[1], float(frame_times[-1, 1]))
    if end <= start:
        raise ValueError(f"Interval {interval} is outside the video")
    times = np.linspace(start, end, num_frames).astype(frame_times.dtype)
    indices = np.searchsorted(frame_times[:, 0], times, side="right") - 1
    return np.clip(indices, 0, len(frame_times) - 1).tolist()


def load_video(
    path: str | Path,
    num_frames: int = 16,
    size: int | Sequence[int] = 256,
    *,
    interval: Sequence[float] | None = None,
    sampling: FrameSamplingMethod = "max_stride",
    rng: random.Random | None = None,
) -> np.ndarray:
    """Decode a video into ``[num_frames, H, W, 3]`` float32 RGB frames in ``[0, 1]``.

    Args:
        path: Path to the video file.
        num_frames: Number of frames to sample.
        size: Output size, one int for a square or ``(H, W)``. Frames are stretched, the aspect ratio is not kept.
        interval: Optional ``(start, end)`` in seconds. Frames are then evenly spaced in time inside it.
        sampling: Frame sampling method for the whole video, see ``select_frame_indices``.
        rng: Random generator for ``"segment_random"``.
    """
    height, width = (size, size) if isinstance(size, int) else size
    reader = decord.VideoReader(str(path), num_threads=1)
    if interval is None:
        indices = select_frame_indices(len(reader), num_frames, sampling, rng)
    else:
        indices = select_interval_indices(reader.get_frame_timestamp(np.arange(len(reader))), interval, num_frames)
    frames = torch.from_numpy(cast(Any, reader.get_batch(indices)).asnumpy())  # [T, H, W, 3] uint8
    frames = F.interpolate(
        frames.permute(0, 3, 1, 2).float(), size=(height, width), mode="bilinear", align_corners=False
    )
    return frames.permute(0, 2, 3, 1).numpy() / 255.0


def _exit_with_parent(worker_id: int) -> None:
    """Stop a worker when the main process is killed. PyTorch only notices this if it is the direct parent."""
    parent = cast(Any, multiprocessing.parent_process())
    threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def build_video_loader(dataset: Dataset, num_workers: int) -> DataLoader:
    """Load the items of a dataset, clips or whole batches, in worker processes and in order."""
    # without libGL, the failed import of opencv (by a dependency of gemma) leaves its folder in the import path, where
    # its "typing" shadows the standard module and breaks the workers
    sys.path[:] = [path for path in sys.path if not path.endswith("/cv2")]
    context = "forkserver" if num_workers > 0 else None  # JAX does not support plain fork
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        multiprocessing_context=context,
        worker_init_fn=_exit_with_parent,
    )
