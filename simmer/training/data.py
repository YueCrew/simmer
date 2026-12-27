from __future__ import annotations

import functools
import itertools
import json
import logging
import random
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch.utils.data

from simmer.video import load_video

logger = logging.getLogger(__name__)

MAX_CAPTION_CHARS = 1000  # longer captions are degenerate outputs of the captioner
MAX_ATTEMPTS = 100


def caption_candidates(row: dict[str, Any], caption_type: str) -> list[str]:
    """Return the captions of one type that a video has.

    Args:
        row: A line of ``captions.jsonl``, see ``VideoCaptionBatches``.
        caption_type: ``"sentences"`` for the short caption and the sentences of the long caption. Otherwise a style,
            such as ``"narrative"``: one caption for each aspect of the video if the row has aspects, else one caption.
    """
    if caption_type == "sentences":
        sentences = [sentence.strip() for sentence in re.split(r"\n|</s>|[.]", row["long_caption"] or "")]
        captions = [row.get("short_caption"), *sentences]
    elif "aspects" in row:
        captions = [styles.get(caption_type) for styles in (row["aspects"] or {}).values()]
    else:
        captions = [row["styles"].get(caption_type)]
    return [caption for caption in captions if caption and len(caption) <= MAX_CAPTION_CHARS]


def index_lines(path: Path, chunk_size: int = 1 << 26) -> np.ndarray:
    """Return the byte offsets of the starts of all lines of a file, followed by the size of the file."""

    def _line_ends(start: int) -> np.ndarray:
        with open(path, "rb") as f:
            f.seek(start)
            return start + 1 + np.flatnonzero(np.frombuffer(f.read(chunk_size), dtype=np.uint8) == ord("\n"))

    size = path.stat().st_size
    with ThreadPoolExecutor(16) as pool:
        ends = np.concatenate([[0], *pool.map(_line_ends, range(0, size, chunk_size))])
    return ends if ends[-1] == size else np.append(ends, size)


@functools.lru_cache(maxsize=1)
def _permutation(seed: int, epoch: int, size: int) -> np.ndarray:
    return np.random.default_rng((seed, epoch)).permutation(size)


class VideoCaptionBatches(torch.utils.data.IterableDataset):
    """Endless stream of training batches.

    Data layout:

    ```text
    <data_dir>/
    ├── captions.jsonl          # one video, or one clip of a video, per line
    └── videos/<video_id>.mp4
    ```

    A line has a ``video_id``, a ``long_caption``, optionally a ``short_caption``, optionally a ``clip_timestamp``
    ``[start, end]`` in seconds, and either ``aspects``, ``{aspect: {style: caption}}``, or ``styles``,
    ``{style: caption}``.

    Every host loads its own part of the global batch and draws one type of captions for it. A batch only depends on the
    seed, the step and the host: every epoch is a new random order of the lines, and a resumed run continues it.
    """

    def __init__(
        self,
        data_dir: str | Path,
        caption_types: Sequence[str],
        captions_per_video: int,
        batch_size: int,
        num_frames: int = 8,
        resolution: int = 256,
        seed: int = 0,
        start_step: int = 0,
        process_index: int = 0,
        process_count: int = 1,
    ) -> None:
        """Index the captions.

        Args:
            data_dir: Folder with the captions and the videos.
            caption_types: Types of captions to draw from. See ``caption_candidates``.
            captions_per_video: Number of different captions drawn for each video.
            batch_size: Number of videos in a batch, over all hosts.
            num_frames: Number of frames of a video.
            resolution: Height and width of the frames.
            seed: Random seed, the same on all hosts.
            start_step: Step of the first batch.
            process_index: Index of this host.
            process_count: Number of hosts.
        """
        self.data_dir = Path(data_dir)
        self.caption_types = list(caption_types)
        self.captions_per_video = captions_per_video
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.resolution = resolution
        self.seed = seed
        self.start_step = start_step
        self.process_index = process_index
        self.process_count = process_count
        self.line_offsets = index_lines(self.data_dir / "captions.jsonl")
        self.num_rows = len(self.line_offsets) - 1

    def __iter__(self) -> Iterator[tuple[np.ndarray, list[str]]]:
        """Yield ``(frames, captions)``: ``[B, T, H, W, 3]`` in ``[0, 1]``, and the captions of video 0, then 1, ..."""
        worker = torch.utils.data.get_worker_info()
        worker_id, num_workers = (worker.id, worker.num_workers) if worker else (0, 1)
        # the loader takes one batch from each worker in turn
        for step in itertools.count(self.start_step + worker_id, num_workers):
            yield self.load_batch(step)

    def load_batch(self, step: int) -> tuple[np.ndarray, list[str]]:
        """Load the part of the batch of a step that belongs to this host."""
        caption_type = random.Random(f"{self.seed} step {step} host {self.process_index}").choice(self.caption_types)
        local_size = self.batch_size // self.process_count
        start = step * self.batch_size + self.process_index * local_size
        samples = [self.load_sample(index, caption_type) for index in range(start, start + local_size)]
        # half precision takes less shared memory, and the encoders run in bfloat16
        frames = np.stack([frames.astype(np.float16) for frames, _ in samples])
        return frames, [text for _, texts in samples for text in texts]

    def load_sample(self, index: int, caption_type: str) -> tuple[np.ndarray, list[str]]:
        """Load a video and its captions.

        A video that cannot be decoded, or that has too few captions of this type, is replaced by a random other one.
        """
        epoch, position = divmod(index, self.num_rows)
        row_index = int(_permutation(self.seed, epoch, self.num_rows)[position])
        rng = random.Random(f"{self.seed} sample {index}")
        for _ in range(MAX_ATTEMPTS):
            row = self._read_row(row_index)
            row_index = rng.randrange(self.num_rows)
            candidates = caption_candidates(row, caption_type)
            if len(candidates) < self.captions_per_video:
                continue
            path = self.data_dir / "videos" / f"{row['video_id']}.mp4"
            try:
                frames = load_video(
                    path,
                    self.num_frames,
                    self.resolution,
                    interval=row.get("clip_timestamp"),
                    sampling="segment_random",
                    rng=rng,
                )
            except Exception as exc:
                logger.warning("Skipping %s: %s", path, exc)
                continue
            return frames, rng.sample(candidates, self.captions_per_video)
        raise RuntimeError(f"No usable video with {caption_type!r} captions in {self.data_dir}, {MAX_ATTEMPTS} tried")

    def _read_row(self, index: int) -> dict[str, Any]:
        start, end = self.line_offsets[index : index + 2]
        with open(self.data_dir / "captions.jsonl", "rb") as f:
            f.seek(start)
            return json.loads(f.read(end - start))
