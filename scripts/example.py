"""Score a video against captions: python scripts/example.py simmer-b-cd video.mp4 "a man cooks" "a dog runs"."""

import argparse
import logging

from simmer import load_model
from simmer.video import load_video

# show the progress messages of simmer, but only warnings of other libraries
logging.basicConfig(format="[%(levelname)s] %(message)s")
logging.getLogger("simmer").setLevel(logging.INFO)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("video")
parser.add_argument("captions", nargs="+")
args = parser.parse_args()

model = load_model(args.model)
video = model.embed_video(load_video(args.video)[None])  # a batch of one video, [1, 16, 256, 256, 3] in [0, 1]
text = model.embed_text(args.captions)
scores = model.similarity(video, text)[0]
for score, caption in sorted(zip(scores.tolist(), args.captions, strict=True), reverse=True):
    print(f"{score:.3f}  {caption}")
