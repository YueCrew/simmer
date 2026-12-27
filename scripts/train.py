r"""Pretraining and cooldown.

Pretraining:   python scripts/train.py pretrain model=g data_dir=/path/to/internvid
Cooldown:      python scripts/train.py cooldown model=g data_dir=/path/to/molmo2_cap init=outputs/pretrain-g

The settings are in ``configs/pretrain.yaml`` and ``configs/cooldown.yaml``. Any of them can be changed with
``name=value``. On several hosts, run the same command on every host. The same command also resumes a stopped run.
"""

from __future__ import annotations

import argparse
import logging
import sys

import jax
from omegaconf import OmegaConf

from simmer import SIMMER_ROOT
from simmer.training.trainer import train

# show the progress messages of simmer, but only warnings of other libraries
logging.basicConfig(format="[%(levelname)s] %(message)s")
logging.getLogger("simmer").setLevel(logging.INFO)
logger = logging.getLogger("simmer.train")


def main() -> None:
    """Read the settings and train."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["pretrain", "cooldown"])
    parser.add_argument("settings", nargs="*", metavar="name=value", help="settings to change")
    args = parser.parse_args()

    cfg = OmegaConf.load(SIMMER_ROOT / "configs" / f"{args.stage}.yaml")
    OmegaConf.set_struct(cfg, True)  # an unknown setting is an error
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.settings))

    try:
        jax.distributed.initialize()
    except ValueError:
        logger.info("No cluster found, training on this host only")
    if jax.process_index() == 0:
        logger.info("Settings of %s:\n%s", args.stage, OmegaConf.to_yaml(cfg, resolve=True))
    train(cfg)


if __name__ == "__main__":
    sys.exit(main())
