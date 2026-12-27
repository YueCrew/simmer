import getpass
import os
from pathlib import Path

# runtime type and array shape checks for this package, off by default
# to turn them on, set SIMMER_ENABLE_RUNTIME_TYPE_CHECKS=1 before importing simmer
if os.getenv("SIMMER_ENABLE_RUNTIME_TYPE_CHECKS", "0") == "1":
    from beartype.claw import beartype_this_package
    from jaxtyping import install_import_hook

    # beartype.readthedocs.io/en/latest/api_claw/#beartype-import-hooks
    beartype_this_package()

    # checks the jaxtyping annotations of all functions and dataclasses with beartype
    # github.com/patrick-kidger/jaxtyping/issues/127#issuecomment-1763445379
    # docs.kidger.site/jaxtyping/api/runtime-type-checking/
    install_import_hook(__name__, "beartype.beartype")

# set SIMMER_ROOT to the directory above that containing this file
SIMMER_ROOT = Path(__file__).parent.parent

SIMMER_CACHE_DIR = SIMMER_ROOT / ".cache"

# on TPU, prevent logs from different users on same instance from colliding, stops permission errors
user = getpass.getuser()
log_path = Path(f"/tmp/tpu_logs_{user}")
log_path.mkdir(parents=True, exist_ok=True)
os.environ["TPU_LOG_DIR"] = str(log_path)
os.environ["GLOG_log_dir"] = str(log_path)


# public inference API (imported last: depends on the names defined above)
from simmer.model.inference import SimmerModel, load_model  # noqa: E402

__all__ = [
    "SIMMER_ROOT",
    "SIMMER_CACHE_DIR",
    "SimmerModel",
    "load_model",
]
