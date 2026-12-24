"""Project-local process environment for setup and model execution."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def project_env(offline=False):
    cache = ROOT / ".cache"
    paths = {
        "PIP_CACHE_DIR": cache / "pip",
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "TORCH_HOME": cache / "torch",
        "XDG_CACHE_HOME": cache,
        "TMPDIR": cache / "tmp",
        "TEMP": cache / "tmp",
        "TMP": cache / "tmp",
    }
    for folder in paths.values():
        folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in paths.items()})
    for key in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_ROOT"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PIP_REQUIRE_VIRTUALENV="1", PIP_CONFIG_FILE=os.devnull)
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
    return env
