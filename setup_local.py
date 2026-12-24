"""Create local virtual environment, install pinned packages and download models."""

import argparse
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

from project_environment import project_env

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["small", "full"], default="small")
    p.add_argument(
        "--skip-model-download", action="store_true", help="Run model-free quality checks only."
    )
    a = p.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use 64-bit Python 3.12 for the verified package versions.")
    if sys.maxsize < 2**32:
        raise SystemExit("64-bit Python required.")
    # Process-only isolation: no registry, global configuration or user environment changes.
    child_env = project_env()
    os.environ.clear()
    os.environ.update(child_env)
    env = ROOT / ".venv"
    venv.EnvBuilder(with_pip=True).create(env)
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def run(*args):
        print("Running:", *args, flush=True)
        subprocess.run([str(py), *args], cwd=ROOT, env=child_env, check=True)

    run("-m", "pip", "install", "pip==26.3")
    # Windows and x86-64 Linux use CPU wheel index; platform-compatible default wheel for Mac.
    if platform.system() in ("Windows", "Linux") and platform.machine().lower() in (
        "amd64",
        "x86_64",
    ):
        run(
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch==2.16.0",
        )
    run("-m", "pip", "install", "-r", "requirements-dev.txt")
    run("-m", "pip", "check")
    run("-m", "ruff", "check", ".")
    run("-m", "ruff", "format", "--check", ".")
    run("-m", "pytest", "-q")
    if a.skip_model_download:
        print("Quality checks complete; no model download requested.")
        return
    run("scripts/download_models.py", "--profile", a.profile)
    print("Setup complete. Start with python start_local.py --profile", a.profile)


if __name__ == "__main__":
    main()
