"""Start the workbench with its own virtualenv interpreter."""

import argparse
import os
import subprocess
from pathlib import Path

from project_environment import project_env

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["small", "full"], default="small")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    py = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        raise SystemExit("Run setup_local.py first.")
    print(f"Open http://127.0.0.1:{a.port} when startup completes.", flush=True)
    subprocess.run(
        [
            str(py),
            "-m",
            "alignserve.workbench",
            "--profile",
            a.profile,
            "--port",
            str(a.port),
            "--threads",
            str(a.threads),
        ],
        cwd=ROOT,
        env=project_env(offline=True),
        check=True,
    )
