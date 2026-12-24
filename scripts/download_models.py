"""Download the exact model revisions used for the research run."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REVISIONS = {
    "SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--profile", choices=["small", "full"], default="full")
    a = p.parse_args()
    for name, revision in REVISIONS.items():
        if a.profile == "small" and "360M" in name:
            continue
        out = a.models / name
        snapshot_download(
            "HuggingFaceTB/" + name,
            revision=revision,
            local_dir=out,
            allow_patterns=["*.json", "model.safetensors"],
        )
        (out / "revision.txt").write_text(revision, encoding="utf-8")


if __name__ == "__main__":
    main()
