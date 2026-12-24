"""Render source-specific offline research evidence without changing raw metrics."""

import argparse
import json
from pathlib import Path

from alignserve.artifact_io import atomic_write
from alignserve.reporting import render_report

FILES = {
    "training": ("training_metrics.json",),
    "inference": ("inference_metrics.json",),
    "conversation": ("conversation_metrics.json",),
    "routing": ("routing_metrics.json",),
    "feedback": ("feedback_learning_metrics.json", "feedback_replay_metrics.json"),
    "review": ("blind_review_metrics.json",),
}


def load_measurements(source: Path) -> dict:
    """Read only the selected directory; never silently merge reference evidence."""
    data = {}
    for key, names in FILES.items():
        for name in names:
            path = source / name
            if path.is_file():
                data[key] = json.loads(path.read_text(encoding="utf-8"))
                break
    if not data:
        raise ValueError("No recognized measurement JSON files found.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    source = args.source
    output = args.html or (
        Path("docs/index.html")
        if source.resolve() == Path("results").resolve()
        else source / "report.html"
    )
    document = render_report(load_measurements(source), source.name)
    atomic_write(output, lambda temporary: temporary.write_text(document, encoding="utf-8"))
    print(f"Research evidence written to {output}")


if __name__ == "__main__":
    main()
