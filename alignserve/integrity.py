"""Verify bundled reference checkpoints before loading; manifest is not a signature."""

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Stream large files rather than allocating a second in-memory copy."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_artifacts(root: Path, required: tuple[str, ...] = ()) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["sha256"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Empty checkpoint manifest.")
    if not set(required).issubset(entries):
        raise ValueError("Required checkpoint manifest entry missing.")
    for name, expected in entries.items():
        if Path(name).name != name or not name.endswith(".pt"):
            raise ValueError("Invalid checkpoint manifest entry.")
        if sha256_file(root / name) != expected:
            raise ValueError(f"Checkpoint integrity mismatch: {name}")
