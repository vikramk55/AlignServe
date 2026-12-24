"""Retrieve public helpful-base preference data from fixed HTTPS endpoints."""

import gzip
import hashlib
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

BASES = [
    "https://media.githubusercontent.com/media/anthropics/hh-rlhf/master/helpful-base/",
    "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base/",
]
ALLOWED_HOSTS = {
    "media.githubusercontent.com",
    "raw.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs.hf.co",
    "cas-bridge.xethub.hf.co",
}
MAX_BYTES = 200 * 1024 * 1024


def validate_url(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError("Download endpoint is not approved.")


class TrustedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, target):
    validate_url(url)
    opener = urllib.request.build_opener(TrustedRedirect())
    total = 0
    with opener.open(url, timeout=60) as response, target.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_BYTES:
                raise ValueError("Dataset exceeds download limit.")
            output.write(chunk)
    with gzip.open(target, "rb") as source:
        if not source.readline():
            raise ValueError("Empty dataset.")


def main():
    folder = Path(".cache")
    folder.mkdir(exist_ok=True)
    for split in ("train", "test"):
        target = folder / f"{split}.jsonl.gz"
        temporary = target.with_suffix(".part")
        if not target.exists():
            for base in BASES:
                try:
                    download(base + target.name, temporary)
                    temporary.replace(target)
                    break
                except (OSError, ValueError):
                    temporary.unlink(missing_ok=True)
            else:
                raise RuntimeError("Dataset download failed from approved sources.")
        with target.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        print(target, target.stat().st_size, digest, flush=True)


if __name__ == "__main__":
    main()
