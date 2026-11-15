"""Download the pinned AI Act XHTML (if missing) and verify its SHA-256."""

import hashlib
import sys
import urllib.request
from pathlib import Path

from rag_eval_aiact.config import RAW_PATH, SOURCE_SHA256, SOURCE_URL

TIMEOUT_S = 60


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"Accept": "application/xhtml+xml"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            body = response.read()
    except OSError as error:
        raise RuntimeError(f"Download failed for {url}: {error}") from error
    dest.write_bytes(body)


def ensure_source(path: Path = RAW_PATH, url: str = SOURCE_URL, expected: str = SOURCE_SHA256) -> Path:
    """Return the path of a verified source file, downloading it if absent.

    A download goes to a temporary file and replaces `path` only after its hash
    matches, so a corrupt or partial download never stays in place.
    """
    if path.exists():
        _check(path, expected)
        return path
    partial = path.with_name(path.name + ".part")
    try:
        download(url, partial)
        _check(partial, expected)
    except RuntimeError:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(path)
    return path


def _check(path: Path, expected: str) -> None:
    actual = sha256_of(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}. "
            "The pinned source changed or the download is corrupt."
        )


def main() -> int:
    try:
        path = ensure_source()
    except RuntimeError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    sys.stdout.write(f"verified {path.relative_to(path.parents[2])} sha256={SOURCE_SHA256}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
