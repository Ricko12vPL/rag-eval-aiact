"""Tests for source pinning. No network: downloads are replaced by a stub."""

import hashlib

import pytest

from rag_eval_aiact import fetch


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_existing_file_with_matching_hash_is_accepted(tmp_path):
    path = tmp_path / "source.xhtml"
    path.write_bytes(b"pinned")
    assert fetch.ensure_source(path, url="unused", expected=_sha(b"pinned")) == path


def test_hash_mismatch_is_rejected(tmp_path):
    path = tmp_path / "source.xhtml"
    path.write_bytes(b"changed upstream")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fetch.ensure_source(path, url="unused", expected=_sha(b"pinned"))


def test_missing_file_is_downloaded_then_verified(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "source.xhtml"
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"pinned")

    monkeypatch.setattr(fetch, "download", fake_download)
    assert fetch.ensure_source(path, url="https://example.invalid/doc", expected=_sha(b"pinned")) == path
    assert calls == ["https://example.invalid/doc"]


def test_download_errors_are_reported(tmp_path, monkeypatch):
    def failing_urlopen(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", failing_urlopen)
    with pytest.raises(RuntimeError, match="Download failed"):
        fetch.download("https://example.invalid/doc", tmp_path / "x")


def test_committed_source_matches_the_pin():
    assert fetch.sha256_of(fetch.RAW_PATH) == fetch.SOURCE_SHA256


def test_corrupt_download_does_not_stay_in_place(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "source.xhtml"

    def fake_download(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"truncated")

    monkeypatch.setattr(fetch, "download", fake_download)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fetch.ensure_source(path, url="https://example.invalid/doc", expected=_sha(b"pinned"))
    assert not path.exists()
    assert list(path.parent.iterdir()) == []
