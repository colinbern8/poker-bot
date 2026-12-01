"""Phase 5F: the opt-in model download for Streamlit Community Cloud (CI-safe: the network is faked).

Every test uses a fake ``opener`` in place of ``urllib.request.urlopen``; the
real release asset is fetched only by the opt-in test at the end
(``HYBRIDPOKER_NETWORK=1``).
"""

from __future__ import annotations

import functools
import hashlib
import os
import socket
import threading
from pathlib import Path

import joblib
import pytest

from demo_support import FakeOpener, FakeResponse
from hybridpoker import opponent_predictor
from hybridpoker.agents.ev_agent import FROZEN_MODEL_SHA256
from hybridpoker.opponent_predictor import PHASE4_MODEL_PATH, ModelHashMismatch
from hybridpoker.phase4_final import MANIFEST_PATH, load_manifest
from hybridpoker_demo import model_download as md
from hybridpoker_demo import resources

REPO = Path(__file__).resolve().parents[1]
PAYLOAD = bytes(range(256)) * 4096 + b"tail"  # about 1 MB: several read chunks
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def good() -> FakeResponse:
    return FakeResponse(PAYLOAD)


def download(destination: Path, opener: FakeOpener, **kwargs):
    """``download_model`` with the test payload's size and hash, and no real waiting."""
    sleeps: list[float] = []
    options = {"sha256": PAYLOAD_SHA, "size": len(PAYLOAD), "opener": opener, "sleep": sleeps.append} | kwargs
    return md.download_model(destination, **options), sleeps


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(".download-"))


# --- the fixed source and frozen values -----------------------------------------------------------------


def test_source_is_the_phase4_freeze_release_and_the_hash_is_the_frozen_one() -> None:
    assert md.MODEL_URL == ("https://github.com/colinbern8/poker-bot/releases/download/phase4-freeze/"
                            "random_forest_logloss_B.joblib")
    assert md.MODEL_URL.rsplit("/", 1)[1] == PHASE4_MODEL_PATH.name
    manifest = load_manifest(MANIFEST_PATH)
    assert manifest["freeze_tag"] == md.RELEASE_TAG
    assert md.download_model.__kwdefaults__["sha256"] == FROZEN_MODEL_SHA256 == manifest["model"]["sha256"]
    assert md.download_model.__kwdefaults__["size"] == md.MODEL_BYTES
    assert md.ATTEMPTS >= 2 and 0 < md.TIMEOUT_SECONDS <= 60


def test_expected_size_equals_the_genuine_model_file_when_present() -> None:
    path = REPO / PHASE4_MODEL_PATH
    if not path.is_file():
        pytest.skip("the frozen model file is not present")
    assert path.stat().st_size == md.MODEL_BYTES and opponent_predictor.file_sha256(path) == FROZEN_MODEL_SHA256


def test_cloud_dependency_file_only_reuses_the_frozen_pins_and_installs_this_project() -> None:
    lines = [line.strip() for line in (REPO / "app" / "requirements.txt").read_text().splitlines()]
    assert [line for line in lines if line and not line.startswith("#")] == ["-r ../requirements.txt", "-e ."]


# --- a successful download ------------------------------------------------------------------------------


def test_verified_download_is_installed_with_no_temporary_file_left(tmp_path) -> None:
    destination = tmp_path / "models" / "model.joblib"
    opener = FakeOpener(good)
    seconds, sleeps = download(destination, opener)
    assert destination.read_bytes() == PAYLOAD and seconds >= 0 and sleeps == []
    assert opener.calls == [(md.MODEL_URL, md.TIMEOUT_SECONDS)]  # the fixed source, with a timeout
    assert leftovers(destination.parent) == []


def test_a_download_without_a_content_length_header_still_works(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    download(destination, FakeOpener(lambda: FakeResponse(PAYLOAD, length=None)))
    assert destination.read_bytes() == PAYLOAD


# --- failures: nothing installed, nothing left behind -----------------------------------------------------


def test_wrong_bytes_are_rejected_never_installed_and_never_retried(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    tampered = bytes([PAYLOAD[0] ^ 1]) + PAYLOAD[1:]  # same size, one bit different
    opener = FakeOpener(lambda: FakeResponse(tampered))
    with pytest.raises(ModelHashMismatch):
        download(destination, opener)
    assert not destination.exists() and leftovers(tmp_path) == [] and len(opener.calls) == 1


def test_an_oversized_download_is_stopped_early(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    huge = PAYLOAD * 50  # about 50 MB, no Content-Length to warn about it
    opener = FakeOpener(lambda: FakeResponse(huge, length=None))
    with pytest.raises(md.ModelDownloadFailed):
        download(destination, opener)
    assert not destination.exists() and leftovers(tmp_path) == []
    assert all(r.bytes_read <= len(PAYLOAD) + md.CHUNK_BYTES for r in opener.responses)  # stopped, not read to the end


@pytest.mark.parametrize("response", [
    lambda: FakeResponse(PAYLOAD, length=len(PAYLOAD) + 1),     # announced size is wrong
    lambda: FakeResponse(PAYLOAD[:-10], length=None),           # connection ended early
    lambda: FakeResponse(PAYLOAD, length="not-a-number"),       # malformed header
    lambda: FakeResponse(PAYLOAD, url="http://example.com/x"),  # redirected off HTTPS
], ids=["wrong-length", "truncated", "bad-header", "not-https"])
def test_bad_responses_install_nothing(tmp_path, response) -> None:
    destination = tmp_path / "model.joblib"
    opener = FakeOpener(response)
    with pytest.raises(md.ModelDownloadFailed):
        download(destination, opener)
    assert not destination.exists() and leftovers(tmp_path) == [] and len(opener.calls) == md.ATTEMPTS


def test_network_errors_are_retried_then_the_download_succeeds(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    opener = FakeOpener(TimeoutError("timed out"), ConnectionResetError("reset"), good)
    _, sleeps = download(destination, opener)
    assert destination.read_bytes() == PAYLOAD
    assert len(opener.calls) == 3 and sleeps == [md.RETRY_SECONDS, md.RETRY_SECONDS]


def test_persistent_network_errors_give_up_after_the_attempt_limit(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    opener = FakeOpener(OSError("no route to host"))
    with pytest.raises(md.ModelDownloadFailed, match=f"after {md.ATTEMPTS} attempts"):
        download(destination, opener)
    assert len(opener.calls) == md.ATTEMPTS and not destination.exists() and leftovers(tmp_path) == []


# --- existing files and concurrency ----------------------------------------------------------------------


def test_an_existing_file_is_never_downloaded_over(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    destination.write_bytes(b"whatever is there")
    opener = FakeOpener(good)
    assert download(destination, opener)[0] == 0.0
    assert opener.calls == [] and destination.read_bytes() == b"whatever is there"


def test_concurrent_requests_start_exactly_one_download(tmp_path) -> None:
    destination = tmp_path / "model.joblib"
    opener = FakeOpener(good, delay=0.3)  # slow, so the other threads arrive while it runs
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        try:
            barrier.wait()
            download(destination, opener)
        except BaseException as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == [] and len(opener.calls) == 1
    assert destination.read_bytes() == PAYLOAD and leftovers(tmp_path) == []


# --- the opt-in setting ----------------------------------------------------------------------------------


def test_download_is_off_by_default_and_on_only_for_exactly_1(monkeypatch) -> None:
    monkeypatch.delenv(md.DOWNLOAD_SETTING, raising=False)
    assert md.download_requested() is False  # no environment variable, no secrets file
    for value, expected in [("1", True), ("0", False), ("true", False), ("", False)]:
        monkeypatch.setenv(md.DOWNLOAD_SETTING, value)
        assert md.download_requested() is expected


def test_download_can_be_requested_through_streamlit_secrets(monkeypatch) -> None:
    import streamlit as st

    monkeypatch.delenv(md.DOWNLOAD_SETTING, raising=False)
    monkeypatch.setattr(st, "secrets", {md.DOWNLOAD_SETTING: "1"})
    assert md.download_requested() is True
    monkeypatch.setattr(st, "secrets", {md.DOWNLOAD_SETTING: "0"})
    assert md.download_requested() is False


# --- integration with the resource loader -----------------------------------------------------------------


@pytest.fixture
def tiny_model_bytes(tiny_bundle, tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("bundle") / "tiny.joblib"
    joblib.dump(tiny_bundle, path)
    return path.read_bytes()


@pytest.fixture
def cloud(monkeypatch, tiny_model_bytes, tmp_path):
    """The loader with download requested and a fake release that serves the small test model.

    The frozen hash is replaced by the test model's hash **in the loader only**
    (both checks: before installation and before deserialization).
    """
    digest = hashlib.sha256(tiny_model_bytes).hexdigest()
    opener = FakeOpener(lambda: FakeResponse(tiny_model_bytes))
    monkeypatch.setenv(md.DOWNLOAD_SETTING, "1")
    monkeypatch.setattr(resources, "FROZEN_MODEL_SHA256", digest)
    monkeypatch.setattr(md, "download_model", functools.partial(
        md.download_model, sha256=digest, size=len(tiny_model_bytes), opener=opener, sleep=lambda s: None))
    loads: list[Path] = []
    real_load = opponent_predictor.joblib.load
    monkeypatch.setattr(opponent_predictor.joblib, "load", lambda path: loads.append(Path(path)) or real_load(path))
    opener.loads, opener.root, opener.digest = loads, tmp_path, digest
    return opener


def test_local_default_is_offline_no_network_connection_is_attempted(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(md.DOWNLOAD_SETTING, raising=False)

    def no_network(*args, **kwargs):
        raise AssertionError("a network connection was attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(md, "download_model", no_network)
    with pytest.raises(resources.ModelUnavailable, match="restore_phase4_model.py"):
        resources.load_frozen_ml_model(tmp_path)
    assert not (tmp_path / PHASE4_MODEL_PATH).exists()


def test_cloud_loader_downloads_verifies_and_loads_the_model(cloud) -> None:
    model = resources.load_frozen_ml_model(cloud.root)
    path = cloud.root / PHASE4_MODEL_PATH
    assert path.is_file() and opponent_predictor.file_sha256(path) == cloud.digest
    assert model.model_sha256 == cloud.digest and cloud.loads == [path] and len(cloud.calls) == 1
    resources.load_frozen_ml_model(cloud.root)  # the next start finds the file: no second download
    assert len(cloud.calls) == 1


def test_a_failed_download_never_deserializes_anything(cloud) -> None:
    cloud.outcomes = [OSError("network down")]
    with pytest.raises(resources.ModelUnavailable, match="could not be downloaded"):
        resources.load_frozen_ml_model(cloud.root)
    assert cloud.loads == [] and not (cloud.root / PHASE4_MODEL_PATH).exists()


def test_a_tampered_download_is_rejected_and_never_deserialized(cloud, tiny_model_bytes) -> None:
    cloud.outcomes = [lambda: FakeResponse(tiny_model_bytes[:-1] + b"\x00")]
    with pytest.raises(ModelHashMismatch):
        resources.load_frozen_ml_model(cloud.root)
    assert cloud.loads == [] and not (cloud.root / PHASE4_MODEL_PATH).exists()
    assert leftovers((cloud.root / PHASE4_MODEL_PATH).parent) == []


def test_an_existing_corrupted_model_is_rejected_not_replaced(cloud) -> None:
    path = cloud.root / PHASE4_MODEL_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted model file")
    with pytest.raises(ModelHashMismatch):
        resources.load_frozen_ml_model(cloud.root)
    assert cloud.calls == [] and cloud.loads == []  # no download over it, nothing deserialized
    assert path.read_bytes() == b"corrupted model file"


def test_concurrent_cloud_startups_share_one_download(cloud) -> None:
    cloud.delay = 0.3
    models, errors = [], []
    barrier = threading.Barrier(6)

    def start() -> None:
        try:
            barrier.wait()
            models.append(resources.load_frozen_ml_model(cloud.root))
        except BaseException as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=start) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert errors == [] and len(models) == 6 and len(cloud.calls) == 1
    assert all(m.model_sha256 == cloud.digest for m in models)


# --- opt-in: the real release asset ----------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("HYBRIDPOKER_NETWORK") != "1", reason="set HYBRIDPOKER_NETWORK=1 to download")
def test_the_real_release_asset_downloads_and_matches_the_frozen_hash(tmp_path) -> None:
    destination = tmp_path / PHASE4_MODEL_PATH.name
    seconds = md.download_model(destination)
    print(f"\nreal release asset: {md.MODEL_BYTES} bytes, SHA-256 verified, {seconds:.1f} s")
    assert opponent_predictor.file_sha256(destination) == FROZEN_MODEL_SHA256
