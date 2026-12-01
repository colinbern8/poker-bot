"""Opt-in download of the frozen model from the ``phase4-freeze`` GitHub release (Phase 5F).

Streamlit Community Cloud starts every app from a fresh copy of the repository,
and the model file is not in git (CLAUDE.md: no model checkpoints in git). So
on Cloud, and only when it is asked for, the demo fetches the file once per
server start from the release asset.

How the file is kept safe (a ``.joblib`` file can run code when it is loaded,
so it must be checked *before* it is ever loaded):

* **Off by default.** Nothing is downloaded unless ``HYBRIDPOKER_MODEL_DOWNLOAD``
  is ``"1"`` (an environment variable, or a key in Streamlit's secrets, which
  is how it is set on Community Cloud). Local installations stay offline.
* **Only when the file is missing.** An existing file is never replaced, even
  if it is wrong: the normal loader then refuses it with ``ModelHashMismatch``.
* **One fixed source.** ``MODEL_URL`` is the release asset; redirects must stay
  on HTTPS.
* **Bounded.** A timeout on every network read; the download stops as soon as
  it is larger than the frozen file; at most ``ATTEMPTS`` tries for network
  errors.
* **Verified before installation.** The bytes are written to a temporary file
  in the same folder and hashed on the way in. The file is moved into place
  (one atomic ``os.replace``) only if its size and SHA-256 equal the frozen
  values; otherwise it is deleted. A wrong hash is never retried.
* **One download at a time.** A lock makes concurrent sessions wait for the
  first download instead of starting their own; after waiting they find the
  file in place.

The loader (``MLResponseModel.load``) checks the SHA-256 again before it
deserializes the file, so the model is verified twice.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from hybridpoker.agents.ev_agent import FROZEN_MODEL_SHA256
from hybridpoker.opponent_predictor import ModelHashMismatch

DOWNLOAD_SETTING = "HYBRIDPOKER_MODEL_DOWNLOAD"
RELEASE_TAG = "phase4-freeze"
MODEL_URL = ("https://github.com/colinbern8/poker-bot/releases/download/"
             f"{RELEASE_TAG}/random_forest_logloss_B.joblib")
MODEL_BYTES = 21_065_585  # size of the frozen file (the release asset)
ATTEMPTS = 3
TIMEOUT_SECONDS = 30
RETRY_SECONDS = 2.0
CHUNK_BYTES = 1 << 20

LOG = logging.getLogger("hybridpoker.demo")
_LOCK = threading.Lock()


class ModelDownloadFailed(RuntimeError):
    """The model could not be downloaded (network error, wrong size or a non-HTTPS redirect)."""


def download_requested() -> bool:
    """True only if ``HYBRIDPOKER_MODEL_DOWNLOAD`` is ``"1"`` (environment, or Streamlit secrets).

    Streamlit copies secrets into the environment only after ``st.secrets`` is
    first read, so the secrets are checked too. No secrets file (the local
    default) means no download.
    """
    if os.environ.get(DOWNLOAD_SETTING) is not None:
        return os.environ[DOWNLOAD_SETTING] == "1"
    try:
        import streamlit as st

        return str(st.secrets.get(DOWNLOAD_SETTING, "")) == "1"
    except Exception:  # noqa: BLE001 - no secrets file, or not running under Streamlit: stay offline
        return False


def _fetch_once(destination: Path, url: str, sha256: str, size: int, timeout: float,
                opener: Callable) -> None:
    """One attempt: stream into a temporary file, verify, then move it into place."""
    handle, temporary = tempfile.mkstemp(prefix=".download-", suffix=".part", dir=destination.parent)
    try:
        digest, received = hashlib.sha256(), 0
        with os.fdopen(handle, "wb") as out, opener(url, timeout=timeout) as response:
            final_url = response.geturl()
            if not final_url.startswith("https://"):
                raise ModelDownloadFailed(f"redirected to a non-HTTPS address ({final_url.split(':')[0]})")
            announced = response.headers.get("Content-Length")
            if announced is not None and int(announced) != size:
                raise ModelDownloadFailed(f"the server announced {announced} bytes, expected {size}")
            while chunk := response.read(CHUNK_BYTES):
                received += len(chunk)
                if received > size:
                    raise ModelDownloadFailed(f"more than the expected {size} bytes; stopped")
                digest.update(chunk)
                out.write(chunk)
        if received != size:
            raise ModelDownloadFailed(f"received {received} bytes, expected {size}")
        if digest.hexdigest() != sha256:
            raise ModelHashMismatch("The downloaded model does not match the frozen SHA-256 hash.")
        os.chmod(temporary, 0o644)  # temporary files are created private; give the usual read access
        os.replace(temporary, destination)  # atomic: the file appears complete or not at all
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def download_model(destination: Path, *, url: str = MODEL_URL, sha256: str = FROZEN_MODEL_SHA256,
                   size: int = MODEL_BYTES, attempts: int = ATTEMPTS, timeout: float = TIMEOUT_SECONDS,
                   retry_seconds: float = RETRY_SECONDS, opener: Callable = urllib.request.urlopen,
                   sleep: Callable[[float], None] = time.sleep) -> float:
    """Put the verified model at ``destination`` if it is not already there; returns the seconds taken.

    Raises ``ModelHashMismatch`` for wrong bytes (never retried) and
    ``ModelDownloadFailed`` after ``attempts`` failed tries. On any failure no
    file is left at ``destination`` and no temporary file remains.
    """
    destination = Path(destination)
    started = time.perf_counter()
    with _LOCK:
        if destination.exists():  # another session finished the download while this one waited
            return 0.0
        destination.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, attempts + 1):
            try:
                _fetch_once(destination, url, sha256, size, timeout, opener)
                seconds = time.perf_counter() - started
                LOG.info("model downloaded and SHA-256 verified in %.1f s (attempt %d)", seconds, attempt)
                return seconds
            except ModelHashMismatch:
                LOG.error("downloaded model rejected: SHA-256 does not match the frozen hash")
                raise
            except (OSError, ModelDownloadFailed, ValueError) as error:  # URLError and timeouts are OSErrors
                LOG.warning("model download attempt %d of %d failed: %s: %s",
                            attempt, attempts, type(error).__name__, error)
                if attempt == attempts:
                    raise ModelDownloadFailed(f"the model could not be downloaded after {attempts} attempts") \
                        from error
                sleep(retry_seconds)
    raise AssertionError("unreachable")  # pragma: no cover
