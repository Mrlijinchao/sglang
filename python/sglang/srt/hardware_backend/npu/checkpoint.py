"""Ascend NPU device state for an external process checkpoint.

The generic process-checkpoint lifecycle in
``scheduler_components/checkpoint_manager.py`` pauses generation, drains the
scheduler and releases the KV cache, then an external orchestrator captures the
process. On CUDA the orchestrator saves and restores device state with
``cuda-checkpoint``. Ascend's CANN runtime instead lets the process that owns
the device context lock the runtime, move its device resources to host memory
and restore them, through the four ``aclrtSnapShotProcess*`` APIs.

This backend is only installed on NPU. The CANN snapshot interfaces are
experimental and may be absent from older toolkits; when they are unavailable
the backend logs a warning and leaves the existing KV-cache-only lifecycle
unchanged.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
from typing import List, Optional

logger = logging.getLogger(__name__)

_SNAPSHOT_API_NAMES = (
    "aclrtSnapShotProcessLock",
    "aclrtSnapShotProcessBackup",
    "aclrtSnapShotProcessRestore",
    "aclrtSnapShotProcessUnlock",
)
# GRUS sets this in a container restored from a host snapshot. vLLM Ascend and
# MindIE-Motor use the same environment variable and marker file for their
# container-snapshot integration.
_RESTORED_ENV = "GRUS_SNAPSHOT_RESTORED_FLAG"
_RESTORED_MARKER = "/root/.grusflag"

_acl_runtime: Optional[ctypes.CDLL] = None
_acl_runtime_loaded = False
_backend: Optional["NpuProcessCheckpointBackend"] = None


def _library_candidates() -> List[str]:
    candidates = ["libascendcl.so", "libacl_rt.so"]
    ascend_home = (
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/cann"
    )
    arch = "aarch64" if platform.machine() == "aarch64" else "x86_64"
    candidates.extend(
        [
            os.path.join(ascend_home, f"{arch}-linux", "lib64", "libascendcl.so"),
            os.path.join(ascend_home, f"{arch}-linux", "lib64", "libacl_rt.so"),
            os.path.join(
                "/usr/local/Ascend/ascend-toolkit/latest",
                f"{arch}-linux",
                "lib64",
                "libascendcl.so",
            ),
        ]
    )
    return list(dict.fromkeys(candidates))


def _load_acl_runtime() -> Optional[ctypes.CDLL]:
    global _acl_runtime, _acl_runtime_loaded
    if _acl_runtime_loaded:
        return _acl_runtime
    _acl_runtime_loaded = True
    for candidate in _library_candidates():
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        if all(hasattr(lib, name) for name in _SNAPSHOT_API_NAMES):
            _acl_runtime = lib
            logger.info("Loaded the CANN snapshot API from %s", candidate)
            return lib
    logger.warning(
        "The CANN runtime snapshot APIs (%s) are unavailable; process "
        "checkpointing on NPU will only release the KV cache and leave device "
        "state to the external orchestrator.",
        ", ".join(_SNAPSHOT_API_NAMES),
    )
    return None


def is_restored_from_process_checkpoint() -> bool:
    """Whether this process was started from a captured container snapshot."""
    flag = os.environ.get(_RESTORED_ENV, "")
    if flag.strip().lower() in ("1", "true", "yes", "on"):
        return True
    return os.path.exists(_RESTORED_MARKER)


def _synchronize_device() -> None:
    try:
        import torch
    except ImportError:
        return
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        npu.synchronize()


def _call_snapshot_api(api_name: str) -> None:
    lib = _load_acl_runtime()
    if lib is None:
        raise RuntimeError(
            f"The CANN snapshot API {api_name} is unavailable; "
            "install a CANN toolkit that provides the process snapshot APIs."
        )
    api = getattr(lib, api_name)
    api.argtypes = [ctypes.c_int, ctypes.c_void_p]
    api.restype = ctypes.c_int
    result = api(os.getpid(), None)
    if result != 0:
        raise RuntimeError(
            f"{api_name}(pid={os.getpid()}) failed with aclError {result}"
        )


class NpuProcessCheckpointBackend:
    """The device-state side of one scheduler's checkpoint lifecycle."""

    def __init__(self) -> None:
        self._prepared = False

    @property
    def available(self) -> bool:
        return _load_acl_runtime() is not None

    def prepare(self) -> None:
        """Lock the runtime and move device resources to host memory.

        The caller must have stopped device work first. After this returns the
        device runtime is locked, so the process must not issue further runtime
        calls until :meth:`restore` or :meth:`abort`.
        """
        if _load_acl_runtime() is None:
            return
        _synchronize_device()
        _call_snapshot_api("aclrtSnapShotProcessLock")
        try:
            _call_snapshot_api("aclrtSnapShotProcessBackup")
        except Exception:
            self._unlock_best_effort()
            raise
        self._prepared = True
        logger.info("Backed up NPU device state for the process checkpoint")

    def restore(self) -> None:
        """Resume device use after a capture, in place or in a restored process."""
        if not self._prepared:
            return
        try:
            if is_restored_from_process_checkpoint():
                # CANN transitions BACKED_UP -> LOCKED on Restore. Unlock is
                # required before the process may use the runtime again.
                try:
                    _call_snapshot_api("aclrtSnapShotProcessRestore")
                except Exception:
                    self._unlock_best_effort()
                    raise
                _call_snapshot_api("aclrtSnapShotProcessUnlock")
                logger.info("Restored NPU device state from the process checkpoint")
            else:
                _call_snapshot_api("aclrtSnapShotProcessUnlock")
                logger.info("Unlocked the NPU runtime after the process capture")
        finally:
            self._prepared = False
        _synchronize_device()

    def abort(self) -> None:
        """Best-effort unlock after a prepare that must not be captured."""
        if not self._prepared:
            return
        try:
            _call_snapshot_api("aclrtSnapShotProcessUnlock")
        except Exception:
            logger.exception("Failed to abort the NPU process-checkpoint prepare")
        finally:
            self._prepared = False

    def _unlock_best_effort(self) -> None:
        try:
            _call_snapshot_api("aclrtSnapShotProcessUnlock")
        except Exception:
            logger.exception("Failed to unlock the NPU runtime after a snapshot error")


def get_npu_process_checkpoint_backend() -> NpuProcessCheckpointBackend:
    global _backend
    if _backend is None:
        _backend = NpuProcessCheckpointBackend()
    return _backend
