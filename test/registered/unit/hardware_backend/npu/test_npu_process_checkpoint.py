import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.hardware_backend.npu import checkpoint as checkpoint_module
from sglang.srt.hardware_backend.npu.checkpoint import (
    NpuProcessCheckpointBackend,
    is_restored_from_process_checkpoint,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_acl_runtime():
    lib = SimpleNamespace()
    for name in checkpoint_module._SNAPSHOT_API_NAMES:
        setattr(lib, name, MagicMock(return_value=0))
    return lib


class TestNpuProcessCheckpointBackend(unittest.TestCase):
    def setUp(self):
        self._old_runtime = checkpoint_module._acl_runtime
        self._old_loaded = checkpoint_module._acl_runtime_loaded
        checkpoint_module._acl_runtime = _fake_acl_runtime()
        checkpoint_module._acl_runtime_loaded = True

    def tearDown(self):
        checkpoint_module._acl_runtime = self._old_runtime
        checkpoint_module._acl_runtime_loaded = self._old_loaded

    def test_call_snapshot_api_passes_current_pid(self):
        checkpoint_module._call_snapshot_api("aclrtSnapShotProcessLock")

        api = checkpoint_module._acl_runtime.aclrtSnapShotProcessLock
        api.assert_called_once_with(os.getpid(), None)

    def test_call_snapshot_api_reports_a_failing_acl_error(self):
        checkpoint_module._acl_runtime.aclrtSnapShotProcessLock.return_value = 7

        with self.assertRaisesRegex(RuntimeError, "aclError 7"):
            checkpoint_module._call_snapshot_api("aclrtSnapShotProcessLock")

    def test_prepare_locks_then_backs_up(self):
        calls = []
        with patch.object(
            checkpoint_module,
            "_call_snapshot_api",
            side_effect=lambda name: calls.append(name),
        ), patch.object(checkpoint_module, "_synchronize_device") as sync:
            backend = NpuProcessCheckpointBackend()
            backend.prepare()

        self.assertEqual(
            calls,
            ["aclrtSnapShotProcessLock", "aclrtSnapShotProcessBackup"],
        )
        self.assertTrue(backend._prepared)
        sync.assert_called_once()

    def test_prepare_unlocks_when_backup_fails(self):
        calls = []

        def call(name):
            calls.append(name)
            if name == "aclrtSnapShotProcessBackup":
                raise RuntimeError("backup failed")

        with patch.object(
            checkpoint_module, "_call_snapshot_api", side_effect=call
        ), patch.object(checkpoint_module, "_synchronize_device"):
            backend = NpuProcessCheckpointBackend()
            with self.assertRaisesRegex(RuntimeError, "backup failed"):
                backend.prepare()

        self.assertEqual(
            calls,
            [
                "aclrtSnapShotProcessLock",
                "aclrtSnapShotProcessBackup",
                "aclrtSnapShotProcessUnlock",
            ],
        )
        self.assertFalse(backend._prepared)

    def test_restore_then_unlocks_a_restored_process(self):
        calls = []
        with patch.object(
            checkpoint_module,
            "is_restored_from_process_checkpoint",
            return_value=True,
        ), patch.object(
            checkpoint_module,
            "_call_snapshot_api",
            side_effect=calls.append,
        ), patch.object(checkpoint_module, "_synchronize_device"):
            backend = NpuProcessCheckpointBackend()
            backend._prepared = True
            backend.restore()

        self.assertEqual(
            calls,
            ["aclrtSnapShotProcessRestore", "aclrtSnapShotProcessUnlock"],
        )
        self.assertFalse(backend._prepared)

    def test_restore_unlocks_the_source_process(self):
        calls = []
        with patch.object(
            checkpoint_module,
            "is_restored_from_process_checkpoint",
            return_value=False,
        ), patch.object(
            checkpoint_module,
            "_call_snapshot_api",
            side_effect=calls.append,
        ), patch.object(checkpoint_module, "_synchronize_device"):
            backend = NpuProcessCheckpointBackend()
            backend._prepared = True
            backend.restore()

        self.assertEqual(calls, ["aclrtSnapShotProcessUnlock"])
        self.assertFalse(backend._prepared)

    def test_restore_failure_unlocks_the_restored_process(self):
        calls = []

        def call(name):
            calls.append(name)
            if name == "aclrtSnapShotProcessRestore":
                raise RuntimeError("restore failed")

        with patch.object(
            checkpoint_module,
            "is_restored_from_process_checkpoint",
            return_value=True,
        ), patch.object(
            checkpoint_module, "_call_snapshot_api", side_effect=call
        ), patch.object(checkpoint_module, "_synchronize_device"):
            backend = NpuProcessCheckpointBackend()
            backend._prepared = True
            with self.assertRaisesRegex(RuntimeError, "restore failed"):
                backend.restore()

        self.assertEqual(
            calls,
            ["aclrtSnapShotProcessRestore", "aclrtSnapShotProcessUnlock"],
        )
        self.assertFalse(backend._prepared)

    def test_abort_unlocks_a_prepared_process(self):
        calls = []
        with patch.object(
            checkpoint_module,
            "_call_snapshot_api",
            side_effect=calls.append,
        ):
            backend = NpuProcessCheckpointBackend()
            backend._prepared = True
            backend.abort()

        self.assertEqual(calls, ["aclrtSnapShotProcessUnlock"])
        self.assertFalse(backend._prepared)

    def test_prepare_is_a_noop_without_the_cann_snapshot_api(self):
        checkpoint_module._acl_runtime = None
        checkpoint_module._acl_runtime_loaded = False

        with patch.object(
            checkpoint_module, "_load_acl_runtime", return_value=None
        ), patch.object(checkpoint_module, "_call_snapshot_api") as call:
            backend = NpuProcessCheckpointBackend()
            backend.prepare()
            backend.restore()

        call.assert_not_called()
        self.assertFalse(backend._prepared)

    def test_restored_flag_accepts_the_grus_environment_and_marker(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "os.path.exists", return_value=False
        ):
            self.assertFalse(is_restored_from_process_checkpoint())
        with patch.dict(
            os.environ, {"GRUS_SNAPSHOT_RESTORED_FLAG": "true"}, clear=True
        ), patch("os.path.exists", return_value=False):
            self.assertTrue(is_restored_from_process_checkpoint())
        with patch.dict(os.environ, {}, clear=True), patch(
            "os.path.exists",
            side_effect=lambda path: path == "/root/.grusflag",
        ):
            self.assertTrue(is_restored_from_process_checkpoint())


if __name__ == "__main__":
    unittest.main()
