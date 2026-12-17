import unittest
from unittest.mock import Mock, patch

from sglang.srt.utils import torch_memory_saver_adapter as saver
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTorchMemorySaverAdapterPause(unittest.TestCase):
    def test_pause_synchronizes_the_device_before_unmap(self):
        events = []
        backend = Mock(enabled=True)
        backend.pause.side_effect = lambda tag: events.append(("pause", tag))
        with (
            patch.object(saver, "_memory_saver", backend, create=True),
            patch.object(saver, "get_device_module") as device,
        ):
            device.return_value.synchronize.side_effect = lambda: events.append(
                ("sync", None)
            )
            saver._TorchMemorySaverAdapterReal().pause("kv_cache")

        device.return_value.synchronize.assert_called_once()
        backend.pause.assert_called_once_with(tag="kv_cache")
        self.assertEqual(events, [("sync", None), ("pause", "kv_cache")])

    def test_disabled_saver_does_not_synchronize(self):
        backend = Mock(enabled=False)
        with (
            patch.object(saver, "_memory_saver", backend, create=True),
            patch.object(saver, "get_device_module") as device,
        ):
            saver._TorchMemorySaverAdapterReal().pause("kv_cache")

        device.assert_not_called()
        backend.pause.assert_called_once_with(tag="kv_cache")


if __name__ == "__main__":
    unittest.main()
