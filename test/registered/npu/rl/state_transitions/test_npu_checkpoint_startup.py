"""NPU test for HTTP ``--checkpoint-prepare-on-startup``.

The server prepares itself after warmup and before it is marked Up. It must
stop serving (``/ready`` 503) until ``/checkpoint/restore`` brings the KV cache
and generation back. This exercises the SGLang side of a process checkpoint;
the external CRIU/CANN snapshot capture is verified separately.
"""

import os
import shlex
import time
import unittest

import requests

from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.ascend.test_npu_rl_utils import (
    admin_headers,
    flush_cache,
    generation_signature,
    npu_rl_env,
    npu_server,
    post,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="nightly-test-1-npu-a3", nightly=True)

# CI uses the small Qwen3-0.6B fixture. For a model that needs different
# server arguments (for example Qwen3-VL), set both
# SGLANG_NPU_CHECKPOINT_MODEL and SGLANG_NPU_CHECKPOINT_SERVER_ARGS.
MODEL = os.environ.get("SGLANG_NPU_CHECKPOINT_MODEL", QWEN3_0_6B_WEIGHTS_PATH)
PROMPTS = (
    "The capital of France is",
    "1 + 1 =",
    "def hello():\n    return",
)
SERVER_ARGS = (
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disable-overlap-schedule",
    "--mem-fraction-static",
    "0.45",
    "--context-length",
    "512",
    "--max-running-requests",
    "4",
    "--enable-memory-saver",
)
_SERVER_ARGS_OVERRIDE = os.environ.get("SGLANG_NPU_CHECKPOINT_SERVER_ARGS")
if _SERVER_ARGS_OVERRIDE:
    SERVER_ARGS = tuple(shlex.split(_SERVER_ARGS_OVERRIDE))
elif "SGLANG_NPU_CHECKPOINT_MODEL" in os.environ:
    raise RuntimeError(
        "SGLANG_NPU_CHECKPOINT_MODEL requires SGLANG_NPU_CHECKPOINT_SERVER_ARGS "
        "so that the model-specific server arguments match the model."
    )
# npu_server waits for /health. With the default health-generation canary, a
# prepared (paused) server would hold that request and eventually report
# unhealthy, so make /health a plain readiness answer for this test.
ENV = {
    **npu_rl_env(),
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
}


def _wait_prepared(base_url: str, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        response = requests.get(
            base_url + "/checkpoint/status", headers=admin_headers(), timeout=30
        )
        last = f"{response.status_code}: {response.text[:300]}"
        if response.status_code == 500:
            raise AssertionError(f"checkpoint prepare failed: {last}")
        if response.status_code == 200 and response.json().get("state") == "prepared":
            return
        time.sleep(0.5)
    raise AssertionError(f"checkpoint did not become prepared: {last}")


def _wait_ready(base_url: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if requests.get(base_url + "/ready", timeout=5).status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server did not become ready after restore")


class TestNpuCheckpointPrepareOnStartup(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # Golden output from an otherwise identical server that never prepared.
        with npu_server(MODEL, extra_args=SERVER_ARGS, env=ENV) as base_url:
            flush_cache(base_url)
            cls.golden = generation_signature(base_url, PROMPTS)

        cls._server = npu_server(
            MODEL,
            extra_args=SERVER_ARGS + ("--checkpoint-prepare-on-startup",),
            env=ENV,
        )
        cls.base_url = cls._server.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._server.__exit__(None, None, None)

    def _assert_serves_golden(self):
        _wait_ready(self.base_url)
        flush_cache(self.base_url)
        self.assertEqual(
            generation_signature(self.base_url, PROMPTS),
            self.golden,
            "output changed after preparing and restoring the server",
        )

    def test_checkpoint_prepare_on_startup_lifecycle(self):
        _wait_prepared(self.base_url)
        status = requests.get(
            self.base_url + "/checkpoint/status",
            headers=admin_headers(),
            timeout=30,
        )
        self.assertEqual(status.status_code, 200, status.text)
        self.assertEqual(status.json()["state"], "prepared")

        # Prepared serves nothing, and a prepared cycle cannot be continued.
        ready = requests.get(self.base_url + "/ready", timeout=5)
        self.assertEqual(ready.status_code, 503)
        response = requests.post(
            self.base_url + "/continue_generation",
            json={},
            headers=admin_headers(),
            timeout=30,
        )
        self.assertEqual(response.status_code, 400, response.text)

        # Admin routes stay protected by the admin key.
        response = requests.post(
            self.base_url + "/checkpoint/prepare", timeout=120
        )
        self.assertEqual(response.status_code, 401, response.text)

        # /checkpoint/prepare is a no-op while already prepared.
        post(self.base_url, "/checkpoint/prepare", {})
        _wait_prepared(self.base_url)

        # Restoring brings the KV cache and generation back.
        post(self.base_url, "/checkpoint/restore", {})
        self._assert_serves_golden()

        # Restore is idempotent.
        post(self.base_url, "/checkpoint/restore", {})
        self._assert_serves_golden()

        # A prepared server can go through the cycle again.
        post(self.base_url, "/checkpoint/prepare", {})
        _wait_prepared(self.base_url)
        post(self.base_url, "/checkpoint/restore", {})
        self._assert_serves_golden()


if __name__ == "__main__":
    unittest.main()
