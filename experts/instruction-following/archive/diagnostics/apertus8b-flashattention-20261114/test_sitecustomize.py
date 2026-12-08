# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the diagnostic FlashAttention wrapper."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PROBE_PATH = Path(__file__).with_name("sitecustomize.py")
SPEC = importlib.util.spec_from_file_location("ifgym_fa_probe_test", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class FakeTensor:
    def __init__(self, shape, values=None):
        self.shape = tuple(shape)
        self.dtype = "torch.float16"
        self.device = "cpu"
        self.requires_grad = True
        self._values = values

    def stride(self):
        return tuple(reversed(range(1, len(self.shape) + 1)))

    def detach(self):
        return self

    def to(self, **_kwargs):
        return self

    def reshape(self, *_shape):
        return self

    def tolist(self):
        return self._values


def backward(dout, q, k, v, out, softmax_lse, dq, dk, dv,
             cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    return None


class FlashAttentionProbeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        probe._PATCHED.clear()
        probe._LATEST_MICROBATCH_PACKING = None
        probe._MICROBATCH_PACKING_ID = 0
        self.log_patch = patch.object(probe, "_log", self.events.append)
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        self.torch_patch = patch.dict("sys.modules", {"torch": fake_torch})
        self.torch_patch.start()
        self.addCleanup(self.torch_patch.stop)

    def args(self):
        q = FakeTensor((7, 4, 8))
        k = FakeTensor((7, 4, 8))
        v = FakeTensor((7, 4, 8))
        cu = FakeTensor((3,), [0, 3, 7])
        dout = FakeTensor((7, 4, 8))
        return (dout, q, k, v, q, FakeTensor((4, 7)), q, k, v,
                cu, cu, 4, 4)

    def test_logs_shapes_cumulative_lengths_and_bounds_before_call(self):
        module = SimpleNamespace(__name__=probe._MODULE,
                                 _wrapped_flash_attn_varlen_backward=backward)
        probe._patch_module(module)

        module._wrapped_flash_attn_varlen_backward(*self.args())

        before = self.events[0]
        meta = before["metadata"]
        self.assertEqual(before["phase"], "before")
        self.assertEqual(meta["tensors"]["q"]["shape"], [7, 4, 8])
        self.assertEqual(meta["tensors"]["dout"]["stride"], [3, 2, 1])
        self.assertEqual(meta["cu_seqlens_q"]["values"], [0, 3, 7])
        self.assertTrue(meta["cu_seqlens_q"]["monotonic"])
        self.assertTrue(meta["cu_seqlens_q"]["ends_at_expected_total"])
        self.assertEqual(meta["true_max_sequence_lengths"]["q"], 4)
        self.assertEqual(meta["qkv_token_totals"]["q"], 7)
        self.assertEqual(self.events[-1]["phase"], "after")

    def test_opoverload_generic_signature_uses_schema_argument_names(self):
        def generic_op(*args, **kwargs):
            return None

        generic_op._schema = SimpleNamespace(
            arguments=[SimpleNamespace(name=name) for name in probe._FA27_VARLEN_BWD_ARGUMENTS]
        )
        metadata = probe._metadata(generic_op, self.args(), {})

        self.assertEqual(metadata["tensors"]["q"]["shape"], [7, 4, 8])
        self.assertEqual(metadata["cu_seqlens_q"]["values"], [0, 3, 7])
        self.assertEqual(metadata["scalars"]["max_seqlen_q"], 4)
        self.assertEqual(metadata["tensors"]["dout"]["shape"], [7, 4, 8])

        metadata_without_schema = probe._metadata(lambda *args, **kwargs: None, self.args(), {})
        self.assertEqual(metadata_without_schema["tensors"]["q"]["shape"], [7, 4, 8])
        self.assertEqual(metadata_without_schema["cu_seqlens_q"]["values"], [0, 3, 7])

    def test_records_microbatch_lengths_and_compares_kernel_boundaries(self):
        def get_flash_attention_kwargs(input_lengths):
            lengths = input_lengths.tolist()
            cumulative = [0]
            for length in lengths:
                cumulative.append(cumulative[-1] + length)
            return SimpleNamespace(
                cu_seqlens_q=FakeTensor((len(cumulative),), cumulative)
            )

        module = SimpleNamespace(
            __name__="nemo_rl.models.huggingface.common",
            get_flash_attention_kwargs=get_flash_attention_kwargs,
        )
        probe._patch_module(module)
        module.get_flash_attention_kwargs(FakeTensor((2,), [3, 4]))

        packing_event = next(event for event in self.events if event["event"] == "automodel_microbatch_packing")
        self.assertEqual(packing_event["input_lengths"], [3, 4])
        self.assertEqual(packing_event["microbatch_packing_id"], 0)
        self.assertEqual(packing_event["packed_group_lengths"], [[3, 4]])
        self.assertEqual(packing_event["expected_cu_seqlens_q"], [0, 3, 7])

        metadata = probe._metadata(backward, self.args(), {})
        self.assertEqual(metadata["q_boundaries_match_microbatch_lengths"], True)
        self.assertEqual(metadata["expected_microbatch_packing"]["microbatch_packing_id"], 0)

        collapsed_cu = FakeTensor((2,), [0, 7])
        collapsed_args = list(self.args())
        collapsed_args[9] = collapsed_cu
        collapsed_args[10] = collapsed_cu
        collapsed_metadata = probe._metadata(backward, tuple(collapsed_args), {})
        self.assertEqual(collapsed_metadata["q_boundaries_match_microbatch_lengths"], False)

    def test_exception_event_has_no_exception_message(self):
        def failing(*_args, **_kwargs):
            raise RuntimeError("sensitive input text")

        module = SimpleNamespace(__name__=probe._MODULE,
                                 _wrapped_flash_attn_varlen_backward=failing)
        probe._patch_module(module)
        with self.assertRaises(RuntimeError):
            module._wrapped_flash_attn_varlen_backward(*self.args())

        serialized = str(self.events)
        self.assertIn("RuntimeError", serialized)
        self.assertNotIn("sensitive input text", serialized)

    def test_sitecustomize_activates_at_worker_python_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_module = tmp_path / "flash_attn" / "flash_attn_interface.py"
            fake_module.parent.mkdir()
            fake_module.write_text(
                "import torch\n"
                "def _wrapped_flash_attn_varlen_backward():\n    return None\n",
                encoding="utf-8",
            )
            (fake_module.parent / "__init__.py").write_text("", encoding="utf-8")
            fake_nemo = tmp_path / "nemo_rl" / "models"
            (fake_nemo / "huggingface").mkdir(parents=True)
            (fake_nemo / "automodel").mkdir()
            for package in (tmp_path / "nemo_rl", fake_nemo,
                            fake_nemo / "huggingface", fake_nemo / "automodel"):
                (package / "__init__.py").write_text("", encoding="utf-8")
            (fake_nemo / "huggingface" / "common.py").write_text(
                "from types import SimpleNamespace\n"
                "def get_flash_attention_kwargs(input_lengths):\n"
                "    cumulative = [0]\n"
                "    for length in input_lengths: cumulative.append(cumulative[-1] + length)\n"
                "    return SimpleNamespace(cu_seqlens_q=cumulative)\n",
                encoding="utf-8",
            )
            (fake_nemo / "automodel" / "data.py").write_text(
                "from nemo_rl.models.huggingface.common import get_flash_attention_kwargs\n",
                encoding="utf-8",
            )
            fake_torch = tmp_path / "torch"
            fake_torch.mkdir()
            (fake_torch / "__init__.py").write_text(
                "__version__ = 'stub-torch'\n"
                "class Version: cuda = 'stub-cuda'\nversion = Version()\n"
                "class Props: name = 'stub-device'; major = 9; minor = 0\n"
                "class Cuda:\n"
                "    @staticmethod\n    def is_available(): return True\n"
                "    @staticmethod\n    def current_device(): return 0\n"
                "    @staticmethod\n    def get_device_properties(_index): return Props()\n"
                "    @staticmethod\n    def synchronize(): return None\n"
                "cuda = Cuda()\n",
                encoding="utf-8",
            )
            log_prefix = tmp_path / "probe"
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                (str(PROBE_PATH.parent), str(tmp_path), env.get("PYTHONPATH", ""))
            )
            env["IFGYM_FA_PROBE_LOG"] = str(log_prefix)
            result = subprocess.run(
                [sys.executable, "-c", (
                    "import os; import flash_attn.flash_attn_interface as fa; "
                    "import nemo_rl.models.automodel.data as data; "
                    "assert os.environ['CUDA_LAUNCH_BLOCKING'] == '1'; "
                    "assert os.environ['TORCH_SHOW_CPP_STACKTRACES'] == '1'; "
                    "data.get_flash_attention_kwargs([3, 4]); "
                    "fa._wrapped_flash_attn_varlen_backward()"
                )],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            log_path = next(tmp_path.glob("probe.rank-*.pid-*.jsonl"))
            events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["event"], "worker_start")
            self.assertEqual(
                sum(event.get("phase") == "before" for event in events),
                1,
            )
            backward_event = next(event for event in events if event["event"] == "flash_attn_varlen_backward")
            self.assertEqual(backward_event["cuda_launch_blocking"], "1")
            self.assertEqual(backward_event["torch_show_cpp_stacktraces"], "1")
            self.assertEqual(backward_event["torch_runtime"]["cuda_version"], "stub-cuda")
            self.assertEqual(backward_event["torch_runtime"]["device_name"], "stub-device")
            self.assertEqual(backward_event["torch_runtime"]["compute_capability"], [9, 0])
            packing_event = next(
                (event for event in events if event["event"] == "automodel_microbatch_packing"),
                None,
            )
            self.assertIsNotNone(packing_event, events)
            self.assertEqual(
                sum(event["event"] == "automodel_microbatch_packing" for event in events),
                1,
            )
            self.assertEqual(packing_event["input_lengths"], [3, 4])
            self.assertEqual(packing_event["expected_cu_seqlens_q"], [0, 3, 7])


if __name__ == "__main__":
    unittest.main()
