"""Exercise IFGym's native Apertus 2 route with the pinned encoder and real tokenizer.

Set IFGYM_CHONK_MODEL_DIR and IFGYM_NEMO_RL_DIR inside the training image.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

import yaml

MODEL = os.environ.get("IFGYM_CHONK_MODEL_DIR")
CHECKOUT = os.environ.get("IFGYM_NEMO_RL_DIR")
HERE = Path(__file__).resolve().parents[1] / "runtime"


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(MODEL and CHECKOUT, "requires the actual Chonk tokenizer and pinned runtime")
class ChonkNativeChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from apertus_common import load_encoding
        from transformers import AutoTokenizer
        cls.encoding = load_encoding(MODEL)
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        cls.native = load_source("ifgym_native_format_test", Path(CHECKOUT) / "nemo_rl/data/apertus2_format.py")
        cls.splice = load_source("ifgym_native_splice_test", Path(CHECKOUT) / "nemo_rl/models/generation/openai_server_utils.py")
        cls.system = (HERE.parents[3] / "shared/frames/apertus2-system.json").read_text()
        print("Actual tokenizer EOS:", cls.tokenizer.eos_token, cls.tokenizer.eos_token_id)

    def prompt(self, text="First instruction"):
        return self.native.encode_chat_prompt(MODEL, system_prompt=self.system,
            messages=[{"role": "user", "content": text}], tools=None)

    def test_both_ifgym_recipes_select_the_canonical_gym_route(self):
        canonical = yaml.safe_load((HERE.parents[3] / "experts/code/archive/code-gen-sft.yaml").read_text())
        for model in ("chonk-v3", "chonk-v3-14n"):
            sys.path.insert(0, str(HERE.parents[1] / "archive/runtime"))
            from workflow import MODELS, effective_config
            recipe = effective_config(HERE.parents[1] / "archive/runtime" / MODELS[model], Path(CHECKOUT))
            generation = recipe["policy"]["generation"]
            for key in ("output_format", "system_prompt_file", "stop_token_ids", "stop_strings"):
                self.assertEqual(generation[key], canonical["policy"]["generation"][key])
            self.assertEqual(generation["vllm_cfg"]["http_server_serving_chat_kwargs"]["chat_template"],
                             "${policy.tokenizer.chat_template}")

    def test_old_template_reproduces_the_eos_zero_failure(self):
        old = "{{ bos_token }}{% for message in messages %}{{ message['content'] }}{% endfor %}"
        history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": ""}]
        prefix = self.tokenizer.apply_chat_template(history, chat_template=old, tokenize=True)
        whole = self.tokenizer.apply_chat_template(history + [{"role": "user", "content": "second"}],
                                                  chat_template=old, tokenize=True)
        # Transformers 5 can return BatchEncoding instead of the bare ID list.
        prefix = list(getattr(prefix, "input_ids", prefix))
        whole = list(getattr(whole, "input_ids", whole))
        with self.assertRaisesRegex(AssertionError, "EOS token #0"):
            self.splice.replace_prefix_tokens(self.tokenizer, prefix + [self.tokenizer.eos_token_id],
                                               prefix, whole)

    def test_first_prompt_matches_supported_encoder_and_closes_input(self):
        self.assertEqual(self.prompt("Hi"), self.native.encode_prompt(
            MODEL, system_prompt=self.system, user_text="Hi"))
        self.assertEqual(self.prompt()[-1], self.encoding.controls.input_end)

    def test_user_control_text_is_encoded_as_payload(self):
        regular = self.prompt("ordinary text")
        control_text = self.prompt("<|hdr|><|wait|>")
        self.assertEqual(control_text.count(9),
                         regular.count(9))

    def test_reply_is_parsed_without_thinking_and_claim_payloads(self):
        from apertus_common import Think, Claim, Reply, Wait
        tokens = self.encoding.encode_items([Think(payload="private"), Claim(payload="answer"),
                                            Reply(payload="The scored response"), Wait()])
        result = self.native.parse_output(MODEL, tokens, truncated=False)
        self.assertIsNone(result.error)
        self.assertEqual(self.native.frame_text(result, "reply"), "The scored response")

    def test_multiturn_preserves_exact_generated_prefix(self):
        from apertus_common import Think, Reply, Wait, User
        prefix = self.prompt()
        messages = [{"role": "user", "content": "First instruction"}]
        for turn in range(3):
            burst = self.encoding.encode_items([Think(payload=f"reason {turn}"),
                                                Reply(payload=f"reply {turn}"), Wait()])
            prefix += burst
            messages += [{"role": "assistant", "content": f"reply {turn}"},
                         {"role": "user", "content": f"instruction {turn + 1}"}]
            extended = self.native.extend_chat_prompt(MODEL, prefix_token_ids=prefix, messages=messages)
            self.assertEqual(extended, prefix + self.encoding.encode_items([User(payload=f"instruction {turn + 1}")]))
            self.assertEqual(extended[:len(prefix)], prefix)
            prefix = extended

    def test_empty_assistant_still_preserves_its_generated_burst(self):
        from apertus_common import Wait, User
        prefix = self.prompt() + self.encoding.encode_items([Wait()])
        messages = [{"role": "user", "content": "First instruction"},
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "Continue"}]
        self.assertEqual(self.native.extend_chat_prompt(MODEL, prefix_token_ids=prefix, messages=messages),
                         prefix + self.encoding.encode_items([User(payload="Continue")]))

    def test_tool_result_preserves_generated_call_counter_and_prefix(self):
        from apertus_common import Call, Result, Wait
        tool = {"type": "function", "function": {"name": "get_weather",
                "description": "Weather", "parameters": {"type": "object", "properties": {}}}}
        first = self.native.encode_chat_prompt(MODEL, system_prompt=self.system,
            messages=[{"role": "user", "content": "Weather?"}], tools=[tool])
        prefix = first + self.encoding.encode_items([
            Call(name="get_weather", counter=3, payload="{}"), Wait()])
        messages = [{"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": None,
                     "tool_calls": [{"id": "call_a", "type": "function",
                                    "function": {"name": "get_weather", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_a", "content": "Cold."}]
        extended = self.native.extend_chat_prompt(MODEL, prefix_token_ids=prefix, messages=messages)
        self.assertEqual(extended, prefix + self.encoding.encode_items([
            Result(name="get_weather", counter=3, payload="Cold.")]))

    def test_unfinished_burst_fails_instead_of_changing_training_tokens(self):
        from apertus_common import Reply
        prefix = self.prompt() + self.encoding.encode_items([Reply(payload="unfinished")])
        with self.assertRaisesRegex(AssertionError, "ended at"):
            self.native.extend_chat_prompt(MODEL, prefix_token_ids=prefix,
                messages=[{"role": "assistant", "content": "unfinished"}, {"role": "user", "content": "next"}])


class NativeDependencySelectionTests(unittest.TestCase):
    def selection(self, output_format="", sft_export=""):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            pin = Path(directory) / "pin"
            pin.write_text("APERTUS_COMMON_COMMIT=494c2be79080aa8fbcd46409b96560f72707cd69\n")
            source = (HERE.parents[3] / "run.sh").read_text()
            block = source.split("# The Apertus 2 message format", 1)[1].split('echo "Task:', 1)[0]
            block = "# The Apertus 2 message format" + block
            shell = """set -euo pipefail
cfg() { case "$1" in sft_export) printf %s "$FIXTURE_SFT";; policy.generation.output_format) printf %s "$FIXTURE_FORMAT";; esac; }
OVR=()
PYDEPS_PKGS='' PYDEPS_PKGS_PY313=''
""" + block + """
printf '%s\\n' "$PYDEPS" "${PYDEPS_APERTUS2-}" "${SRC-}" "${DST-}"
"""
            env = {"PATH": os.environ["PATH"], "SCRATCH": "/scratch/fixture",
                   "RECIPE": "/fixture/recipe.yaml", "PIN_FILE": str(pin),
                   "PYDEPS": "/scratch/fixture/nemo-rl-apertus2/pydeps-gym",
                   "FIXTURE_FORMAT": output_format, "FIXTURE_SFT": sft_export}
            return subprocess.run(["bash", "-c", shell], env=env, check=True,
                                  capture_output=True, text=True).stdout.splitlines()

    def test_native_gym_selects_pinned_overlay_without_staging_an_export(self):
        overlay, checkout, source, destination = self.selection("apertus2")
        self.assertTrue(overlay.startswith("/scratch/fixture/nemo-rl-apertus2/pydeps-"))
        self.assertNotEqual(overlay, "/scratch/fixture/nemo-rl-apertus2/pydeps-gym")
        self.assertTrue(checkout.endswith("/apertus-common-494c2be79"))
        self.assertEqual((source, destination), ("", ""))

    def test_plain_gym_keeps_its_existing_overlay(self):
        self.assertEqual(self.selection(), ["/scratch/fixture/nemo-rl-apertus2/pydeps-gym", "", "", ""])

    def test_sft_export_keeps_dependency_and_staging_behavior(self):
        overlay, checkout, source, destination = self.selection("apertus2", sft_export="exports/sft-model")
        self.assertTrue(overlay.startswith("/scratch/fixture/nemo-rl-apertus2/pydeps-"))
        self.assertTrue(checkout.endswith("494c2be79"))
        self.assertEqual(source, "/scratch/fixture/exports/sft-model")
        self.assertEqual(destination, "/scratch/fixture/models/sft-model")


if __name__ == "__main__":
    unittest.main()
