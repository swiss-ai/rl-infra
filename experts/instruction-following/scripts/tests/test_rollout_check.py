"""Validate that the saved-rollout checker detects per-turn message misalignment."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_rollouts import inspect_rollout


class RolloutCheckTests(unittest.TestCase):
    def test_multiple_turns_match_messages_and_reject_missing_message(self):
        row = {'info': {'sample_id': 'episode', 'turn_rewards': [1, 0], 'turn_details': [{}, {}]},
               'response': {'output': [{'role': 'assistant'}, {'role': 'user'}, {'role': 'assistant'}]}}
        self.assertEqual(inspect_rollout(row, {'episode': 2})['regime'], 'multi_turn')
        row['response']['output'].pop()
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            inspect_rollout(row, {'episode': 2})

    def test_reasoning_and_final_share_a_turn_and_reasoning_only_still_counts(self):
        row = {'info': {'sample_id': 'episode', 'turn_rewards': [1, 0], 'turn_details': [{}, {}]},
               'response': {'output': [{'type': 'reasoning'}, {'role': 'assistant'},
                                       {'role': 'user'}, {'type': 'reasoning'}]}}
        self.assertEqual(inspect_rollout(row, {'episode': 2})['turns'], 2)
