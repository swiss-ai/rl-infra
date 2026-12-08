"""Verify the document check reports the production coverage and reward bonus."""

import unittest
from unittest.mock import Mock

from check_alignment import document_examples, evaluate
from mt_reward.models import ReferenceAlignment, WalarComponents


class AlignmentCheckTests(unittest.TestCase):
    def test_report_uses_production_coverage_and_configured_weight(self):
        scorer = object.__new__(ReferenceAlignment)
        scorer.languages = {"deu_Latn": "deu_Latn"}
        scorer.aligner = Mock()
        scorer.aligner.align_with_units.return_value = (
            [(0, 0), (0, 1), (0, 1)], ["Hallo", "Welt"], ["Hallo", "du", "Welt"])
        row = evaluate(scorer, {"reference": "Hallo Welt", "hypothesis": "Hallo du Welt",
                                "target_lang": "deu_Latn"}, 10)
        self.assertEqual(row["reference_coverage"], 0.5)
        self.assertEqual(row["hypothesis_coverage"], 2 / 3)
        self.assertAlmostEqual(row["word_alignment"], 4 / 7)
        self.assertAlmostEqual(row["alignment_bonus"], 40 / 7)
        self.assertEqual(row["aligned_words"][0], ["Hallo", "Hallo"])
        production = object.__new__(WalarComponents)
        production.alignment_scorer = scorer
        self.assertEqual(production.alignment("Hallo Welt", "Hallo du Welt", "deu_Latn", "deu_Latn"),
                         row["word_alignment"])

    def test_default_documents_and_invalid_input(self):
        examples = document_examples()
        self.assertEqual(len(examples), 4)
        self.assertTrue(all(len(row["hypothesis"].split()) >= 60 for row in examples))
        self.assertTrue(all(row["reference"] == examples[0]["reference"] for row in examples))
        with self.assertRaises(ValueError):
            evaluate(Mock(), {"target_lang": "deu_Latn", "reference": "Hallo", "hypothesis": ""}, 20)

    def test_out_of_range_pairs_are_excluded_from_score_and_report(self):
        scorer = object.__new__(ReferenceAlignment)
        scorer.languages = {"deu_Latn": "deu_Latn"}
        scorer.aligner = Mock()
        invalid_pairs = [(2, 1), (1, 2), (-1, 1), (1, -1)]
        example = {"reference": "Hallo Welt", "hypothesis": "Hallo Welt",
                   "target_lang": "deu_Latn"}
        scorer.aligner.align_with_units.return_value = ([(0, 0), *invalid_pairs], ["Hallo", "Welt"], ["Hallo", "Welt"])
        with self.assertLogs("mt_reward.models", level="WARNING") as log:
            row = evaluate(scorer, example, 20)
        self.assertIn("4 out-of-range pairs", log.output[0])
        self.assertEqual(row["aligned_words"], [["Hallo", "Hallo"]])
        self.assertEqual(row["reference_coverage"], 0.5)
        self.assertEqual(row["hypothesis_coverage"], 0.5)
        self.assertEqual(row["word_alignment"], 0.5)

        scorer.aligner.align_with_units.return_value = (invalid_pairs, ["Hallo", "Welt"], ["Hallo", "Welt"])
        with self.assertLogs("mt_reward.models", level="WARNING") as log:
            row = evaluate(scorer, example, 20)
        self.assertIn("4 out-of-range pairs", log.output[0])
        self.assertEqual(row["aligned_words"], [])
        self.assertEqual(row["word_alignment"], 0.0)

    def test_scores_and_reports_the_units_returned_by_ctfalign(self):
        scorer = object.__new__(ReferenceAlignment)
        scorer.languages = {"deu_Latn": "deu_Latn"}
        scorer.aligner = Mock()
        scorer.aligner.align_with_units.return_value = (
            [(2, 1)], ["A", "B", "C"], ["D", "E"])

        row = evaluate(scorer, {"reference": "AB C", "hypothesis": "D E",
                                "target_lang": "deu_Latn"}, 20)
        scorer.aligner.align_with_units.assert_called_once_with("AB C", "D E")
        self.assertEqual(row["aligned_words"], [["C", "E"]])
        self.assertEqual(row["reference_coverage"], 1 / 3)
        self.assertEqual(row["hypothesis_coverage"], 1 / 2)
        self.assertAlmostEqual(row["word_alignment"], 0.4)
