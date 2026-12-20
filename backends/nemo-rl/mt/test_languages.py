"""Reviewed language mapping and GlotLID alias regression tests."""
import unittest

from mt_reward.languages import detector_labels, language_name, configured_languages, rows
from mt_reward.prompts import format_example
from mt_reward.models import WalarComponents
from unittest.mock import Mock


class LanguageTests(unittest.TestCase):
    def test_names_and_iso_input(self):
        self.assertEqual(language_name('eng'), 'English')
        self.assertEqual(language_name('spa'), 'Spanish')
        self.assertEqual(language_name('spa_Latn'), 'Spanish')
        self.assertEqual(language_name('deu_Latn'), 'German')
        with self.assertRaises(ValueError):
            format_example(dict(source='Hello', reference='Hallo', source_lang='en', target_lang='de'), 0)
        with self.assertRaises(ValueError):
            configured_languages({'languages': {'en': 'eng_Latn'}})

    def test_reviewed_aliases(self):
        self.assertEqual(detector_labels('pes', {'fas_Arab'}), {'fas_Arab'})
        self.assertEqual(detector_labels('cmn_Hans', {'cmn_Hani', 'cmn_Hant'}), {'cmn_Hani'})
        self.assertEqual(detector_labels('cmn', {'cmn_Hani', 'cmn_Hant'}), {'cmn_Hani', 'cmn_Hant'})
        self.assertEqual(detector_labels('kor', {'kor_Hang', 'kor_Kore'}), {'kor_Hang', 'kor_Kore'})

    def test_missing_detector_class_and_override(self):
        with self.assertRaises(ValueError):
            detector_labels('pes', {'eng_Latn'})
        self.assertEqual(configured_languages({'languages': {'pes': 'fas_Arab'}}, {'fas_Arab'}),
                         {'pes': 'fas_Arab'})

    def test_traditional_mandarin_detector_fallback(self):
        self.assertEqual(detector_labels('cmn_Hant', {'cmn_Hani'}), {'cmn_Hani'})
        self.assertEqual(detector_labels('cmn_Hant', {'cmn_Hant', 'cmn_Hani'}), {'cmn_Hant'})
        with self.assertRaises(ValueError):
            detector_labels('cmn_Hant', {'cmn_Hans', 'yue_Hani'})

    def test_uzbek_detector_fallback_preserves_script(self):
        macro_labels = {'uzb_Latn', 'uzb_Cyrl'}
        self.assertEqual(detector_labels('uzn_Latn', macro_labels), {'uzb_Latn'})
        self.assertEqual(detector_labels('uzn_Cyrl', macro_labels), {'uzb_Cyrl'})
        self.assertEqual(detector_labels('uzn', macro_labels), macro_labels)
        self.assertEqual(detector_labels('uzn_Latn', macro_labels | {'uzn_Latn'}), {'uzn_Latn'})
        with self.assertRaises(ValueError):
            detector_labels('uzn_Latn', {'uzb_Cyrl'})

    def test_detector_uses_table_without_overrides(self):
        model = object.__new__(WalarComponents)
        model.languages = {}
        model.available_labels = {'fas_Arab', 'eng_Latn'}
        model.lid = Mock()
        model.lid.predict.return_value = ([["__label__fas_Arab"]], [[0.99]])
        self.assertTrue(model.language_matches('Persian text', 'pes'))
        self.assertFalse(model.language_matches('Persian text', 'eng'))

    def test_every_mapped_language_has_a_readable_prompt_name(self):
        for row in rows():
            code = row["entity_id"]
            with self.subTest(code=code):
                expected = row["iso_name"] or row["language_name_full"]
                self.assertTrue(expected.strip())
                self.assertEqual(language_name(code), expected)
                pair = {"source_lang": code, "target_lang": "deu_Latn",
                        "source": "SOURCE_TEXT", "reference": "REFERENCE"}
                if code == "roh_Latn":
                    pair["romansh_variety"] = "rm-sursilv"
                example = format_example(pair, 0)
                self.assertIn(expected, example["prompt"])
                self.assertIn("German", example["prompt"])
                self.assertNotIn(code, example["prompt"])
                self.assertEqual(example["source_lang"], code)
