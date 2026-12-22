"""Exercise policy prompt rendering without loading the reward models."""

import unittest

from mt_reward.prompts import ROMANSH_VARIETIES, TEMPLATES, format_example


class RomanshPrompts(unittest.TestCase):
    def test_all_templates_show_variety_on_the_requested_side(self):
        for label, name in ROMANSH_VARIETIES.items():
            for src, tgt in [("eng_Latn", "roh_Latn"), ("roh_Latn", "eng_Latn")]:
                row = dict(source_lang=src, target_lang=tgt, source="INPUT", reference="SECRET", romansh_variety=label)
                names = {"eng_Latn": "English", "roh_Latn": f"Romansh ({name})"}
                seen = set()
                for index in range(64):
                    item = format_example(row, index)
                    template = item["template_id"]
                    seen.add(template)
                    expected = TEMPLATES[template].format(source_language=names[src], target_language=names[tgt],
                                                          source=row["source"])
                    self.assertEqual(item["prompt"], expected)
                    self.assertEqual((item["source_lang"], item["target_lang"]), (src, tgt))
                self.assertEqual(seen, set(range(len(TEMPLATES))))

    def test_require_a_known_variety_only_for_romansh(self):
        row = dict(source_lang="roh_Latn", target_lang="eng_Latn", source="INPUT", reference="SECRET")
        for label in [None, "unknown", ""]:
            with self.assertRaises(ValueError):
                format_example(dict(row, romansh_variety=label), 0)
        row["source_lang"] = "cym_Latn"
        self.assertEqual(format_example(row, 1), format_example(dict(row, romansh_variety=None), 1))
        with self.assertRaises(ValueError):
            format_example(dict(row, romansh_variety="rm-puter"), 0)
