"""Model adapters for WALAR's publicly released components.

Uses CTFAlign for reference alignment and loads MetricX from a WALAR
checkout; no upstream code is copied into this repository.
"""

import importlib.util
import logging
from pathlib import Path
import sys

from .languages import configured_languages, detector_labels, language_rows
from .scoring import alignment_f1
from .metricx import MetricXReward


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class WalarComponents:
    def __init__(self, config):
        import fasttext
        self.device = config.get("device", "cuda:0")
        self.max_length = int(config.get("max_length", 1536))
        if self.max_length < 3:
            raise ValueError("max_length must be at least 3")
        self.lid = fasttext.load_model(config["glotlid_model"])
        self.available_labels = {label.removeprefix("__label__") for label in self.lid.get_labels()}
        self.languages = configured_languages(config, self.available_labels)
        self.cometkiwi_scorer = None
        if config.get("cometkiwi_weight", 0):
            from .cometkiwi import CometKiwiReward
            self.cometkiwi_scorer = CometKiwiReward(config)
        self.metricx_scorer = MetricXReward(config)
        self.alignment_scorer = ReferenceAlignment(config)

    def label(self, language):
        if language not in self.languages:
            return language_rows(language)[0]["entity_group"]
        return self.languages[language]

    def language_matches(self, text, language):
        # The batch API avoids fastText 0.9.3's single-string NumPy-2
        # copy=False conversion while preserving the same top-label result.
        label = self.lid.predict([text.replace("\n", " ").strip()])[0][0][0]
        expected = {self.label(language)} if language in self.languages else detector_labels(
            language, self.available_labels)
        return label.removeprefix("__label__") in expected

    def cometkiwi(self, source, hypothesis):
        if self.cometkiwi_scorer is None:
            raise RuntimeError("COMET-Kiwi was not enabled at initialization")
        return self.cometkiwi_scorer.score(source, hypothesis)

    def metricx(self, source, hypothesis, reference):
        return self.metricx_scorer.score(source, hypothesis, reference)

    def alignment(self, reference, hypothesis, reference_lang, target_lang):
        return self.alignment_scorer.alignment(reference, hypothesis, reference_lang, target_lang)


class ReferenceAlignment:
    """Production alignment component, usable without MetricX or language detectors."""

    def __init__(self, config):
        from ctfalign import WordAligner

        self.device = config.get("device", "cuda:0")
        self.languages = configured_languages(config)
        alignment_model = config.get("alignment_model", "BidirLM/BidirLM-1B-Embedding")
        is_bidirlm = alignment_model == "BidirLM/BidirLM-1B-Embedding"
        revision = config.get("alignment_revision", "transformers-v4" if is_bidirlm else None)
        if revision is not None:
            # CTFAlign's HFEncoder does not forward a revision to HF loaders.
            # Resolve a single snapshot for both tokenizer and custom model code.
            from huggingface_hub import snapshot_download
            alignment_model = snapshot_download(alignment_model, revision=revision)
        self.aligner = WordAligner.from_huggingface(
            alignment_model,
            method="ctfalign", mode="argmax", units="words",
            device=self.device,
            # Use the selected BidirLM hidden layer for word alignment.
            layer=config.get("alignment_layer", 15 if is_bidirlm else None),
            granularity="documents",
            trust_remote_code=config.get("alignment_trust_remote_code", is_bidirlm))
        encoder = self.aligner.encoder
        if getattr(encoder.model.config, "model_type", None) == "bidirlm":
            from transformers import AutoTokenizer
            from .bidirlm import BidirLMHiddenStates

            # Transformers 4.57.6 misidentifies this local custom config as
            # Mistral. BidirLM uses Gemma's Split(" ") tokenizer, not the
            # Mistral regex sequence; applying that patch changes tokenization
            # and crashes when indexing the standalone Split object.
            encoder.tokenizer = AutoTokenizer.from_pretrained(
                alignment_model, fix_mistral_regex=False)
            encoder.model = BidirLMHiddenStates(encoder.model, encoder.layer)
        self.han = None
        self.chinese_tokenizer = config.get("chinese_tokenizer")
        if any(label.startswith("cmn_") for label in self.languages.values()):
            import hanlp
            # Explicit path avoids an implicit tokenizer change for Chinese.
            self.han = hanlp.load(config["chinese_tokenizer"], devices=[])

    def label(self, language):
        if language not in self.languages:
            return language_rows(language)[0]["entity_group"]
        return self.languages[language]

    def words(self, text, language):
        if self.label(language).startswith("cmn_"):
            if self.han is None:
                import hanlp
                if not self.chinese_tokenizer:
                    raise ValueError("chinese_tokenizer is required for Mandarin word alignment")
                self.han = hanlp.load(self.chinese_tokenizer, devices=[])
            excluded = {",", '"', ".", "—", "(", ")", "/", "\\", "'", "：", "“", "”", "，", "。"}
            return [w for w in self.han(text) if w not in excluded]
        return text.split()

    def alignment(self, reference, hypothesis, reference_lang, target_lang):
        return self.details(reference, hypothesis, reference_lang, target_lang)["word_alignment"]

    def details(self, reference, hypothesis, reference_lang, target_lang):
        reference_words = self.words(reference, reference_lang)
        target_words = self.words(hypothesis, target_lang)
        pairs = []
        if reference_words and target_words:
            aligned_pairs, reference_words, target_words = self.aligner.align_with_units(
                " ".join(reference_words), " ".join(target_words))
            pairs = [(i, j) for i, j in aligned_pairs
                     if 0 <= i < len(reference_words) and 0 <= j < len(target_words)]
            if len(pairs) != len(aligned_pairs):
                logging.getLogger(__name__).warning(
                    "CTFAlign returned %d out-of-range pairs for %s to %s (%d and %d words)",
                    len(aligned_pairs) - len(pairs), reference_lang, target_lang,
                    len(reference_words), len(target_words))
        score = alignment_f1(
            pairs, range(len(reference_words)), range(len(target_words)),
            len(reference_words), len(target_words))
        return {"word_alignment": score,
                "reference_coverage": len({i for i, _ in pairs}) / len(reference_words) if reference_words else 0,
                "hypothesis_coverage": len({j for _, j in pairs}) / len(target_words) if target_words else 0,
                "reference_words": reference_words, "hypothesis_words": target_words,
                "pairs": pairs}
