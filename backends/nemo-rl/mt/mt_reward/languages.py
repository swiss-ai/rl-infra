"""Language names and detector labels from the reviewed dataset mapping."""

import csv
from functools import lru_cache
from pathlib import Path
import re


DETECTOR_FALLBACKS = {
    "cmn_Hant": {"cmn_Hani"},
    "uzn": {"uzb_Latn", "uzb_Cyrl"},
    "uzn_Latn": {"uzb_Latn"},
    "uzn_Cyrl": {"uzb_Cyrl"},
}


@lru_cache(maxsize=1)
def rows():
    with (Path(__file__).parent / "lang_map" / "language_code_mapping_final.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        return tuple(csv.DictReader(stream))


def validate_language(code):
    if not isinstance(code, str) or not re.fullmatch(r"[a-z]{3}(?:_[A-Za-z0-9]+)*", code):
        raise ValueError(f"Expected ISO 639-3 language code (optionally with script/variant), got {code!r}")
    return code


@lru_cache(maxsize=None)
def language_rows(code):
    validate_language(code)
    matches = [row for row in rows() if code == row["iso639_3"] or code == row["entity_id"]
               or code == row["entity_group"] or code in
               (row["FineTranslations_code"], row["FLORES+_code"], row["BOUQuET_code"])]
    if not matches:
        raise ValueError(f"Unsupported ISO 639-3 language code: {code}")
    groups = {row["entity_group"] for row in matches}
    return tuple(row for row in rows() if row["entity_group"] in groups)


@lru_cache(maxsize=None)
def language_name(code):
    matches = language_rows(code)
    if "_" not in code:
        return next((row["iso_name"] for row in matches if row["iso639_3"] == code),
                    matches[0]["iso_name"])
    # Prefer the exact row before considering reviewed aliases. Prompt names
    # describe the language; script-qualified identifiers stay in metadata.
    row = next((row for row in matches if row["entity_id"] == code), matches[0])
    return row["iso_name"] or row["language_name_full"]


def detector_labels(code, available):
    # Reviewed groups include aliases such as pes/fas and cmn_Hans/cmn_Hani.
    candidates = {row["iso639_3"] + "_" + row["iso15924"] for row in language_rows(code)}
    labels = candidates & available
    if not labels:
        labels = DETECTOR_FALLBACKS.get(code, set()) & available
    if not labels:
        raise ValueError(f"No GlotLID label available for {code}; configure languages explicitly")
    return labels


def configured_languages(config, available=None):
    overrides = config.get("languages", {})
    for code, label in overrides.items():
        validate_language(code)
        if not isinstance(label, str) or not re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", label):
            raise ValueError("languages must map ISO 639-3 codes to GlotLID labels, e.g. eng: eng_Latn")
        if available is not None and label not in available:
            raise ValueError(f"Language label absent from detector: {label}")
    return overrides
