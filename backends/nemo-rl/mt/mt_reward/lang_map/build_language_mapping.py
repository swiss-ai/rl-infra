import csv, json, re, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "downloads"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "language_code_mapping.csv"

SOURCES = {
    "ft_subsets.csv": "https://huggingface.co/datasets/HuggingFaceFW/finetranslations/resolve/main/subsets.csv",
    "flores_readme.md": "https://huggingface.co/datasets/openlanguagedata/flores_plus/resolve/main/README.md",
    "flores_dev.json": "https://huggingface.co/api/datasets/openlanguagedata/flores_plus/tree/main/dev",
    "flores_devtest.json": "https://huggingface.co/api/datasets/openlanguagedata/flores_plus/tree/main/devtest",
    "bouquet_readme.md": "https://huggingface.co/datasets/facebook/bouquet/resolve/main/README.md",
    "iso.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3.tab",
    "macro.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3-macrolanguages.tab",
    "glottolog.csv": "https://raw.githubusercontent.com/glottolog/glottolog-cldf/master/cldf/languages.csv",
}


def fetch(name):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    return path.read_text(encoding="utf-8")


SCRIPT_NAMES = {
    "Latn": "Latin", "Cyrl": "Cyrillic", "Arab": "Arabic", "Deva": "Devanagari", "Beng": "Bengali",
    "Hans": "Simplified Han", "Hant": "Traditional Han", "Hani": "Han (unspecified)", "Hang": "Hangul",
    "Kore": "Korean (Hangul+Han)", "Jpan": "Japanese", "Grek": "Greek", "Hebr": "Hebrew", "Thai": "Thai",
    "Taml": "Tamil", "Telu": "Telugu", "Knda": "Kannada", "Mlym": "Malayalam", "Gujr": "Gujarati",
    "Guru": "Gurmukhi", "Orya": "Odia", "Ethi": "Ethiopic", "Cans": "Canadian Aboriginal Syllabics",
    "Mong": "Mongolian", "Mtei": "Meetei Mayek", "Olck": "Ol Chiki", "Tfng": "Tifinagh", "Cakm": "Chakma",
    "Cher": "Cherokee", "Armn": "Armenian", "Geor": "Georgian", "Khmr": "Khmer", "Laoo": "Lao",
    "Mymr": "Myanmar", "Sinh": "Sinhala", "Tibt": "Tibetan", "Syrc": "Syriac", "Thaa": "Thaana",
    "Glag": "Glagolitic", "Copt": "Coptic", "Goth": "Gothic", "Runr": "Runic", "Nkoo": "N’Ko",
    "Vaii": "Vai", "Adlm": "Adlam", "Bamu": "Bamum", "Brah": "Brahmi", "Tglg": "Tagalog", "Java": "Javanese",
    "Bali": "Balinese", "Sund": "Sundanese", "Batk": "Batak", "Bugi": "Buginese", "Rjng": "Rejang",
    "Lana": "Tai Tham", "Talu": "New Tai Lue", "Lisu": "Fraser (Lisu)", "Mand": "Mandaic", "Samr": "Samaritan",
    "Xsux": "Cuneiform", "Egyp": "Egyptian hieroglyphs", "Phnx": "Phoenician", "Ogam": "Ogham",
    "Ital": "Old Italic", "Yiii": "Yi", "Tale": "Tai Le", "Limb": "Limbu", "Saur": "Saurashtra",
    "Shaw": "Shavian", "Dsrt": "Deseret", "Osma": "Osmanya", "Sylo": "Syloti Nagri", "Tirh": "Tirhuta",
    "Newa": "Newa", "Sarb": "Old South Arabian", "Narb": "Old North Arabian", "Nbat": "Nabataean",
    "Palm": "Palmyrene", "Hung": "Old Hungarian", "Orkh": "Old Turkic", "Kali": "Kayah Li", "Cham": "Cham",
    "Lepc": "Lepcha", "Sora": "Sora Sompeng", "Takr": "Takri", "Modi": "Modi", "Sidd": "Siddham",
    "Wara": "Warang Citi", "Mahj": "Mahajani", "Hmng": "Pahawh Hmong", "Plrd": "Pollard", "Kits": "Khitan",
    "Tang": "Tangut", "Nshu": "Nushu", "Kana": "Katakana", "Hira": "Hiragana", "Zyyy": "Common",
    "Zzzz": "Unknown",
}

WMT24PP = {
    "ar_EG": ("arb", "Arab", "Arabic as spoken in Egypt; check whether refs are MSA or Egyptian (arz)"),
    "ar_SA": ("arb", "Arab", ""), "bg_BG": ("bul", "Cyrl", ""), "bn_IN": ("ben", "Beng", ""),
    "ca_ES": ("cat", "Latn", ""), "cs_CZ": ("ces", "Latn", ""), "da_DK": ("dan", "Latn", ""),
    "de_DE": ("deu", "Latn", ""), "el_GR": ("ell", "Grek", ""), "es_MX": ("spa", "Latn", "Mexican Spanish"),
    "et_EE": ("ekk", "Latn", "2-letter et = macrolanguage est; individual ekk"),
    "fa_IR": ("pes", "Arab", "2-letter fa = macrolanguage fas; individual pes (Iranian Persian)"),
    "fi_FI": ("fin", "Latn", ""), "fil_PH": ("fil", "Latn", ""), "fr_CA": ("fra", "Latn", "Canadian French"),
    "fr_FR": ("fra", "Latn", "France French"), "gu_IN": ("guj", "Gujr", ""), "he_IL": ("heb", "Hebr", ""),
    "hi_IN": ("hin", "Deva", ""), "hr_HR": ("hrv", "Latn", ""), "hu_HU": ("hun", "Latn", ""),
    "id_ID": ("ind", "Latn", ""), "is_IS": ("isl", "Latn", ""), "it_IT": ("ita", "Latn", ""),
    "ja_JP": ("jpn", "Jpan", ""), "kn_IN": ("kan", "Knda", ""), "ko_KR": ("kor", "Hang", ""),
    "lt_LT": ("lit", "Latn", ""), "lv_LV": ("lvs", "Latn", "2-letter lv = macrolanguage lav; individual lvs"),
    "ml_IN": ("mal", "Mlym", ""), "mr_IN": ("mar", "Deva", ""), "nl_NL": ("nld", "Latn", ""),
    "no_NO": ("nob", "Latn", "2-letter no = macrolanguage nor; Bokmal assumed, verify"),
    "pa_IN": ("pan", "Guru", ""), "pl_PL": ("pol", "Latn", ""), "pt_BR": ("por", "Latn", "Brazilian Portuguese"),
    "pt_PT": ("por", "Latn", "European Portuguese"), "ro_RO": ("ron", "Latn", ""), "ru_RU": ("rus", "Cyrl", ""),
    "sk_SK": ("slk", "Latn", ""), "sl_SI": ("slv", "Latn", ""),
    "sr_RS": ("srp", "Cyrl", "script not stated in code; Cyrillic assumed, verify against the data"),
    "sv_SE": ("swe", "Latn", ""), "sw_KE": ("swh", "Latn", "Kenyan Swahili"),
    "sw_TZ": ("swh", "Latn", "Tanzanian Swahili"), "ta_IN": ("tam", "Taml", ""), "te_IN": ("tel", "Telu", ""),
    "th_TH": ("tha", "Thai", ""), "tr_TR": ("tur", "Latn", ""), "uk_UA": ("ukr", "Cyrl", ""),
    "ur_PK": ("urd", "Arab", ""), "vi_VN": ("vie", "Latn", ""), "zh_CN": ("cmn", "Hans", ""),
    "zh_TW": ("cmn", "Hant", ""), "zu_ZA": ("zul", "Latn", ""),
}

SCRIPT_ALIASES = {"Hang": {"Kore"}, "Kore": {"Hang", "Hani"}, "Hani": {"Hans", "Hant", "Kore"},
                  "Hans": {"Hani"}, "Hant": {"Hani"}}
GLOTTOCODE = re.compile(r"[a-z]{4}\d{4}")
DATASETS = ["FT", "FL", "BQ", "WMT"]


def read_tsv(name):
    return csv.DictReader(fetch(name).splitlines(), delimiter="\t")


iso = {r["Id"]: r for r in read_tsv("iso.tab")}
macro_of = {r["I_Id"]: r["M_Id"] for r in read_tsv("macro.tab")}
glottocodes = {}
for r in csv.DictReader(fetch("glottolog.csv").splitlines()):
    if r["ISO639P3code"]:
        glottocodes.setdefault(r["ISO639P3code"], []).append(r["Glottocode"])


def split_config(config):
    parts = config.split("_")
    return parts[0], parts[1], "_".join(parts[2:])


def suffix_fields(suffix):
    if GLOTTOCODE.fullmatch(suffix):
        return suffix, ""
    return "", suffix


data = {}

data["FT"] = {r["subset_name"]: {"native": r["subset_name"]}
              for r in csv.DictReader(fetch("ft_subsets.csv").splitlines()) if r["subset_name"] != "all"}

flores_rows = []
for line in fetch("flores_readme.md").splitlines():
    m = re.match(r"\| `(\w+)` \| `(\w+)` \| `([^`]*)`(?: \(with `variant=(\w+)`\))? \| (.*?)\s*\|\s*(.*?)\s*\|?$", line)
    if m:
        flores_rows.append({"iso": m[1], "script": m[2], "glotto": m[3], "variant": m[4] or "",
                            "name": re.sub(r"^\[|\]\(.*?\)$", "", m[5]), "note": m[6]})

flores_configs = set()
for split in ("dev", "devtest"):
    for entry in json.loads(fetch(f"flores_{split}.json")):
        m = re.search(r"/(\w+)\.jsonl$", entry["path"])
        if m:
            flores_configs.add(m[1])


def flores_meta(config):
    i, s, suffix = split_config(config)
    glotto, variant = suffix_fields(suffix)
    match = [r for r in flores_rows if r["iso"] == i and r["script"] == s
             and ((glotto and r["glotto"] == glotto) or (variant and r["variant"] == variant)
                  or (not glotto and not variant and not r["variant"]))]
    row = match[0] if match else None
    return {"native": config, "name": row["name"] if row else "", "glotto": row["glotto"] if row else glotto,
            "variant": variant, "note": row["note"] if row else ""}


data["FL"] = {c: flores_meta(c) for c in flores_configs}

bouquet_text = fetch("bouquet_readme.md")
bouquet_rows = {}
for line in bouquet_text.splitlines():
    m = re.match(r"^([a-z]{3}_[A-Z][a-z]{3})\s+\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*)$", line)
    if m:
        bouquet_rows[m[1]] = {"name": m[4], "note": m[6].strip("| ")}

data["BQ"] = {}
for config in set(re.findall(r"config_name: (\w+_[A-Z][a-z]{3}\w*)", bouquet_text)):
    i, s, suffix = split_config(config)
    glotto, variant = suffix_fields(suffix)
    row = bouquet_rows.get(f"{i}_{s}", {})
    data["BQ"][config] = {"native": config, "name": row.get("name", ""), "note": row.get("note", ""),
                          "glotto": glotto, "variant": variant}

data["WMT"] = {}
for locale, (i, s, note) in WMT24PP.items():
    entry = data["WMT"].setdefault(f"{i}_{s}", {"native": [], "note": []})
    entry["native"].append(locale)
    if note:
        entry["note"].append(f"{locale}: {note}")
for entry in data["WMT"].values():
    entry["native"] = " | ".join(entry["native"])
    entry["note"] = " ; ".join(entry["note"])

all_keys = sorted(set().union(*[set(data[d]) for d in DATASETS]))


def relation(a, b):
    i1, s1, _ = split_config(a)
    i2, s2, _ = split_config(b)
    compatible = s1 == s2 or s2 in SCRIPT_ALIASES.get(s1, ())
    if i1 == i2 and s1 == s2:
        return "same language+script, different variant/dialect tag"
    if i1 == i2 and compatible:
        return f"same language, script label differs ({s1} vs {s2})"
    if i1 == i2:
        return f"same language, different script ({s1} vs {s2})"
    if compatible:
        if macro_of.get(i1) == i2 or macro_of.get(i2) == i1:
            return f"macrolanguage relation ({i1}/{i2})"
        if macro_of.get(i1) and macro_of.get(i1) == macro_of.get(i2):
            return f"sibling varieties of macrolanguage {macro_of[i1]} ({i1}/{i2})"
    return None


SCOPES = {"I": "individual", "M": "macrolanguage", "S": "special"}
rows = []
for key in all_keys:
    i, s, _ = split_config(key)
    present = {d: data[d].get(key) for d in DATASETS}
    glotto = next((present[d]["glotto"] for d in ("FL", "BQ") if present[d] and present[d].get("glotto")), "")
    if glotto:
        glotto_source = "dataset"
    elif len(glottocodes.get(i, [])) == 1:
        glotto, glotto_source = glottocodes[i][0], "Glottolog(by ISO)"
    else:
        glotto_source = "ambiguous" if glottocodes.get(i) else "none"
    variant = next((present[d]["variant"] for d in ("FL", "BQ") if present[d] and present[d].get("variant")), "")
    iso_name = iso[i]["Ref_Name"] if i in iso else ""
    dataset_name = next((present[d]["name"] for d in ("FL", "BQ") if present[d] and present[d].get("name")), "")
    full = f"{dataset_name} [ISO: {iso_name}]" if dataset_name and dataset_name.lower() != iso_name.lower() else iso_name
    if SCRIPT_NAMES.get(s):
        full += f" ({SCRIPT_NAMES[s]} script)"
    if variant:
        full += f" [variant: {variant}]"
    review = []
    for d in DATASETS:
        if present[d]:
            continue
        candidates = [f"{d}:{other} [{relation(key, other)}]" for other in all_keys
                      if other != key and data[d].get(other) and relation(key, other)]
        review += candidates[:4]
    notes = " | ".join(x for x in [present["FL"] and present["FL"].get("note"),
                                   present["BQ"] and present["BQ"].get("note"),
                                   present["WMT"] and present["WMT"].get("note")] if x)
    rows.append({
        "entity_id": key, "iso639_3": i, "iso639_scope": SCOPES.get(iso.get(i, {}).get("Scope", ""), "?"),
        "macrolanguage": macro_of.get(i, ""), "iso15924": s, "script_name": SCRIPT_NAMES.get(s, ""),
        "glottocode": glotto, "glottocode_source": glotto_source, "variant_tag": variant,
        "language_name_full": full, "iso_name": iso_name,
        "FineTranslations_code": present["FT"]["native"] if present["FT"] else "",
        "FLORES+_code": present["FL"]["native"] if present["FL"] else "",
        "BOUQuET_code": present["BQ"]["native"] if present["BQ"] else "",
        "WMT24pp_code": present["WMT"]["native"] if present["WMT"] else "",
        "in_FT": "Y" if present["FT"] else "", "in_FLORES+": "Y" if present["FL"] else "",
        "in_BOUQuET": "Y" if present["BQ"] else "", "in_WMT24pp": "Y" if present["WMT"] else "",
        "n_datasets": sum(1 for d in DATASETS if present[d]),
        "FLORES+_name": present["FL"] and present["FL"].get("name") or "",
        "BOUQuET_name": present["BQ"] and present["BQ"].get("name") or "",
        "dataset_notes": notes, "REVIEW_possible_matches_in_datasets_where_missing": " ; ".join(review),
    })

with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} rows -> {OUT}")
