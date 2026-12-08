# Apertus MT: language-code mapping across datasets


Apertus MT uses several datasets for training and evaluation. Each one names languages with
different codes (`srp_Cyrl`, `sr_RS`, `fas_Arab` vs `pes_Arab`, ...). This table puts them side
by side so a script can match the same language across datasets automatically.

**Final file:** `language_code_mapping_final.csv` (688 rows in 676 language groups). One row per
language + script (per variant where a dataset has one, per locale for the WMT24++ splits).

| Dataset | Role | Code style | Languages in table |
|---|---|---|---|
| FineTranslations (FT) | training | `iso639-3_Script` | 532 |
| FLORES+ | evaluation | `iso639-3_Script` (+ glottocode for variants) | 236 |
| BOUQuET | evaluation | `iso639-3_Script` | 278 |
| WMT24++ | evaluation | locale (`fr_CA`, `sr_RS`) | 55 locales |

## 2. How to read the table
- `entity_id`: the key (`iso_script`, plus a variant suffix such as `_nort3139`).
- `*_code` columns: the exact code each dataset uses (empty = language not in that dataset).
- `iso639_3`, `iso15924`, `glottocode`, `language_name_full`: standard identifiers and the full
  language name with the script spelled out.
- `n_datasets`: in how many datasets this row's own code appears (455 in one, 95 in two, 96 in three, 42 in all four).
- **`entity_group`: the matching key.** Rows with the same `entity_group` are the same language and should be
  matched. Use this column, not `entity_id`, to join datasets. `group_basis` says why (merged, own group, or
  language level only), `group_datasets` / `group_n_datasets` show which datasets the whole group covers
  (all four: 49 groups, three: 91, two: 94, one: 442).
- `REVIEW_possible_matches...`: codes that look related but were NOT matched automatically.
- **`status`**: `ok` (checked, nothing to do), `fix` (the table should be changed, see `decision`),
  `ask` (needs a human decision).
- **`decision`**: what was found, in one line. **`source`**: where the evidence comes from.

Counts: **671 ok, 17 ask** (20 of the 22 earlier `fix` rows were applied, their `decision` starts with `Applied:`; `kzj` and `tpw` were deliberately not merged, see their `decision`).

## 3. How it was built and checked
1. **Build.** `build_language_mapping.py` downloads each dataset's language list from Hugging Face,
   plus the ISO 639-3 tables and Glottolog, and joins them on `iso_script`.
2. **Code check (all 683 rows).** For each row: is the ISO code valid or retired? Does the
   glottocode exist and match? Are two rows really the same language (same glottocode, or macrolanguage
   vs individual language)?
3. **Text check (GlotLID).** GlotLID is a language-ID model. About 40 documents per language were
   sampled and labelled: FT (all 532), FLORES+ (all 236), BOUQuET (all 278), WMT24++ (all 55 locales).
   Question asked: does the text match the code?
4. **Direct comparisons.** WMT locale pairs compared sentence by sentence; script checks for
   Chinese (Simplified vs Traditional), Korean (Hanja), Arabic (Egyptian markers), Norwegian.
5. **Fill** `status` / `decision` / `source`. Raw results are in `evidence/` (JSON).

## 4. Results 
1. **The three evaluation sets share no English source sentences** (FLORES+ 2009, BOUQuET 1356,
   WMT24++ 990 sentences: 0 exact overlaps). So exact text matching works only *within* one dataset
   (FLORES+ `id`, BOUQuET `uniq_id`); across datasets the table matches at language level only.
2. **WMT24++ list is complete and exact:** 55 locales, identical to the dataset page.
3. **Serbian:** FLORES+, BOUQuET and WMT24++ `sr_RS` are all Cyrillic (`srp_Cyrl`). FLORES+ has no
   `srp_Latn`; it exists only in FT.
4. **Chinese in FT:** FT `cmn_Hani` is 98% Simplified -> maps to `cmn_Hans`; FT `yue_Hani` is 97%
   Traditional -> maps to `yue_Hant`.
5. **Korean:** BOUQuET `kor_Kore` has zero Hanja (1358 sentences) -> same as `kor_Hang`.
6. **WMT `ar_EG` is Egyptian Arabic, not Modern Standard Arabic** (44 Egyptian markers per 1000 words
   vs 2 in `ar_SA`). It belongs with `arz_Arab`, not `arb_Arab`.
7. **WMT locale pairs are different texts:** `fr_CA`/`fr_FR` (93% of segments differ),
   `pt_BR`/`pt_PT` (95%), `sw_KE`/`sw_TZ` (92%). Keep one row per locale.
8. **`no_NO` is Bokmal** (1058 Bokmal vs 0 Nynorsk markers).
9. **Same language, different code (merge):**
   - FT `fas_Arab` -> `pes_Arab`
   - FT `doi_Deva` -> `dgo_Deva`
   - FLORES+/BOUQuET Portuguese (`por_Latn` and `por_Latn_braz1246`, same glottocode)
   - FT `frp_Latn` and FLORES+ `frp_Latn_savo1253` (Savoyard is a dialect of Arpitan)
   - `fil_Latn` and `tgl_Latn` (all datasets' text reads as Tagalog)
10. **Retired ISO codes:** `kzj` -> `dtp` (2016), `tpw` -> `tpn` (2023).
11. **Do not merge:** `diq` and `kiu` (different Zaza varieties, different glottocodes).

## 5. Limits 
- **GlotLID is a consistency check, not ground truth.** It confuses close dialects (Arabic, Croatian/
  Bosnian/Serbian) and has no class for some languages (`pes`, `prs`, `dgo`, `xnr`).
- **Final number of unverified languages: 43 of 688 rows** (31 in the 144 evaluation-only languages, 12 with FT data).
  "Unverified" = the text could not be confirmed by GlotLID or by a second, GlotLID-independent check
  (script, copy of English/other language, character-profile nearest neighbour with a language-family test,
  FT URL domains). Two groups, two different reasons:
  - **31 BOUQuET-only languages**: GlotLID found under 30% of sentences matching the code (it names a
    neighbouring language instead, i.e. it has no class for the language), and the nearest language by
    character profile is not a relative, so the second check gave no evidence either way. With one dataset
    only, nothing else to compare against.
    List: `ane_Latn arh_Latn ayz_Latn azm_Latn bft_Arab bsh_Arab bsk_Arab cja_Arab cux_Latn
    daq_Deva djc_Latn dtm_Latn dua_Latn fvr_Latn gxx_Latn ijc_Latn jnj_Latn khw_Arab kls_Arab knw_Latn lir_Latn
    loa_Latn loh_Latn mzl_Latn pbs_Latn sba_Latn sif_Latn tda_Latn toc_Latn tpl_Latn xuu_Latn`.
  - **12 FT-only subsets**: each contains only 1-4 documents in total (so there is almost nothing to test and
    almost no training data): `bbk_Latn ess_Latn kdr_Latn ldn_Latn lud_Latn mwf_Latn nio_Cyrl nri_Latn rel_Latn
    tig_Ethi tpw_Latn yaz_Latn`.
  - Of the 43, `daq_Deva` (looks like Indo-Aryan `hne`, but `daq` is Dravidian) and `lud_Latn` (only 69% Latin
    letters) are flagged `ask`. The other 41 stay `ok` because nothing contradicts them, but they are NOT
    confirmed: a native speaker or the dataset provider should check them.
- **Weakly supported: 38 more rows** (3 supported, 35 plausible: right script, nothing copied, a related language
  is the nearest neighbour). This is evidence, not proof. The remaining 607 rows had GlotLID agreement of 30%
  or more (or a known GlotLID naming alias such as `fas`/`pes`). That is consistency, not proof.
- The NLLB language-ID model (lid218e) knew only 2 of the 81 languages, so it was not used.
- **Dari vs Iranian Persian** and **Dogri vs Kangri** inside the merged rows cannot be measured.
- FT labels come from FineWeb-2, which itself used GlotLID, so GlotLID agreement on FT rows is partly circular.
- Merges are applied through `entity_group`; the original dataset codes in the `*_code` columns are never changed.
- WMT locales were split into their own rows (`fra_Latn_fr_CA`, `fra_Latn_fr_FR`, `swh_Latn_sw_KE`, `swh_Latn_sw_TZ`,
  `por_Latn_pt_PT`) and `ar_EG` was moved to `arz_Arab`. For French and Swahili the FT/FL/BQ variety is not stated,
  so those WMT rows match at language level only (see `group_basis`).


## 7. Files
- `language_code_mapping_final.csv`: the deliverable.
- `build_language_mapping.py` + `downloads/`: the script and its cached inputs (re-run to regenerate the
  base columns; it does not add `status` / `decision` / `source`).
- `evidence/`: raw GlotLID results per dataset (JSON) behind the text checks.
