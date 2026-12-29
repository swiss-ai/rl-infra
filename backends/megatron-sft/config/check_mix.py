#!/usr/bin/env python3
"""Check an SFT/NTP mix folder as the Apertus SFT trainer will read it, before a run is submitted.

For every training prefix (the task's glob and depth) and every validation prefix (validation/): non-empty, positive
sequence lengths, one sequence per document, integer token dtype, float32/float64 weight dtype, .bin sizes and pointers
matching the index (both compact contiguous .bin files and Megatron-valid zero-copy subset .idx views), token ids
inside the vocabulary, weights (when stored) matching lengths/docs, finite, non-negative, and float32-representable;
sequences longer than --seq-len (the trainer keeps only their prefix). On a sample of sequences per prefix, the Apertus
2 framing: every sequence starts with <s>; a document message is exactly `<s> <|in|> document <|hdr|> payload <|/in|>`
with no control inside the payload and weight only on the payload; elsewhere (traces, SFT) weight sits only on output
frames and <|wait|> (exact boolean toggle matching apertus_sft_dataset._output_mask), and every sequence has shifted
supervision inside seq_len. Prints a table per part (mix.json of a parts mix) and exits 1 on any error.
Called by check.sh (a one-node job); interleaved NTP rounds, docs/interleaved-ntp.md.
  python3 check_mix.py <mix folder> [--glob '*__p[0-9][0-9]'] [--depth 1] [--seq-len 16384] [--sample 200]
"""
import argparse
import fnmatch
import glob
import json
import os
import struct
import sys

import numpy as np

HEADER = b"MMIDIDX\x00\x00"
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
DEFAULT_IDS = {"bos": 1, "in": 7, "in_end": 8, "hdr": 9, "out": 10, "out_end": 11, "wait": 12, "pad": 3}
CONTROL_TOKENS = {"bos": "<s>", "in": "<|in|>", "in_end": "<|/in|>", "hdr": "<|hdr|>",
                  "out": "<|out|>", "out_end": "<|/out|>", "wait": "<|wait|>", "pad": "<|pad|>"}
DEFAULT_VOCAB = 200064


def read_index(path):
    with open(path, "rb") as f:
        assert f.read(9) == HEADER, f"bad header: {path}"
        assert struct.unpack("<Q", f.read(8))[0] == 1, f"bad version: {path}"
        code = struct.unpack("<B", f.read(1))[0]
        n_seq = struct.unpack("<Q", f.read(8))[0]
        n_doc = struct.unpack("<Q", f.read(8))[0]
        offset = f.tell()
    if n_seq == 0:
        return (code, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64),
                np.zeros(n_doc, dtype=np.int64))
    lengths = np.memmap(path, dtype=np.int32, mode="r", offset=offset, shape=(n_seq,))
    pointers = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 4 * n_seq, shape=(n_seq,))
    docs = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 12 * n_seq, shape=(n_doc,))
    return code, np.asarray(lengths), np.asarray(pointers), np.asarray(docs)


def output_weights(t, out_id, out_end_id, wait_id):
    """Exact parity with apertus_sft_dataset.py._output_mask() for one sequence."""
    t = np.asarray(t)
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=bool)
    idx = np.arange(1, n + 1, dtype=np.int64)
    last_out = np.maximum.accumulate(np.where(t == out_id, idx, 0))
    close_before = np.zeros(n, dtype=np.int64)
    if n > 1:
        close_before[1:] = np.where(t[:-1] == out_end_id, idx[:-1], 0)
    last_end_before = np.maximum.accumulate(close_before)
    return (last_out > last_end_before) | (t == wait_id)


def validate_pointers(lengths, pointers, item, bin_size, name, label, errors):
    """Validate contiguous or zero-copy non-contiguous Megatron index pointers against .bin size."""
    expected_ptrs = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * item, out=expected_ptrs[1:])
    expected_bytes = int(lengths.astype(np.int64).sum()) * item
    if np.array_equal(pointers, expected_ptrs) and bin_size == expected_bytes:
        return True, "contiguous"
    if (pointers < 0).any():
        errors.append(f"{name}: {label}has negative pointer(s)")
        return False, None
    if (pointers % item != 0).any():
        errors.append(f"{name}: {label}has unaligned pointer(s)")
        return False, None
    if len(lengths) > 1 and (pointers[1:] < pointers[:-1] + lengths[:-1].astype(np.int64) * item).any():
        errors.append(f"{name}: {label}has overlapping or unsorted pointers")
        return False, None
    end = int(pointers[-1]) + int(lengths[-1]) * item
    if end > bin_size:
        errors.append(f"{name}: {label}.bin has {bin_size} bytes, index reaches {end}")
        return False, None
    return True, "zero-copy"


def discover_prefixes(root, pattern, depth):
    """Match train.sbatch's `find -L <root> -maxdepth <depth> -type f -name <pattern>.bin`."""
    assert depth >= 1, f"depth must be >= 1, got {depth}"
    if depth == 1:
        return sorted(
            p[:-4] for p in glob.glob(os.path.join(root, pattern + ".bin"))
            if os.path.isfile(p) and not p.endswith(".loss_weights.bin")
        )
    found = set()
    root_norm = os.path.normpath(root)
    for dirpath, dirnames, filenames in os.walk(root_norm, followlinks=True):
        rel = os.path.relpath(dirpath, root_norm)
        cur_depth = 0 if rel == "." else rel.count(os.sep) + 1
        if cur_depth >= depth - 1:
            dirnames[:] = []
        for fname in filenames:
            if fname.endswith(".loss_weights.bin"):
                continue
            if fnmatch.fnmatch(fname, pattern + ".bin"):
                full = os.path.join(dirpath, fname)
                if os.path.isfile(full):
                    found.add(full[:-4])
    return sorted(found)


def check_prefix(prefix, seq_len, sample, rng, errors, header_ids, ids, vocab, is_valid=False, display_name=None):
    name = display_name or os.path.basename(prefix)
    code, lengths, pointers, docs = read_index(prefix + ".idx")
    tok_dtype = DTYPES[code]
    item = np.dtype(tok_dtype).itemsize
    info = {"sequences": len(lengths), "tokens": int(lengths.astype(np.int64).sum()), "kind": "?"}
    if not np.issubdtype(tok_dtype, np.integer):
        errors.append(f"{name}: non-integer token dtype {tok_dtype}")
        return info
    if len(lengths) == 0:
        errors.append(f"{name}: empty index (0 sequences)")
        return info
    if (lengths <= 0).any():
        errors.append(f"{name}: {int((lengths <= 0).sum())} sequence(s) with length <= 0")
        return info
    if not np.array_equal(docs, np.arange(len(lengths) + 1)):
        errors.append(f"{name}: not one sequence per document")
    bin_size = os.path.getsize(os.path.realpath(prefix + ".bin"))
    ok_ptrs, layout = validate_pointers(lengths, pointers, item, bin_size, name, "", errors)
    if not ok_ptrs:
        return info
    info["layout"] = layout
    long = int((lengths > seq_len).sum()) if seq_len else 0
    if long:
        info["longer_than_seq_len"] = long
    data = np.memmap(os.path.realpath(prefix + ".bin"), dtype=tok_dtype, mode="r")
    has_widx = os.path.exists(prefix + ".loss_weights.idx")
    has_wbin = os.path.exists(prefix + ".loss_weights.bin")
    if has_widx != has_wbin:
        errors.append(f"{name}: orphan loss_weights file (idx={has_widx}, bin={has_wbin})")
        return info
    stored = has_widx
    weights, wpointers, wi, wdtype = None, None, 0, None
    if stored:
        wcode, wlengths, wpointers, wdocs = read_index(prefix + ".loss_weights.idx")
        wdtype = DTYPES[wcode]
        if wdtype not in (np.float32, np.float64):
            errors.append(f"{name}: weight dtype must be float32 or float64, got {wdtype}")
            return info
        if not np.array_equal(lengths, wlengths):
            errors.append(f"{name}: weight lengths differ from token lengths")
            return info
        if not np.array_equal(docs, wdocs):
            errors.append(f"{name}: weight document indices differ from token document indices")
            return info
        wi = np.dtype(wdtype).itemsize
        wbin_size = os.path.getsize(os.path.realpath(prefix + ".loss_weights.bin"))
        ok_wptrs, _ = validate_pointers(wlengths, wpointers, wi, wbin_size, name, "weight ", errors)
        if not ok_wptrs:
            return info
        weights = np.memmap(os.path.realpath(prefix + ".loss_weights.bin"), dtype=wdtype, mode="r")
    info["weights"] = "stored" if stored else "derived"
    picks = rng.choice(len(lengths), size=min(sample, len(lengths)), replace=False)
    bos, in_id, in_end, hdr = ids["bos"], ids["in"], ids["in_end"], ids["hdr"]
    out_id, out_end, wait_id = ids["out"], ids["out_end"], ids["wait"]
    controls = {ids[k] for k in ("in", "in_end", "hdr", "out", "out_end", "wait", "pad")}
    kinds, wsum, wpos, trunc_zero = set(), 0.0, 0, 0
    for i in picks:
        a = int(pointers[i]) // item
        t = np.asarray(data[a:a + int(lengths[i])]).astype(np.int64)
        if t.min() < 0 or t.max() >= vocab:
            errors.append(f"{name}[{i}]: token id outside [0, {vocab})")
            continue
        if t[0] != bos:
            errors.append(f"{name}[{i}]: does not start with <s>")
        if stored:
            wa = int(wpointers[i]) // wi
            raw = np.asarray(weights[wa:wa + len(t)])
            if wdtype == np.float64 and ((raw > 0) & (raw.astype(np.float32) == 0)).any():
                errors.append(f"{name}[{i}]: positive float64 weight underflows to 0 in float32")
            w = raw.astype(np.float64)
        else:
            w = output_weights(t, out_id, out_end, wait_id).astype(np.float64)
        if not np.all(np.isfinite(w)) or (w < 0).any():
            errors.append(f"{name}[{i}]: weights not finite or negative")
        if not (w > 0).any() or not (w[1:] > 0).any():
            errors.append(f"{name}[{i}]: no supervised token in shifted labels w[1:]")
        elif seq_len and len(w) > seq_len and not (w[1:seq_len] > 0).any():
            if is_valid:
                errors.append(f"{name}[{i}]: no supervised token within seq_len={seq_len}")
            else:
                trunc_zero += 1
        wsum += float(w.sum())
        wpos += int((w > 0).sum())
        head = [bos, in_id, *header_ids, hdr]
        if (len(t) > len(head) + 1 and t[:len(head)].tolist() == head and t[-1] == in_end
                and not (set(t[len(head):-1].tolist()) & controls)):
            kinds.add("document")
            if (w[:len(head)] != 0).any() or w[-1] != 0 or (w[len(head):-1] <= 0).any():
                errors.append(f"{name}[{i}]: document weights not on the payload only")
        else:
            kinds.add("conversation")
            outside = (w > 0) & ~output_weights(t, out_id, out_end, wait_id)
            if outside.any():
                errors.append(f"{name}[{i}]: {int(outside.sum())} weighted tokens outside output frames and <|wait|>")
    info["kind"] = "+".join(sorted(kinds)) or "?"
    info["sample_mean_weight"] = round(wsum / max(1, wpos), 4)
    if trunc_zero:
        info["zero_weight_in_seq_len"] = trunc_zero
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mix")
    ap.add_argument("--glob", default=None, help="training prefixes (default: mix.json's, else *__p[0-9])")
    ap.add_argument("--depth", type=int, default=1, help="directory depth for training prefixes (default: 1)")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--header-ids", default=None, help="token ids of the word `document` (default: from the documents' "
                                                       "report.json, else encoded with --tokenizer)")
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER_MODEL", ""), help="Apertus_2_instruct directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.depth >= 1, f"--depth must be >= 1, got {args.depth}"
    report = {}
    if os.path.exists(os.path.join(args.mix, "mix.json")):
        with open(os.path.join(args.mix, "mix.json")) as f:
            report = json.load(f)
    pattern = args.glob or report.get("glob", "*__p[0-9]")

    ids = dict(DEFAULT_IDS)
    vocab = DEFAULT_VOCAB
    tok = None
    if args.tokenizer and os.path.exists(os.path.join(args.tokenizer, "tokenizer.json")):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
        vocab = tok.get_vocab_size()
        for k, sym in CONTROL_TOKENS.items():
            tid = tok.token_to_id(sym)
            assert isinstance(tid, int), f"tokenizer lacks control {sym}"
            ids[k] = tid

    header_ids = [int(x) for x in args.header_ids.split(",")] if args.header_ids else None
    if header_ids is None:
        for part in report.get("parts", {}).values():
            for ds in part.get("datasets", {}).values():
                r = os.path.join(ds.get("folder", ""), "report.json")
                if os.path.exists(r):
                    with open(r) as f:
                        rdata = json.load(f)
                    if "header_ids" in rdata:
                        header_ids = rdata["header_ids"]
    if header_ids is None:
        assert tok is not None, "pass --tokenizer or --header-ids when no documents report.json is present"
        tok.encode_special_tokens = True
        header_ids = tok.encode("document", add_special_tokens=False).ids

    rng = np.random.default_rng(args.seed)
    errors = []
    rows = []
    train = discover_prefixes(args.mix, pattern, args.depth)
    valid = sorted(p[:-4] for p in glob.glob(os.path.join(args.mix, "validation", "*.bin"))
                   if os.path.isfile(p) and not p.endswith(".loss_weights.bin"))
    if not train:
        errors.append(f"no training prefix {pattern}.bin under {args.mix} (depth {args.depth})")
    for split, prefixes in (("train", train), ("validation", valid)):
        for p in prefixes:
            dname = os.path.relpath(p, args.mix) if (split == "train" and args.depth > 1) else os.path.basename(p)
            info = check_prefix(p, args.seq_len, args.sample, rng, errors, header_ids, ids, vocab,
                                is_valid=(split == "validation"), display_name=dname)
            rows.append((split, dname, info))
    width = max([len(r[1]) for r in rows] + [10])
    print(f"{'split':<10} {'prefix':<{width}} {'sequences':>11} {'tokens':>15} {'weights':>8} {'kind':<22} mean w")
    for split, name, info in rows:
        notes = []
        if info.get("layout") == "zero-copy":
            notes.append("zero-copy")
        if info.get("longer_than_seq_len"):
            notes.append(f"{info['longer_than_seq_len']} longer than {args.seq_len}")
        if info.get("zero_weight_in_seq_len"):
            notes.append(f"{info['zero_weight_in_seq_len']} sampled with 0 weight in seq_len")
        extra = f"  ({'; '.join(notes)})" if notes else ""
        print(f"{split:<10} {name:<{width}} {info['sequences']:>11,} {info['tokens']:>15,} {info.get('weights', '?'):>8} "
              f"{info['kind']:<22} {info.get('sample_mean_weight', '')}{extra}")
    for pname, part in report.get("parts", {}).items():
        if "tokens" in part:
            print(f"part {pname}: {part['tokens']:,} tokens ({100 * part['share_tokens']:.1f} %), "
                  f"{part['supervised_tokens']:,} supervised ({100 * part['share_supervised']:.1f} %), "
                  f"loss weight share {100 * part['share_loss_weight']:.1f} %")
    if errors:
        print(f"\n{len(errors)} error(s):")
        for e in errors[:50]:
            print("  " + e)
        return 1
    print("\nmix OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
