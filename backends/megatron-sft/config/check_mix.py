#!/usr/bin/env python3
"""Check an SFT/NTP mix folder as the Apertus SFT trainer will read it, before a run is submitted.

For every training prefix (the task's glob) and every validation prefix (validation/): one sequence per document, .bin
sizes matching the index, token ids inside the vocabulary, weights (when stored) of the same lengths, finite and
non-negative; sequences longer than --seq-len (the trainer keeps only their prefix). On a sample of sequences per
prefix, the Apertus 2 framing: every sequence starts with <s>; a document message is exactly
`<s> <|in|> document <|hdr|> payload <|/in|>` with no control inside the payload and weight only on the payload;
elsewhere (traces, SFT) weight sits only on output frames and <|wait|> (what the trainer's own masking would train),
and every sequence has some. Prints a table per part (mix.json of a parts mix) and exits 1 on any error.
Called by check.sh (a one-node job); interleaved NTP rounds, docs/interleaved-ntp.md.
  python3 check_mix.py <mix folder> [--glob '*__p[0-9][0-9]'] [--seq-len 16384] [--sample 200]
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

HEADER = b"MMIDIDX\x00\x00"
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
BOS, IN, IN_END, HDR, OUT, OUT_END, WAIT, PAD = 1, 7, 8, 9, 10, 11, 12, 3
CONTROLS = {IN, IN_END, HDR, OUT, OUT_END, WAIT, PAD}
VOCAB = 200064


def read_index(path):
    with open(path, "rb") as f:
        assert f.read(9) == HEADER, f"bad header: {path}"
        f.read(8)
        code = struct.unpack("<B", f.read(1))[0]
        n_seq = struct.unpack("<Q", f.read(8))[0]
        n_doc = struct.unpack("<Q", f.read(8))[0]
        offset = f.tell()
    lengths = np.memmap(path, dtype=np.int32, mode="r", offset=offset, shape=(n_seq,))
    pointers = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 4 * n_seq, shape=(n_seq,))
    docs = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 12 * n_seq, shape=(n_doc,))
    return code, np.asarray(lengths), np.asarray(pointers), np.asarray(docs)


def output_weights(t):
    opened = np.cumsum(t == OUT, dtype=np.int64)
    closed = np.cumsum(t == OUT_END, dtype=np.int64)
    return ((opened - closed) > 0) | (t == OUT_END) | (t == WAIT)


def check_prefix(prefix, seq_len, sample, rng, errors, header_ids):
    name = os.path.basename(prefix)
    code, lengths, pointers, docs = read_index(prefix + ".idx")
    item = np.dtype(DTYPES[code]).itemsize
    info = {"sequences": len(lengths), "tokens": int(lengths.astype(np.int64).sum()), "kind": "?"}
    if not np.array_equal(docs, np.arange(len(lengths) + 1)):
        errors.append(f"{name}: not one sequence per document")
    if os.path.getsize(os.path.realpath(prefix + ".bin")) != info["tokens"] * item:
        errors.append(f"{name}: .bin size does not match the index")
        return info
    long = int((lengths > seq_len).sum()) if seq_len else 0
    if long:
        info["longer_than_seq_len"] = long
    data = np.memmap(os.path.realpath(prefix + ".bin"), dtype=DTYPES[code], mode="r")
    stored = os.path.exists(prefix + ".loss_weights.idx")
    weights = None
    if stored:
        wcode, wlengths, wpointers, _ = read_index(prefix + ".loss_weights.idx")
        if not np.array_equal(lengths, wlengths):
            errors.append(f"{name}: weight lengths differ from token lengths")
            return info
        weights = np.memmap(os.path.realpath(prefix + ".loss_weights.bin"), dtype=DTYPES[wcode], mode="r")
        if weights.shape[0] != info["tokens"]:
            errors.append(f"{name}: weight file size does not match")
            return info
        wi = np.dtype(DTYPES[wcode]).itemsize
    info["weights"] = "stored" if stored else "derived"
    picks = rng.choice(len(lengths), size=min(sample, len(lengths)), replace=False) if len(lengths) else []
    kinds, wsum, wpos = set(), 0.0, 0
    for i in picks:
        a = int(pointers[i]) // item
        t = np.asarray(data[a:a + int(lengths[i])]).astype(np.int64)
        if t.min() < 0 or t.max() >= VOCAB:
            errors.append(f"{name}[{i}]: token id outside the vocabulary")
            continue
        if t[0] != BOS:
            errors.append(f"{name}[{i}]: does not start with <s>")
        w = np.asarray(weights[int(wpointers[i]) // wi:int(wpointers[i]) // wi + len(t)]).astype(np.float64) \
            if stored else output_weights(t).astype(np.float64)
        if not np.all(np.isfinite(w)) or (w < 0).any():
            errors.append(f"{name}[{i}]: weights not finite or negative")
        if not (w > 0).any():
            errors.append(f"{name}[{i}]: no token has weight")
        wsum += float(w.sum())
        wpos += int((w > 0).sum())
        head = [BOS, IN, *header_ids, HDR]
        if t[:len(head)].tolist() == head and t[-1] == IN_END and not (set(t[len(head):-1].tolist()) & CONTROLS):
            kinds.add("document")
            if (w[:len(head)] != 0).any() or w[-1] != 0 or (w[len(head):-1] <= 0).any():
                errors.append(f"{name}[{i}]: document weights not on the payload only")
        else:
            kinds.add("conversation")
            outside = (w > 0) & ~output_weights(t)
            if outside.any():
                errors.append(f"{name}[{i}]: {int(outside.sum())} weighted tokens outside output frames and <|wait|>")
    info["kind"] = "+".join(sorted(kinds)) or "?"
    info["sample_mean_weight"] = round(wsum / max(1, wpos), 4)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mix")
    ap.add_argument("--glob", default=None, help="training prefixes (default: mix.json's, else *__p[0-9])")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--header-ids", default=None, help="token ids of the word `document` (default: from the documents' "
                                                       "report.json, else encoded with --tokenizer)")
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER_MODEL", ""), help="Apertus_2_instruct directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    report = {}
    if os.path.exists(os.path.join(args.mix, "mix.json")):
        report = json.load(open(os.path.join(args.mix, "mix.json")))
    pattern = args.glob or report.get("glob", "*__p[0-9]")
    header_ids = [int(x) for x in args.header_ids.split(",")] if args.header_ids else None
    if header_ids is None:
        for part in report.get("parts", {}).values():
            for ds in part.get("datasets", {}).values():
                r = os.path.join(ds.get("folder", ""), "report.json")
                if os.path.exists(r) and "header_ids" in json.load(open(r)):
                    header_ids = json.load(open(r))["header_ids"]
    if header_ids is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
        tok.encode_special_tokens = True
        header_ids = tok.encode("document", add_special_tokens=False).ids
    rng = np.random.default_rng(args.seed)
    errors = []
    rows = []
    train = sorted(p[:-4] for p in glob.glob(os.path.join(args.mix, pattern + ".bin")))
    valid = sorted(p[:-4] for p in glob.glob(os.path.join(args.mix, "validation", "*.bin"))
                   if not p.endswith(".loss_weights.bin"))
    if not train:
        errors.append(f"no training prefix {pattern}.bin under {args.mix}")
    for split, prefixes in (("train", train), ("validation", valid)):
        for p in prefixes:
            info = check_prefix(p, args.seq_len, args.sample, rng, errors, header_ids)
            rows.append((split, os.path.basename(p), info))
    width = max([len(r[1]) for r in rows] + [10])
    print(f"{'split':<10} {'prefix':<{width}} {'sequences':>11} {'tokens':>15} {'weights':>8} {'kind':<22} mean w")
    for split, name, info in rows:
        extra = f"  ({info['longer_than_seq_len']} longer than {args.seq_len})" if info.get("longer_than_seq_len") else ""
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
