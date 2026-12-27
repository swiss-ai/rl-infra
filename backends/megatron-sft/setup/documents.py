#!/usr/bin/env python3
"""Build the document part of an NTP mix: pretraining documents as Apertus 2 `document` messages with loss weights.

Reads Megatron indexed pretraining shards (base tokenizer, every document `<s> ... </s>`), draws documents at random
from all of them for a token budget, and writes one training sequence per document message:

    <s> <|in|> document <|hdr|> TEXT <|/in|>        weights 0 0 0.. 0 w..w 0

as the Apertus SFT trainer reads it (`tokens.{bin,idx}` and `tokens.loss_weights.{bin,idx}`, float32 weights of the
same lengths). This is the pretraining convention of the Apertus 2 profile: the payload is the language-modelling
target, the envelope gets no loss, a document longer than the sequence is split into complete document messages
without continuation markers. The base and instruct tokenizers share every ordinary token (ids >= 124), so the base
tokens are the payload's instruct tokens; special ids inside documents are handled as follows: PII placeholders
24/25/26 (base) become 4/5/6 (instruct), and a document with any other id below 124 (e.g. base 10/11, which are
`<|out|>`/`<|/out|>` in the instruct tokenizer) is dropped. With --drop-pii, documents with a PII placeholder are
dropped as well (no remap).

Output: <out>/<name>/train/tokens* and <out>/<name>/validation/tokens* (a disjoint held-out sample), report.json.
Called by documents.sbatch (one CPU node); interleaved NTP rounds, docs/interleaved-ntp.md.
  python3 documents.py --source <dir of shard-*.idx> --out <root> --name <name> --tokens 1e9 --valid-tokens 4e6 \
      --seq-len 16384 --tokenizer <Apertus_2_instruct dir> [--loss-weight 1.0] [--seed 42] [--workers 64]
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import struct
import sys
import time

import numpy as np

HEADER = b"MMIDIDX\x00\x00"
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
CODES = {np.dtype(v).name: k for k, v in DTYPES.items()}
BASE_BOS, BASE_EOS = 1, 2
PII_REMAP = {24: 4, 25: 5, 26: 6}
SPECIAL_LIMIT = 124            # ids below this are special in both tokenizers
CONTROLS = {"bos": "<s>", "in": "<|in|>", "in_end": "<|/in|>", "hdr": "<|hdr|>", "out": "<|out|>",
            "out_end": "<|/out|>", "wait": "<|wait|>", "pad": "<|pad|>"}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_index(path):
    with open(path, "rb") as f:
        assert f.read(9) == HEADER, f"bad header: {path}"
        assert struct.unpack("<Q", f.read(8))[0] == 1, f"bad version: {path}"
        code = struct.unpack("<B", f.read(1))[0]
        n_seq = struct.unpack("<Q", f.read(8))[0]
        n_doc = struct.unpack("<Q", f.read(8))[0]
        offset = f.tell()
    if n_seq == 0:
        return code, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64), n_doc
    lengths = np.memmap(path, dtype=np.int32, mode="r", offset=offset, shape=(n_seq,))
    pointers = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 4 * n_seq, shape=(n_seq,))
    return code, lengths, pointers, n_doc


def write_index(path, dtype, lengths):
    """One sequence per document, as the Apertus SFT loader expects."""
    lengths = np.asarray(lengths, dtype=np.int32)
    itemsize = np.dtype(dtype).itemsize
    pointers = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * itemsize, out=pointers[1:])
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", CODES[np.dtype(dtype).name]))
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.tobytes(order="C"))
        f.write(pointers.tobytes(order="C"))
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes(order="C"))
    os.replace(tmp, path)


def control_ids(tokenizer_dir):
    """Control ids and the header tokens of `document` from the instruct tokenizer (text encoded without specials)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    ids = {k: tok.token_to_id(v) for k, v in CONTROLS.items()}
    assert all(isinstance(v, int) for v in ids.values()), f"tokenizer lacks a control: {ids}"
    assert ids["bos"] == BASE_BOS, f"BOS is {ids['bos']}, the base data uses {BASE_BOS}"
    tok.encode_special_tokens = True
    header = tok.encode("document", add_special_tokens=False).ids
    assert header and min(header) >= SPECIAL_LIMIT, f"bad header encoding {header}"
    for pii, new in PII_REMAP.items():
        assert tok.id_to_token(new).endswith("-pii>"), f"instruct id {new} is {tok.id_to_token(new)}, not a PII token"
    return ids, header


_JOB = {}


def _process_shard(task):
    """Read the drawn documents of one shard and frame them; returns arrays for train and validation and counts."""
    shard_index, prefix, n_train, n_valid = task
    j = _JOB
    code, lengths, pointers, _ = read_index(prefix + ".idx")
    counts = {"documents": 0, "dropped_special": 0, "dropped_empty": 0, "dropped_pii": 0, "pii_documents": 0,
              "split_documents": 0, "messages": 0, "payload_tokens": 0}
    if len(lengths) == 0 or (n_train + n_valid) == 0:
        return shard_index, {"train": (None, 0, 0), "validation": (None, 0, 0)}, counts
    dtype = np.dtype(DTYPES[code])
    data = np.memmap(prefix + ".bin", dtype=dtype, mode="r")
    rng = np.random.default_rng([j["seed"], shard_index])
    pick = rng.choice(len(lengths), size=min(len(lengths), n_train + n_valid), replace=False)
    split = np.zeros(len(pick), dtype=bool)
    split[:n_valid] = True                               # the first n_valid draws are held out
    order = np.argsort(pick)                              # read in file order
    head = np.array([j["ids"]["bos"], j["ids"]["in"], *j["header"], j["ids"]["hdr"]], dtype=np.int32)
    tail = np.array([j["ids"]["in_end"]], dtype=np.int32)
    max_payload = j["seq_len"] - len(head) - len(tail)
    out = {False: ([], [], []), True: ([], [], [])}       # tokens, weights, lengths per split
    for k in order:
        i = int(pick[k])
        start = int(pointers[i]) // dtype.itemsize
        doc = np.asarray(data[start:start + int(lengths[i])]).astype(np.int32)
        if len(doc) and doc[0] == BASE_BOS:
            doc = doc[1:]
        if len(doc) and doc[-1] == BASE_EOS:
            doc = doc[:-1]
        if len(doc) < j["min_tokens"]:
            counts["dropped_empty"] += 1
            continue
        special = doc < SPECIAL_LIMIT
        if special.any():
            values = set(np.unique(doc[special]).tolist())
            if not values <= set(PII_REMAP):
                counts["dropped_special"] += 1
                continue
            if j["drop_pii"]:
                counts["dropped_pii"] += 1
                continue
            for old, new in PII_REMAP.items():
                doc[doc == old] = new
            counts["pii_documents"] += 1
        counts["documents"] += 1
        parts = int(np.ceil(len(doc) / max_payload))
        if parts > 1:
            counts["split_documents"] += 1
        size = int(np.ceil(len(doc) / parts))
        tokens, weights, lens = out[bool(split[k])]
        for p in range(parts):
            chunk = doc[p * size:(p + 1) * size]
            seq = np.concatenate([head, chunk, tail])
            w = np.zeros(len(seq), dtype=np.float32)
            w[len(head):len(head) + len(chunk)] = j["loss_weight"]
            tokens.append(seq)
            weights.append(w)
            lens.append(len(seq))
            counts["messages"] += 1
            counts["payload_tokens"] += len(chunk)
    result = {}
    for is_valid, (tokens, weights, lens) in out.items():
        name = "validation" if is_valid else "train"
        part = os.path.join(j["tmp"], f"{name}-{shard_index:05d}")
        if lens:
            np.concatenate(tokens).tofile(part + ".tokens")
            np.concatenate(weights).tofile(part + ".weights")
            np.asarray(lens, dtype=np.int32).tofile(part + ".lengths")
        result[name] = (part if lens else None, len(lens), int(np.sum(lens)) if lens else 0)
    return shard_index, result, counts


def concatenate(parts, prefix):
    """Join the per-shard parts in shard order into tokens.{bin,idx} and tokens.loss_weights.{bin,idx}."""
    lengths = [np.fromfile(p + ".lengths", dtype=np.int32) for p in parts]
    lengths = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int32)
    for suffix, out, dtype in ((".tokens", prefix + ".bin", np.int32), (".weights", prefix + ".loss_weights.bin",
                                                                       np.float32)):
        with open(out + ".part", "wb") as f:
            for p in parts:
                with open(p + suffix, "rb") as g:
                    while True:
                        block = g.read(1 << 26)
                        if not block:
                            break
                        f.write(block)
        os.replace(out + ".part", out)
    write_index(prefix + ".idx", np.int32, lengths)
    write_index(prefix + ".loss_weights.idx", np.float32, lengths)
    return lengths


def check(prefix, ids, header, seq_len, loss_weight, sample=2000, seed=0):
    """The written files as the trainer reads them, and the envelope of a sample of messages."""
    code, lengths, pointers, n_doc = read_index(prefix + ".idx")
    wcode, wlengths, wpointers, _ = read_index(prefix + ".loss_weights.idx")
    assert DTYPES[code] == np.int32 and DTYPES[wcode] == np.float32, "dtypes"
    assert np.array_equal(lengths, wlengths), "token and weight lengths differ"
    assert n_doc == len(lengths) + 1, "not one sequence per document"
    assert os.path.getsize(prefix + ".bin") == int(lengths.astype(np.int64).sum()) * 4, "token .bin size"
    assert os.path.getsize(prefix + ".loss_weights.bin") == int(lengths.astype(np.int64).sum()) * 4, "weight size"
    assert int(lengths.max()) <= seq_len, f"a message is longer than {seq_len}"
    tokens = np.memmap(prefix + ".bin", dtype=np.int32, mode="r")
    weights = np.memmap(prefix + ".loss_weights.bin", dtype=np.float32, mode="r")
    head = [ids["bos"], ids["in"], *header, ids["hdr"]]
    controls = {ids[k] for k in ("in", "in_end", "hdr", "out", "out_end", "wait", "pad")}
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(lengths), size=min(sample, len(lengths)), replace=False):
        a = int(pointers[i]) // 4
        t = np.asarray(tokens[a:a + int(lengths[i])])
        w = np.asarray(weights[a:a + int(lengths[i])])
        assert t[:len(head)].tolist() == head and t[-1] == ids["in_end"], f"envelope of message {i}"
        payload = t[len(head):-1]
        assert not (set(payload.tolist()) & controls), f"control id inside the payload of message {i}"
        assert np.all(w[:len(head)] == 0) and w[-1] == 0 and np.all(w[len(head):-1] == loss_weight), f"weights {i}"
    return int(lengths.astype(np.int64).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder of Megatron shards (<prefix>.bin/.idx), e.g. a tranche")
    ap.add_argument("--out", required=True, help="root of document datasets; writes <out>/<name>/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokens", type=float, required=True, help="training tokens to draw (documents, before framing)")
    ap.add_argument("--valid-tokens", type=float, default=4e6, help="held-out tokens (0: none)")
    ap.add_argument("--seq-len", type=int, default=16384, help="longest message; longer documents are split")
    ap.add_argument("--tokenizer", required=True, help="Apertus_2_instruct tokenizer directory")
    ap.add_argument("--loss-weight", type=float, default=1.0, help="weight of every payload token")
    ap.add_argument("--min-tokens", type=int, default=16, help="drop shorter documents")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--drop-pii", action="store_true", help="drop documents with a PII placeholder instead of remapping")
    ap.add_argument("--draw-margin", type=float, default=None,
                    help="overdraw multiplier to compensate for dropped documents (default: 1.15 with --drop-pii, else 1.02)")
    args = ap.parse_args()
    assert args.loss_weight > 0, "a payload weight of 0 would train nothing"
    assert args.tokens >= 0 and args.valid_tokens >= 0, "token targets must be non-negative"
    want = args.tokens + args.valid_tokens
    assert want > 0, "requested tokens + valid_tokens must be > 0"

    ids, header = control_ids(args.tokenizer)
    shards = sorted(p[:-4] for p in glob.glob(os.path.join(args.source, "*.idx")))
    assert shards, f"no .idx under {args.source}"
    docs = np.zeros(len(shards), dtype=np.int64)
    toks = np.zeros(len(shards), dtype=np.int64)
    for s, prefix in enumerate(shards):
        code, lengths, _, _ = read_index(prefix + ".idx")
        assert DTYPES[code] in (np.int32, np.uint32, np.int64), f"{prefix}: token dtype {DTYPES[code]}"
        docs[s], toks[s] = len(lengths), int(np.asarray(lengths, dtype=np.int64).sum())
    total = int(toks.sum())
    log(f"{len(shards)} shards, {int(docs.sum()):,} documents, {total / 1e9:.1f}B tokens under {args.source}")
    # Draw the same share of documents from every shard: the sample keeps the mixture's composition.
    frac = want / total
    assert frac < 0.5, f"asking for {want:.3g} of {total:.3g} tokens"
    margin = float(args.draw_margin) if args.draw_margin is not None else (1.15 if args.drop_pii else 1.02)
    assert margin >= 1.0, f"draw-margin must be >= 1.0, got {margin}"
    n_draw = np.minimum(docs, np.ceil(docs * frac * margin).astype(np.int64))
    # Cumulative rounding avoids per-shard floor dropping validation to 0 when expected docs/shard < 1.
    expected_valid = n_draw * (args.valid_tokens / want)
    n_valid = np.minimum(n_draw, np.diff(np.round(np.cumsum(expected_valid)).astype(np.int64), prepend=0))
    n_train = n_draw - n_valid

    out = os.path.join(args.out, args.name)
    tmp = os.path.join(out, "parts")
    for d in (tmp, os.path.join(out, "train"), os.path.join(out, "validation")):
        os.makedirs(d, exist_ok=True)
    _JOB.update(seed=args.seed, ids=ids, header=header, seq_len=args.seq_len, loss_weight=float(args.loss_weight),
                min_tokens=args.min_tokens, tmp=tmp, drop_pii=bool(args.drop_pii))
    tasks = [(s, shards[s], int(n_train[s]), int(n_valid[s])) for s in range(len(shards))]
    results, counts = {}, {}
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for n, (s, result, c) in enumerate(pool.imap_unordered(_process_shard, tasks), 1):
            results[s] = result
            for key, value in c.items():
                counts[key] = counts.get(key, 0) + value
            if n % max(1, len(tasks) // 20) == 0:
                log(f"  {n}/{len(tasks)} shards, {counts['messages']:,} messages, {time.time() - t0:.0f} s")
    report = {"source": args.source, "shards": len(shards), "source_tokens": total, "seed": args.seed,
              "seq_len": args.seq_len, "loss_weight": args.loss_weight, "header_ids": header,
              "drop_pii": bool(args.drop_pii),
              "requested_tokens": args.tokens, "requested_valid_tokens": args.valid_tokens, "counts": counts}
    for split in ("train", "validation"):
        parts = [results[s][split][0] for s in sorted(results) if results[s][split][0]]
        prefix = os.path.join(out, split, "tokens")
        if not parts:
            for ext in (".bin", ".idx", ".loss_weights.bin", ".loss_weights.idx"):
                if os.path.exists(prefix + ext):
                    os.remove(prefix + ext)
            continue
        lengths = concatenate(parts, prefix)
        written = check(prefix, ids, header, args.seq_len, float(args.loss_weight))
        report[split] = {"messages": int(len(lengths)), "tokens": written,
                         "supervised_tokens": int(written - len(lengths) * (len(header) + 4))}
        log(f"{split}: {len(lengths):,} messages, {written:,} tokens -> {prefix}")
    for f in glob.glob(os.path.join(tmp, "*")):
        os.remove(f)
    os.rmdir(tmp)
    report["seconds"] = round(time.time() - t0)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"report {out}/report.json: {json.dumps(counts)}")


if __name__ == "__main__":
    sys.exit(main())
