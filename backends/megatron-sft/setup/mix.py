#!/usr/bin/env python3
"""Build an SFT data mix: one folder of indexed prefixes that the Apertus SFT trainer reads in a single pass.

The trainer has no per-dataset weights, so the mix is made of files. For every dataset of the spec:
  - `tokens` (optional): a random subset of its documents with about this many tokens, written as new
    tokens.bin/.idx (and tokens.loss_weights.bin/.idx when the dataset stores loss weights);
  - `passes` (default 1): how often it is read; each pass is one prefix `<dataset>__p<k>` in the mix folder,
    linked to the same files.
A spec-wide `scale` (default 1) multiplies every dataset's tokens (the `tokens` target, else the whole dataset):
below 1, every dataset becomes a random subset of that share, read the same number of passes.
Usage: mix.py <spec.yaml> <out_root> [--dry-run]; the mix is written to <out_root>/<spec name>/.
Read the trainer folder with the glob `*__p[0-9]`.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import yaml

# --- Read Megatron index metadata ---
HEADER = b"MMIDIDX\x00\x00"
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}


def read_index(path):
    with open(path, "rb") as f:
        assert f.read(9) == HEADER, f"bad header: {path}"
        assert struct.unpack("<Q", f.read(8))[0] == 1, f"bad version: {path}"
        code = struct.unpack("<B", f.read(1))[0]
        n_seq = struct.unpack("<Q", f.read(8))[0]
        n_doc = struct.unpack("<Q", f.read(8))[0]
        offset = f.tell()
    lengths = np.memmap(path, dtype=np.int32, mode="r", offset=offset, shape=(n_seq,))
    pointers = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 4 * n_seq, shape=(n_seq,))
    docs = np.memmap(path, dtype=np.int64, mode="r", offset=offset + 12 * n_seq, shape=(n_doc,))
    return code, np.asarray(lengths), np.asarray(pointers), np.asarray(docs)


# --- Write subset indexes and copy selected documents ---
def write_index(path, code, lengths):
    itemsize = np.dtype(DTYPES[code]).itemsize
    pointers = np.zeros(len(lengths), dtype=np.int64)
    np.cumsum(lengths[:-1].astype(np.int64) * itemsize, out=pointers[1:])
    with open(path, "wb") as f:
        f.write(HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", code))
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.astype(np.int32).tobytes(order="C"))
        f.write(pointers.tobytes(order="C"))
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes(order="C"))


_JOB = {}  # shared with the forked copy workers


def _copy_chunk(bounds):
    """Copy documents [a, b) of the selection: read each at its source offset, write it at its output offset."""
    a, b = bounds
    j = _JOB
    src = os.open(j["src"], os.O_RDONLY)
    dst = os.open(j["dst"], os.O_WRONLY)
    try:
        for k in range(a, b):
            n = int(j["nbytes"][k])
            data = os.pread(src, n, int(j["src_off"][k]))
            assert len(data) == n, f"short read in {j['src']}"
            os.pwrite(dst, data, int(j["dst_off"][k]))
    finally:
        os.close(src)
        os.close(dst)
    return b - a


# --- Reuse completed subsets and validate prefixes ---
def subset_done(dst_prefix, code, sub_lengths):
    """A finished subset from an earlier attempt: index and .bin match the selection exactly."""
    if not (os.path.exists(dst_prefix + ".bin") and os.path.exists(dst_prefix + ".idx")):
        return False
    dcode, dlengths, _, _ = read_index(dst_prefix + ".idx")
    size = int(sub_lengths.astype(np.int64).sum()) * np.dtype(DTYPES[code]).itemsize
    return dcode == code and np.array_equal(dlengths, sub_lengths) and os.path.getsize(dst_prefix + ".bin") == size


def copy_subset(src_prefix, dst_prefix, sel, log, workers):
    """Copy the selected sequences (sorted indices) of an indexed prefix with parallel positioned reads and writes."""
    import multiprocessing as mp
    code, lengths, pointers, docs = read_index(src_prefix + ".idx")
    itemsize = np.dtype(DTYPES[code]).itemsize
    sub_lengths = lengths[sel]
    name = os.path.basename(os.path.dirname(dst_prefix)) + "/" + os.path.basename(dst_prefix)
    if subset_done(dst_prefix, code, sub_lengths):
        log(f"  {name}: already built, kept")
        return sub_lengths
    nbytes = sub_lengths.astype(np.int64) * itemsize
    dst_off = np.zeros(len(sel), dtype=np.int64)
    np.cumsum(nbytes[:-1], out=dst_off[1:])
    tmp = dst_prefix + ".bin.part"
    with open(tmp, "wb") as f:
        f.truncate(int(nbytes.sum()))
    _JOB.update(src=src_prefix + ".bin", dst=tmp, nbytes=nbytes, src_off=pointers[sel], dst_off=dst_off)
    edges = np.linspace(0, len(sel), workers * 8 + 1, dtype=np.int64)
    chunks = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    t0, done, last = time.time(), 0, 0
    with mp.get_context("fork").Pool(workers) as pool:
        for n in pool.imap_unordered(_copy_chunk, chunks):
            done += n
            if done - last >= len(sel) // 10:
                last = done
                log(f"  {name}: {done:,}/{len(sel):,} documents, {time.time() - t0:.0f} s")
    os.replace(tmp, dst_prefix + ".bin")
    write_index(dst_prefix + ".idx", code, sub_lengths)
    log(f"  {name}: {len(sel):,} documents, {int(nbytes.sum()) / 1e9:.1f} GB in {time.time() - t0:.0f} s")
    return sub_lengths


def check_prefix(prefix):
    """Every SFT prefix: one sequence per document, contiguous pointers, .bin size matching the index."""
    code, lengths, pointers, docs = read_index(prefix + ".idx")
    itemsize = np.dtype(DTYPES[code]).itemsize
    assert np.array_equal(docs, np.arange(len(lengths) + 1)), f"not one sequence per document: {prefix}"
    expected = int(lengths.astype(np.int64).sum()) * itemsize
    actual = os.path.getsize(os.path.realpath(prefix + ".bin"))
    assert expected == actual, f"{prefix}.bin has {actual} bytes, index says {expected}"
    return code, lengths


# --- Select datasets, build pass links, and write the mix report ---
def main():
    # Read the spec and prepare the output directory.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("out_root")
    ap.add_argument("--dry-run", action="store_true", help="select and report, write nothing")
    ap.add_argument("--workers", type=int, default=64, help="parallel copy processes per subset")
    args = ap.parse_args()
    spec = yaml.safe_load(open(args.spec))
    name, source, seed = spec["name"], spec["source"], int(spec.get("seed", 42))
    scale = float(spec.get("scale", 1.0))
    assert 0 < scale <= 1, f"scale must be in (0, 1], got {scale}"
    out = os.path.join(args.out_root, name)
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    if not args.dry_run:
        os.makedirs(os.path.join(out, "subsets"), exist_ok=True)

    report = {"name": name, "source": source, "seed": seed, "scale": scale, "datasets": {}}
    total_trained = 0

    # Select each dataset, write any subset, and create its pass links.
    for ds, rule in spec["datasets"].items():
        rule = rule or {}
        passes = int(rule.get("passes", 1))
        src = os.path.join(source, ds, spec.get("split", "train"), "tokens")
        has_weights = os.path.exists(src + ".loss_weights.idx")
        code, lengths = check_prefix(src)
        if has_weights:
            wcode, wlengths = check_prefix(src + ".loss_weights")
            assert np.array_equal(lengths, wlengths), f"token and weight indices differ: {src}"
        n, tok = len(lengths), int(lengths.astype(np.int64).sum())
        target = int(int(rule.get("tokens", tok)) * scale)
        assert target <= tok, f"{ds}: target {target:,} > available {tok:,} tokens"
        if target < tok:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            k = int(np.searchsorted(np.cumsum(lengths[perm].astype(np.int64)), target)) + 1
            sel = np.sort(perm[:k])
            sub_tok = int(lengths[sel].astype(np.int64).sum())
            log(f"{ds}: {k:,}/{n:,} documents ({100 * k / n:.2f}%), {sub_tok:,}/{tok:,} tokens, x{passes}")
            prefix = os.path.join(out, "subsets", ds, "tokens")
            if not args.dry_run:
                os.makedirs(os.path.dirname(prefix), exist_ok=True)
                copy_subset(src, prefix, sel, log, args.workers)
                if has_weights:
                    copy_subset(src + ".loss_weights", prefix + ".loss_weights", sel, log, args.workers)
            docs_used, tok_used = k, sub_tok
        else:
            log(f"{ds}: all {n:,} documents, {tok:,} tokens, x{passes}")
            prefix, docs_used, tok_used = src, n, tok
        if not args.dry_run:
            for p in range(1, passes + 1):
                link = os.path.join(out, f"{ds}__p{p}")
                for ext in [".bin", ".idx"] + ([".loss_weights.bin", ".loss_weights.idx"] if has_weights else []):
                    if os.path.lexists(link + ext):
                        os.remove(link + ext)
                    os.symlink(os.path.relpath(prefix + ext, out) if prefix.startswith(out) else prefix + ext,
                               link + ext)
        report["datasets"][ds] = {"documents": docs_used, "tokens": tok_used, "passes": passes,
                                  "trained_tokens": tok_used * passes, "loss_weights": has_weights,
                                  "subset": target < tok}
        total_trained += tok_used * passes

    # Aggregate the mix and calculate each dataset's share.
    report["trained_tokens"] = total_trained
    for ds, r in report["datasets"].items():
        r["share"] = round(r["trained_tokens"] / total_trained, 4)
    log(f"total trained tokens: {total_trained:,}")
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return
    # Validate every prefix in the completed mix.
    for ds, r in report["datasets"].items():
        for p in range(1, r["passes"] + 1):
            code, lengths = check_prefix(os.path.join(out, f"{ds}__p{p}"))
            assert int(lengths.astype(np.int64).sum()) == r["tokens"], f"{ds}__p{p}: token count changed"
            if r["loss_weights"]:
                check_prefix(os.path.join(out, f"{ds}__p{p}.loss_weights"))
    with open(os.path.join(out, "mix.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"mix written to {out} (glob '*__p[0-9]'); report {out}/mix.json")


if __name__ == "__main__":
    sys.exit(main())
