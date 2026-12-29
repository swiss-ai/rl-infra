#!/usr/bin/env python3
"""Build an SFT data mix: one folder of indexed prefixes that the Apertus SFT trainer reads in a single pass.

The trainer has no per-dataset weights, so the mix is made of files. Two spec layouts:

1. `datasets` (an SFT mix, e.g. shared/sft/mixes/chonk-v0.2-minichonk.yaml). For every dataset under `source`:
  - `tokens` (optional): a random subset of its documents with about this many tokens. By default (`subset_mode: copy`)
    this writes compact contiguous tokens.bin/.idx (and tokens.loss_weights.bin/.idx when stored); with
    `subset_mode: index` (or `--zero-copy` / `ZERO_COPY=1`) it writes only a zero-copy `.idx` with original byte
    pointers and symlinks the source `.bin` (0 bytes copied, seconds to build);
  - `passes` (default 1): how often it is read; each pass is one prefix `<dataset>__p<k>` in the mix folder,
    linked to the same files.
  A spec-wide `scale` (default 1) multiplies every dataset's tokens (the `tokens` target, else the whole dataset):
  below 1, every dataset becomes a random subset of that share, read the same number of passes.
  Read the trainer folder with the glob `*__p[0-9]`.

2. `parts` (an NTP mix of interleaved rounds, e.g. shared/sft/mixes/minichonk-ntp-r0.yaml): named parts (traces,
  documents, sft), each a list of datasets, each dataset a folder with `<split>/tokens*` (spec `split`, default
  train) and optionally `<validation split>/*.bin`. A dataset is `source: <folder>`, or a name under the part's (or
  the spec's) `source`. Per part:
  - size: the `reference` part (default: the first part without `ratio` or `tokens`) is read whole, `passes` times
    (dataset key, default 1), or `tokens` per dataset; another part gets `ratio` x the reference's tokens, or `tokens`,
    spread over its datasets by `share` (dataset key; default: their sizes). A dataset asked for more than it has is
    read in whole passes plus a random subset for the rest. Subsets use `subset_mode` (`copy` default, or `index` via
    `--zero-copy` / `ZERO_COPY=1`).
  - `loss_weight` (part or dataset key, default 1): every training weight of the part is multiplied by it. Stored
    weights are scaled into new files; a dataset without stored weights and a weight other than 1 gets the trainer's
    own output masking written out (1 on output frames and <|wait|>, 0 on inputs) times the weight.
  - validation: `validation.max_tokens` (default 4M) of each part's held-out data, drawn from its datasets'
    `<validation.split>` prefixes, written with unscaled weights as validation/<part>.bin, one named validation loss
    each (backends/megatron-sft/job/train.sbatch, VALID_DATA_ROOT).
  Prefixes are `<part>__<dataset>__p<kk>` (two digits); read them with the glob `*__p[0-9][0-9]`.
  mix.json reports per part and dataset: documents, tokens, passes, supervised tokens (weight > 0), the sum of the
  weights, and each part's share of the tokens, of the supervised tokens and of the loss weight.

Usage: mix.py <spec.yaml> <out_root> [--dry-run] [--zero-copy | --subset-mode {copy,index}]; the mix is written to
<out_root>/<spec name>/. Called by mix.sh.
"""
import argparse
import glob
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import yaml

HEADER = b"MMIDIDX\x00\x00"
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
OUT_ID, OUT_END_ID, WAIT_ID = 10, 11, 12      # Apertus_2_instruct controls (<|out|>, <|/out|>, <|wait|>)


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


def write_index(path, code, lengths, pointers=None):
    lengths = np.asarray(lengths, dtype=np.int32)
    itemsize = np.dtype(DTYPES[code]).itemsize
    if pointers is None:
        pointers = np.zeros(len(lengths), dtype=np.int64)
        if len(lengths) > 1:
            np.cumsum(lengths[:-1].astype(np.int64) * itemsize, out=pointers[1:])
    else:
        pointers = np.ascontiguousarray(pointers, dtype=np.int64)
        assert len(pointers) == len(lengths), f"pointers/lengths mismatch ({len(pointers)} vs {len(lengths)})"
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", code))
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.tobytes(order="C"))
        f.write(pointers.tobytes(order="C"))
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes(order="C"))
    os.replace(tmp, path)


_JOB = {}  # shared with the forked copy workers


def _pread_all(fd, n, offset):
    chunks = []
    rem = n
    while rem > 0:
        buf = os.pread(fd, rem, offset)
        if not buf:
            raise OSError(f"unexpected EOF during pread (remaining {rem} of {n} bytes)")
        chunks.append(buf)
        offset += len(buf)
        rem -= len(buf)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite ({written}/{total} bytes written)")
        written += n


def _copy_chunk(bounds):
    """Copy documents [a, b) of the selection: read each at its source offset, write it at its output offset."""
    a, b = bounds
    j = _JOB
    src = os.open(j["src"], os.O_RDONLY)
    dst = os.open(j["dst"], os.O_WRONLY)
    try:
        for k in range(a, b):
            n = int(j["nbytes"][k])
            data = _pread_all(src, n, int(j["src_off"][k]))
            _pwrite_all(dst, data, int(j["dst_off"][k]))
    finally:
        os.close(src)
        os.close(dst)
    return b - a


def _is_contiguous(lengths, pointers, itemsize):
    if len(lengths) == 0:
        return True
    expected = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * itemsize, out=expected[1:])
    return np.array_equal(pointers, expected)


def subset_done(dst_prefix, code, sub_lengths):
    """A finished physical-copy subset from an earlier attempt: real .bin and contiguous .idx match exactly."""
    dst_bin = dst_prefix + ".bin"
    dst_idx = dst_prefix + ".idx"
    if os.path.islink(dst_bin) or not (os.path.exists(dst_bin) and os.path.exists(dst_idx)):
        return False
    try:
        dcode, dlengths, dpointers, ddocs = read_index(dst_idx)
    except Exception:
        return False
    itemsize = np.dtype(DTYPES[code]).itemsize
    size = int(sub_lengths.astype(np.int64).sum()) * itemsize
    return (
        dcode == code
        and np.array_equal(dlengths, sub_lengths)
        and np.array_equal(ddocs, np.arange(len(sub_lengths) + 1))
        and _is_contiguous(dlengths, dpointers, itemsize)
        and os.path.getsize(dst_bin) == size
    )


def index_subset_done(src_prefix, dst_prefix, code, sub_lengths, sub_pointers):
    """A finished zero-copy subset: symlinked .bin to the exact source file and matching .idx pointers."""
    dst_bin = dst_prefix + ".bin"
    dst_idx = dst_prefix + ".idx"
    if not (os.path.islink(dst_bin) and os.path.exists(dst_bin) and os.path.exists(dst_idx)):
        return False
    try:
        dcode, dlengths, dpointers, ddocs = read_index(dst_idx)
    except Exception:
        return False
    return (
        dcode == code
        and np.array_equal(dlengths, sub_lengths)
        and np.array_equal(dpointers, sub_pointers)
        and np.array_equal(ddocs, np.arange(len(sub_lengths) + 1))
        and os.path.realpath(dst_bin) == os.path.realpath(src_prefix + ".bin")
    )


def index_subset(src_prefix, dst_prefix, sel, log):
    """Build a zero-copy subset view: new .idx with selected pointers and a symlink to the source .bin."""
    code, lengths, pointers, _ = read_index(src_prefix + ".idx")
    sub_lengths = lengths[sel]
    sub_pointers = pointers[sel]
    name = os.path.basename(os.path.dirname(dst_prefix)) + "/" + os.path.basename(dst_prefix)
    if index_subset_done(src_prefix, dst_prefix, code, sub_lengths, sub_pointers):
        log(f"  {name}: zero-copy index already built, kept")
        return sub_lengths
    src_bin = os.path.realpath(src_prefix + ".bin")
    dst_bin = dst_prefix + ".bin"
    tmp_link = dst_bin + ".part"
    if os.path.lexists(tmp_link):
        os.remove(tmp_link)
    os.symlink(src_bin, tmp_link)
    os.replace(tmp_link, dst_bin)
    write_index(dst_prefix + ".idx", code, sub_lengths, sub_pointers)
    itemsize = np.dtype(DTYPES[code]).itemsize
    tok_bytes = int(sub_lengths.astype(np.int64).sum()) * itemsize
    log(f"  {name}: zero-copy index, {len(sel):,} documents ({tok_bytes / 1e9:.1f} GB virtual, 0 B copied)")
    return sub_lengths


def build_subset(src_prefix, dst_prefix, sel, log, workers, subset_mode):
    if subset_mode == "index":
        return index_subset(src_prefix, dst_prefix, sel, log)
    return copy_subset(src_prefix, dst_prefix, sel, log, workers)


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
    _JOB.update(src=os.path.realpath(src_prefix + ".bin"), dst=tmp, nbytes=nbytes, src_off=pointers[sel],
                dst_off=dst_off)
    edges = np.linspace(0, len(sel), workers * 8 + 1, dtype=np.int64)
    chunks = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    t0, done, last = time.time(), 0, 0
    with mp.get_context("fork").Pool(workers) as pool:
        for n in pool.imap_unordered(_copy_chunk, chunks):
            done += n
            if done - last >= max(1, len(sel) // 10):
                last = done
                log(f"  {name}: {done:,}/{len(sel):,} documents, {time.time() - t0:.0f} s")
    os.replace(tmp, dst_prefix + ".bin")
    write_index(dst_prefix + ".idx", code, sub_lengths)
    log(f"  {name}: {len(sel):,} documents, {int(nbytes.sum()) / 1e9:.1f} GB in {time.time() - t0:.0f} s")
    return sub_lengths


def check_prefix(prefix, *, allow_noncontiguous=False):
    """Verify an indexed prefix: non-empty, positive lengths, one sequence per document, valid pointers and .bin size."""
    code, lengths, pointers, docs = read_index(prefix + ".idx")
    itemsize = np.dtype(DTYPES[code]).itemsize
    assert len(lengths) > 0, f"empty index: {prefix}"
    assert (lengths > 0).all(), f"non-positive sequence length in {prefix}"
    assert np.array_equal(docs, np.arange(len(lengths) + 1)), f"not one sequence per document: {prefix}"
    actual = os.path.getsize(os.path.realpath(prefix + ".bin"))
    expected = int(lengths.astype(np.int64).sum()) * itemsize
    if _is_contiguous(lengths, pointers, itemsize) and expected == actual:
        return code, lengths
    assert allow_noncontiguous, (
        f"non-contiguous pointers in {prefix}"
        if not _is_contiguous(lengths, pointers, itemsize)
        else f"{prefix}.bin has {actual} bytes, index says {expected}"
    )
    assert (pointers >= 0).all(), f"negative pointer in {prefix}"
    assert (pointers % itemsize == 0).all(), f"unaligned pointer in {prefix}"
    if len(lengths) > 1:
        assert (pointers[1:] >= pointers[:-1] + lengths[:-1].astype(np.int64) * itemsize).all(), (
            f"overlapping or unsorted pointers in {prefix}"
        )
    end = int(pointers[-1]) + int(lengths[-1]) * itemsize
    assert end <= actual, f"{prefix}.bin has {actual} bytes, index reaches {end}"
    return code, lengths


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_prefix_blocks(src, lengths, pointers, itemsize, max_tokens=1 << 28):
    """Yield (block_array, seq_lengths) chunks for both contiguous and zero-copy non-contiguous prefixes."""
    if _is_contiguous(lengths, pointers, itemsize):
        ends = np.concatenate([[0], np.cumsum(lengths.astype(np.int64))])
        for a, b in blocks(lengths, max_tokens=max_tokens):
            yield np.asarray(src[ends[a]:ends[b]]), lengths[a:b]
        return
    # Non-contiguous zero-copy index: gather each selected sequence by its stored pointer.
    gather_budget = min(max_tokens, 1 << 26)
    for a, b in blocks(lengths, max_tokens=gather_budget):
        parts = [
            src[int(pointers[i]) // itemsize:int(pointers[i]) // itemsize + int(lengths[i])]
            for i in range(a, b)
        ]
        yield np.concatenate(parts) if len(parts) > 1 else np.asarray(parts[0]), lengths[a:b]


def resolve_subset_mode(spec, args):
    mode = args.subset_mode if args.subset_mode is not None else spec.get("subset_mode", "copy")
    assert mode in ("copy", "index"), f"subset_mode must be 'copy' or 'index', got {mode!r}"
    return mode


def link(target, name, out):
    if os.path.lexists(name):
        os.remove(name)
    real_target = os.path.realpath(target)
    real_out = os.path.realpath(out)
    try:
        inside = os.path.commonpath([real_target, real_out]) == real_out
    except ValueError:
        inside = False
    os.symlink(os.path.relpath(target, out) if inside else target, name)


def datasets_main(spec, args, log):
    """Layout 1: an SFT mix of subsets and passes (unchanged behaviour)."""
    name, source, seed = spec["name"], spec["source"], int(spec.get("seed", 42))
    scale = float(spec.get("scale", 1.0))
    subset_mode = resolve_subset_mode(spec, args)
    assert 0 < scale <= 1, f"scale must be in (0, 1], got {scale}"
    out = os.path.join(args.out_root, name)
    if not args.dry_run:
        os.makedirs(os.path.join(out, "subsets"), exist_ok=True)
        for old in glob.glob(os.path.join(out, "*__p[0-9]*")):
            if os.path.lexists(old):
                os.remove(old)

    report = {"name": name, "source": source, "seed": seed, "scale": scale, "subset_mode": subset_mode, "datasets": {}}
    total_trained = 0
    for ds, rule in spec["datasets"].items():
        rule = rule or {}
        passes = int(rule.get("passes", 1))
        assert 1 <= passes <= 9, f"{ds}: passes must be in 1..9 for glob '*__p[0-9]', got {passes}"
        src = os.path.join(source, ds, spec.get("split", "train"), "tokens")
        has_weights = os.path.exists(src + ".loss_weights.idx")
        code, lengths = check_prefix(src, allow_noncontiguous=True)
        if has_weights:
            wcode, wlengths = check_prefix(src + ".loss_weights", allow_noncontiguous=True)
            assert np.array_equal(lengths, wlengths), f"token and weight indices differ: {src}"
        n, tok = len(lengths), int(lengths.astype(np.int64).sum())
        target = int(float(rule.get("tokens", tok)) * scale)
        assert target <= tok, f"{ds}: target {target:,} > available {tok:,} tokens"
        if target < tok:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            k = int(np.searchsorted(np.cumsum(lengths[perm].astype(np.int64)), target)) + 1
            sel = np.sort(perm[:k])
            sub_tok = int(lengths[sel].astype(np.int64).sum())
            log(f"{ds}: {k:,}/{n:,} documents ({100 * k / n:.2f}%), {sub_tok:,}/{tok:,} tokens, x{passes} ({subset_mode})")
            prefix = os.path.join(out, "subsets", ds, "tokens")
            if not args.dry_run:
                os.makedirs(os.path.dirname(prefix), exist_ok=True)
                build_subset(src, prefix, sel, log, args.workers, subset_mode)
                if has_weights:
                    build_subset(src + ".loss_weights", prefix + ".loss_weights", sel, log, args.workers, subset_mode)
            docs_used, tok_used = k, sub_tok
        else:
            log(f"{ds}: all {n:,} documents, {tok:,} tokens, x{passes}")
            prefix, docs_used, tok_used = src, n, tok
        if not args.dry_run:
            for p in range(1, passes + 1):
                for ext in [".bin", ".idx"] + ([".loss_weights.bin", ".loss_weights.idx"] if has_weights else []):
                    link(prefix + ext, os.path.join(out, f"{ds}__p{p}") + ext, out)
        report["datasets"][ds] = {"documents": docs_used, "tokens": tok_used, "passes": passes,
                                  "trained_tokens": tok_used * passes, "loss_weights": has_weights,
                                  "subset": target < tok}
        total_trained += tok_used * passes

    report["trained_tokens"] = total_trained
    for ds, r in report["datasets"].items():
        r["share"] = round(r["trained_tokens"] / total_trained, 4)
    log(f"total trained tokens: {total_trained:,}")
    if args.dry_run:
        print(json.dumps(report, indent=1))
        return
    # Check every prefix of the finished folder as the trainer will read it.
    allow_nc = (subset_mode == "index")
    for ds, r in report["datasets"].items():
        for p in range(1, r["passes"] + 1):
            code, lengths = check_prefix(os.path.join(out, f"{ds}__p{p}"), allow_noncontiguous=allow_nc)
            assert int(lengths.astype(np.int64).sum()) == r["tokens"], f"{ds}__p{p}: token count changed"
            if r["loss_weights"]:
                check_prefix(os.path.join(out, f"{ds}__p{p}.loss_weights"), allow_noncontiguous=allow_nc)
    with open(os.path.join(out, "mix.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"mix written to {out} (glob '*__p[0-9]', subset_mode={subset_mode}); report {out}/mix.json")


# ---------------------------------------------------------------------------------------------------- layout 2: parts

def output_weights(tokens, seq_lengths=None):
    """Exact parity with apertus_sft_dataset.py._output_mask(): per-sequence boolean toggle (active=True on <|out|>,
    marks token if active or <|wait|>, active=False after <|/out|>). Resets state at every sequence boundary when
    `seq_lengths` is provided so unclosed/stray controls never bleed across sequences in a block."""
    t = np.asarray(tokens)
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.arange(1, n + 1, dtype=np.int64)
    last_out = np.maximum.accumulate(np.where(t == OUT_ID, idx, 0))
    close_before = np.zeros(n, dtype=np.int64)
    if n > 1:
        close_before[1:] = np.where(t[:-1] == OUT_END_ID, idx[:-1], 0)
    if seq_lengths is not None and len(seq_lengths) > 1:
        starts = np.cumsum(np.asarray(seq_lengths, dtype=np.int64)[:-1])
        starts = starts[starts < n]
        close_before[starts] = np.maximum(close_before[starts], starts)
    last_end_before = np.maximum.accumulate(close_before)
    return ((last_out > last_end_before) | (t == WAIT_ID)).astype(np.float32)


def blocks(lengths, max_tokens=1 << 28):
    """[first, last) sequence ranges of at most about max_tokens tokens, on sequence boundaries."""
    ends = np.cumsum(lengths.astype(np.int64))
    first = 0
    while first < len(lengths):
        start = ends[first - 1] if first else 0
        last = int(np.searchsorted(ends, start + max_tokens, side="right"))
        last = max(last, first + 1)
        yield first, last
        first = last


def _weights_meta(tok_prefix, scale, stored, lengths):
    src_base = (tok_prefix + ".loss_weights") if stored else tok_prefix
    src_bin = os.path.realpath(src_base + ".bin")
    src_idx = os.path.realpath(src_base + ".idx")
    st = os.stat(src_bin)
    return {
        "src_bin": src_bin,
        "src_size": st.st_size,
        "src_mtime_ns": st.st_mtime_ns,
        "src_idx_sha256": _sha256_file(src_idx),
        "loss_weight": float(scale),
        "stored": bool(stored),
        "n_seq": int(len(lengths)),
        "total_tokens": int(lengths.astype(np.int64).sum()),
    }


def weights_done(wprefix, tok_prefix, scale, stored):
    """True only when cached scaled weights exist, pass index/size checks, and match source + loss_weight."""
    meta_path = wprefix + ".loss_weights.meta.json"
    if not os.path.exists(meta_path):
        return False
    try:
        _, lengths = check_prefix(tok_prefix, allow_noncontiguous=True)
        expected = _weights_meta(tok_prefix, scale, stored, lengths)
        with open(meta_path) as f:
            cached = json.load(f)
        return cached == expected and subset_done(wprefix + ".loss_weights", 7, lengths)
    except Exception:
        return False


def write_weights(prefix, out_prefix, scale, stored):
    """out_prefix.loss_weights.{bin,idx}: stored weights x scale, or the output masking x scale (float32)."""
    code, lengths = check_prefix(prefix, allow_noncontiguous=True)
    if stored:
        wcode, wlengths = check_prefix(prefix + ".loss_weights", allow_noncontiguous=True)
        assert np.array_equal(lengths, wlengths), f"token and weight indices differ: {prefix}"
        _, _, pointers, _ = read_index(prefix + ".loss_weights.idx")
        dtype = DTYPES[wcode]
        src = np.memmap(os.path.realpath(prefix + ".loss_weights.bin"), mode="r", dtype=dtype)
    else:
        _, _, pointers, _ = read_index(prefix + ".idx")
        dtype = DTYPES[code]
        src = np.memmap(os.path.realpath(prefix + ".bin"), mode="r", dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    total, count = 0.0, 0
    with open(out_prefix + ".loss_weights.bin.part", "wb") as f:
        for block, seq_lens in _iter_prefix_blocks(src, lengths, pointers, itemsize):
            w = block.astype(np.float32) * scale if stored else output_weights(block, seq_lens) * scale
            assert np.all(np.isfinite(w)) and np.all(w >= 0), f"bad weights in {prefix}"
            total += float(w.sum(dtype=np.float64))
            count += int((w > 0).sum())
            f.write(w.astype(np.float32).tobytes())
    os.replace(out_prefix + ".loss_weights.bin.part", out_prefix + ".loss_weights.bin")
    write_index(out_prefix + ".loss_weights.idx", 7, lengths)
    meta_tmp = out_prefix + ".loss_weights.meta.json.part"
    with open(meta_tmp, "w") as f:
        json.dump(_weights_meta(prefix, scale, stored, lengths), f, indent=1)
    os.replace(meta_tmp, out_prefix + ".loss_weights.meta.json")
    return total, count


def weight_stats(prefix, stored):
    """Sum of the weights and supervised tokens (weight > 0) of a prefix as the trainer weights it."""
    code, lengths = check_prefix(prefix, allow_noncontiguous=True)
    if stored:
        wcode, wlengths = check_prefix(prefix + ".loss_weights", allow_noncontiguous=True)
        assert np.array_equal(lengths, wlengths), f"token and weight indices differ: {prefix}"
        _, _, pointers, _ = read_index(prefix + ".loss_weights.idx")
        dtype = DTYPES[wcode]
        src = np.memmap(os.path.realpath(prefix + ".loss_weights.bin"), mode="r", dtype=dtype)
    else:
        _, _, pointers, _ = read_index(prefix + ".idx")
        dtype = DTYPES[code]
        src = np.memmap(os.path.realpath(prefix + ".bin"), mode="r", dtype=dtype)
    itemsize = np.dtype(dtype).itemsize
    total, count = 0.0, 0
    for block, seq_lens in _iter_prefix_blocks(src, lengths, pointers, itemsize):
        w = block.astype(np.float32) if stored else output_weights(block, seq_lens)
        assert np.all(np.isfinite(w)) and np.all(w >= 0), f"bad weights in {prefix}"
        total += float(w.sum(dtype=np.float64))
        count += int((w > 0).sum())
    return total, count


def draw(lengths, target, rng):
    """Sorted indices of a random subset with about `target` tokens."""
    perm = rng.permutation(len(lengths))
    k = int(np.searchsorted(np.cumsum(lengths[perm].astype(np.int64)), target)) + 1
    return np.sort(perm[:min(k, len(lengths))])


def resolve(part, ds, rule, spec):
    """The dataset's folder; environment variables in paths ($SCRATCH, $SFT_OUT) are expanded."""
    if rule.get("source"):
        return os.path.expandvars(rule["source"])
    root = part.get("source", spec.get("source"))
    assert root, f"dataset {ds}: no source (dataset key `source`, or `source` of its part or the spec)"
    return os.path.join(os.path.expandvars(root), ds)


def parts_main(spec, args, log):
    name, seed = spec["name"], int(spec.get("seed", 42))
    split = spec.get("split", "train")
    subset_mode = resolve_subset_mode(spec, args)
    vspec = spec.get("validation", {}) or {}
    vsplit, vmax = vspec.get("split", "validation"), int(float(vspec.get("max_tokens", 4e6)))
    seq_len = int(spec.get("seq_len", 0))
    parts = spec["parts"]
    out = os.path.join(args.out_root, name)
    reference = spec.get("reference") or next(
        (p for p, r in parts.items() if "ratio" not in r and "tokens" not in r),
        None,
    )
    assert reference is None or reference in parts, f"reference part {reference} not in parts"
    if reference is not None:
        assert "tokens" not in parts[reference] and "ratio" not in parts[reference], (
            f"reference part {reference} cannot set part-level tokens/ratio; set tokens on its datasets instead"
        )
    rng = np.random.default_rng(seed)

    # Datasets, their training prefix and size.
    plan = {}
    for pname, part in parts.items():
        plan[pname] = {}
        for ds, rule in (part.get("datasets") or {}).items():
            rule = rule or {}
            folder = resolve(part, ds, rule, spec)
            src = os.path.join(folder, split, "tokens")
            code, lengths = check_prefix(src, allow_noncontiguous=True)
            stored = os.path.exists(src + ".loss_weights.idx")
            if stored:
                wcode, wlengths = check_prefix(src + ".loss_weights", allow_noncontiguous=True)
                assert np.array_equal(lengths, wlengths), f"token and weight indices differ: {src}"
            weight = float(rule.get("loss_weight", part.get("loss_weight", 1.0)))
            assert weight > 0, f"{pname}/{ds}: loss_weight must be > 0 (leave the dataset out instead)"
            plan[pname][ds] = {"folder": folder, "src": src, "lengths": lengths, "stored": stored, "weight": weight,
                               "available": int(lengths.astype(np.int64).sum()), "rule": rule,
                               "longest": int(lengths.max()) if len(lengths) else 0}
    # Token targets: the reference part as asked, the others relative to it (or explicit part-level tokens).
    ref_tokens = 0
    if reference is not None:
        for ds, d in plan[reference].items():
            d["target"] = int(float(d["rule"].get("tokens", d["available"]))) * int(d["rule"].get("passes", 1))
            ref_tokens += d["target"]
    for pname, part in parts.items():
        if pname == reference:
            continue
        if "tokens" in part:
            target = int(float(part["tokens"]))
        else:
            assert reference is not None, f"part {pname} uses ratio without a reference part"
            target = int(float(part.get("ratio", 1.0)) * ref_tokens)
        shares = {ds: float(d["rule"].get("share", d["available"])) for ds, d in plan[pname].items()}
        assert sum(shares.values()) > 0, f"part {pname} has no data"
        for ds, d in plan[pname].items():
            d["target"] = int(target * shares[ds] / sum(shares.values()))
    log(f"reference part {reference}: {ref_tokens:,} tokens" if reference is not None else "explicit-tokens spec (no reference part)")

    report = {"name": name, "seed": seed, "split": split, "reference": reference,
              "subset_mode": subset_mode, "parts": {}}
    prefixes = []
    if not args.dry_run:
        os.makedirs(os.path.join(out, "subsets"), exist_ok=True)
        os.makedirs(os.path.join(out, "weights"), exist_ok=True)
        for old in glob.glob(os.path.join(out, "*__p[0-9][0-9]*")):
            os.remove(old)
    for pname, datasets in plan.items():
        rp = report["parts"][pname] = {"datasets": {}}
        for ds, d in datasets.items():
            lengths, avail, target = d["lengths"], d["available"], d["target"]
            if pname == reference and "tokens" in d["rule"] and int(d["rule"].get("passes", 1)) > 1:
                per_pass = int(float(d["rule"]["tokens"]))
                n_passes = int(d["rule"]["passes"])
                if per_pass < avail:
                    sel = draw(lengths, per_pass, rng)
                    reads = [("subset", sel)] * n_passes
                else:
                    passes, rest = divmod(target, avail) if avail else (0, 0)
                    reads = [("all", None)] * int(passes)
                    if rest > 0.005 * avail or (passes == 0 and target > 0):
                        reads.append(("subset", draw(lengths, rest if passes else target, rng)))
            else:
                passes, rest = divmod(target, avail) if avail else (0, 0)
                if pname == reference and "tokens" not in d["rule"]:
                    passes, rest = int(d["rule"].get("passes", 1)), 0
                reads = [("all", None)] * int(passes)
                if rest > 0.005 * avail or (passes == 0 and target > 0):
                    reads.append(("subset", draw(lengths, rest if passes else target, rng)))
            assert len(reads) <= 99, f"{pname}/{ds}: {len(reads)} passes exceeds 99 for glob '*__p[0-9][0-9]'"
            # The prefixes this dataset contributes, with their tokens and weights.
            stem = f"{pname}__{ds}"
            rd = rp["datasets"][ds] = {"folder": d["folder"], "available_tokens": avail, "target_tokens": target,
                                       "loss_weight": d["weight"],
                                       "weights": "stored" if d["stored"] else "derived", "reads": []}
            if seq_len and d["longest"] > seq_len:
                rd["warning"] = f"longest sequence {d['longest']:,} > seq_len {seq_len:,}: the trainer cuts it"
                log(f"WARNING {pname}/{ds}: {rd['warning']}")
            for k, (kind, sel) in enumerate(reads, 1):
                prefix = os.path.join(out, f"{stem}__p{k:02d}")
                if kind == "all":
                    tok_prefix, docs, toks = d["src"], len(lengths), avail
                else:
                    tok_prefix = os.path.join(out, "subsets", stem, "tokens")
                    docs, toks = len(sel), int(lengths[sel].astype(np.int64).sum())
                rd["reads"].append({"kind": kind, "documents": docs, "tokens": toks})
                log(f"{pname}/{ds} p{k:02d}: {kind}, {docs:,} documents, {toks:,} tokens, weight x{d['weight']}")
                if args.dry_run:
                    continue
                if kind == "subset":
                    os.makedirs(os.path.dirname(tok_prefix), exist_ok=True)
                    build_subset(d["src"], tok_prefix, sel, log, args.workers, subset_mode)
                    if d["stored"]:
                        build_subset(d["src"] + ".loss_weights", tok_prefix + ".loss_weights",
                                     sel, log, args.workers, subset_mode)
                for ext in (".bin", ".idx"):
                    link(tok_prefix + ext, prefix + ext, out)
                # Weights: stored as they are (weight 1), else written x weight; none for derived masking at 1.
                if d["weight"] != 1.0:
                    wprefix = os.path.join(out, "weights", stem, kind, "tokens")
                    if not weights_done(wprefix, tok_prefix, d["weight"], d["stored"]):
                        os.makedirs(os.path.dirname(wprefix), exist_ok=True)
                        write_weights(tok_prefix, wprefix, d["weight"], d["stored"])
                    for ext in (".loss_weights.bin", ".loss_weights.idx"):
                        link(wprefix + ext, prefix + ext, out)
                elif d["stored"]:
                    for ext in (".loss_weights.bin", ".loss_weights.idx"):
                        link(tok_prefix + ext, prefix + ext, out)
                prefixes.append((pname, ds, prefix))
    if args.dry_run:
        print(json.dumps(report, indent=1, default=str))
        return

    # Validation: one prefix per part, unscaled weights written out (derived masking made explicit).
    vdir = os.path.join(out, "validation")
    os.makedirs(vdir, exist_ok=True)
    for old in glob.glob(os.path.join(vdir, "*")):
        os.remove(old)
    for pname, datasets in plan.items():
        sources = []
        for ds, d in datasets.items():
            for p in sorted(glob.glob(os.path.join(d["folder"], vsplit, "*.bin"))):
                if p.endswith(".loss_weights.bin"):
                    continue
                prefix = p[:-4]
                code, lengths = check_prefix(prefix, allow_noncontiguous=True)
                sources.append((prefix, code, lengths, os.path.exists(prefix + ".loss_weights.idx")))
        if not sources or vmax <= 0:
            log(f"validation {pname}: none")
            continue
        avail = sum(int(s[2].astype(np.int64).sum()) for s in sources)
        if avail == 0:
            log(f"validation {pname}: empty")
            continue
        frac = min(1.0, vmax / avail)
        tokens_out, weights_out, lens_out = [], [], []
        for prefix, code, lengths, stored in sources:
            sel = np.arange(len(lengths)) if frac >= 1 else draw(lengths, frac * lengths.astype(np.int64).sum(), rng)
            _, _, pointers, _ = read_index(prefix + ".idx")
            data = np.memmap(os.path.realpath(prefix + ".bin"), mode="r", dtype=DTYPES[code])
            wdata, wpointers, witem = None, None, 0
            if stored:
                wcode, wlengths = check_prefix(prefix + ".loss_weights", allow_noncontiguous=True)
                assert np.array_equal(lengths, wlengths), f"validation token and weight indices differ: {prefix}"
                _, _, wpointers, _ = read_index(prefix + ".loss_weights.idx")
                wdata = np.memmap(os.path.realpath(prefix + ".loss_weights.bin"), mode="r", dtype=DTYPES[wcode])
                witem = np.dtype(DTYPES[wcode]).itemsize
            item = np.dtype(DTYPES[code]).itemsize
            for i in sel:
                a = int(pointers[i]) // item
                t = np.asarray(data[a:a + int(lengths[i])]).astype(np.int32)
                if seq_len and len(t) > seq_len:
                    continue
                if stored:
                    wa = int(wpointers[i]) // witem
                    w = np.asarray(wdata[wa:wa + len(t)]).astype(np.float32)
                    assert np.all(np.isfinite(w)) and np.all(w >= 0), f"bad validation weights in {prefix}[{i}]"
                else:
                    w = output_weights(t)
                if not (w > 0).any():
                    continue
                tokens_out.append(t)
                weights_out.append(w)
                lens_out.append(len(t))
        if not tokens_out:
            log(f"validation {pname}: 0 sequences kept")
            continue
        lens = np.asarray(lens_out, dtype=np.int32)
        prefix = os.path.join(vdir, pname)
        np.concatenate(tokens_out).astype(np.int32).tofile(prefix + ".bin.part")
        os.replace(prefix + ".bin.part", prefix + ".bin")
        np.concatenate(weights_out).astype(np.float32).tofile(prefix + ".loss_weights.bin.part")
        os.replace(prefix + ".loss_weights.bin.part", prefix + ".loss_weights.bin")
        write_index(prefix + ".idx", 4, lens)
        write_index(prefix + ".loss_weights.idx", 7, lens)
        report["parts"][pname]["validation"] = {"sequences": int(len(lens)), "tokens": int(lens.sum()),
                                                "supervised_tokens": int(sum(int((w > 0).sum()) for w in weights_out))}
        log(f"validation {pname}: {len(lens):,} sequences, {int(lens.sum()):,} tokens -> {prefix}")

    # Check every prefix as the trainer reads it, and count tokens and weights per part.
    allow_nc = (subset_mode == "index")
    totals = {"tokens": 0, "supervised": 0, "weight": 0.0}
    for pname, ds, prefix in prefixes:
        code, lengths = check_prefix(prefix, allow_noncontiguous=allow_nc)
        stored = os.path.exists(prefix + ".loss_weights.idx")
        wsum, wcount = weight_stats(prefix, stored)
        rp = report["parts"][pname]
        rp["tokens"] = rp.get("tokens", 0) + int(lengths.astype(np.int64).sum())
        rp["supervised_tokens"] = rp.get("supervised_tokens", 0) + wcount
        rp["weight_sum"] = rp.get("weight_sum", 0.0) + wsum
        totals["tokens"] += int(lengths.astype(np.int64).sum())
        totals["supervised"] += wcount
        totals["weight"] += wsum
    for pname, rp in report["parts"].items():
        if "tokens" not in rp:
            continue
        rp["share_tokens"] = round(rp["tokens"] / totals["tokens"], 4)
        rp["share_supervised"] = round(rp["supervised_tokens"] / max(1, totals["supervised"]), 4)
        rp["share_loss_weight"] = round(rp["weight_sum"] / max(1e-9, totals["weight"]), 4)
        log(f"part {pname}: {rp['tokens']:,} tokens ({100 * rp['share_tokens']:.1f} %), "
            f"{rp['supervised_tokens']:,} supervised ({100 * rp['share_supervised']:.1f} %), "
            f"loss weight share {100 * rp['share_loss_weight']:.1f} %")
    report["trained_tokens"] = totals["tokens"]
    report["supervised_tokens"] = totals["supervised"]
    report["glob"] = "*__p[0-9][0-9]"
    with open(os.path.join(out, "mix.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    log(f"mix written to {out} (glob '*__p[0-9][0-9]', subset_mode={subset_mode}, validation {vdir}); report {out}/mix.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("out_root")
    ap.add_argument("--dry-run", action="store_true", help="select and report, write nothing")
    ap.add_argument("--workers", type=int, default=64, help="parallel copy processes per subset (subset_mode=copy)")
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument("--subset-mode", choices=("copy", "index"), default=None,
                            help="how to materialize subsets: 'copy' writes compact .bin files (default), "
                                 "'index' writes zero-copy .idx views with symlinked .bin (overrides spec subset_mode)")
    mode_group.add_argument("--zero-copy", action="store_const", const="index", dest="subset_mode",
                            help="shorthand for --subset-mode index (zero-copy .idx views, 0 B copied)")
    args = ap.parse_args()
    spec = yaml.safe_load(open(args.spec))
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    if "parts" in spec:
        parts_main(spec, args, log)
    else:
        datasets_main(spec, args, log)


if __name__ == "__main__":
    sys.exit(main())
