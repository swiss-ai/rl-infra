#!/usr/bin/env python3
"""SFT pre-flight: derive the training length (train_iters) without starting a job.

Megatron computes it in prepare_apertus_sft_epochs as

    samples_per_epoch = ceil(packs / GBS) * GBS
    train_iters       = epochs * samples_per_epoch // GBS

so the only unknown is `packs`, the number of BFD bins one epoch packs into. This
reads the document lengths out of each <prefix>.idx and reproduces the packing.

The count is exact: the padded tail of each epoch is counted as the trainer counts it.
Several prefixes (--data repeated, or --data-root/--data-glob as the launch scripts
discover them) are packed independently and summed. Needs only numpy; the .bin files
are never read, and the job still builds its own index. --check compares the packing
copy below against indices that earlier jobs cached. Assumes the whole dataset is the
training split, as all launch scripts configure it.

Usage:
    python3 backends/megatron-sft/config/preflight.py --data <root>/tokens --seq-len 8192 --gbs 256 --epochs 1
    python3 backends/megatron-sft/config/preflight.py --data-root <root> --seq-len 16384   # CP comes from seq-per-rank
    TOTAL_ITERS=$(python3 backends/megatron-sft/config/preflight.py --data ... --quiet)
    python3 backends/megatron-sft/config/preflight.py --check          # verify against every cached index
"""

import argparse
import bisect
import glob
import json
import math
import os
import struct
import sys

import numpy as np

# --- Read Megatron index metadata and document lengths ---
_INDEX_HEADER = b"MMIDIDX\x00\x00"


def read_sequence_lengths(prefix):
    """Document lengths from <prefix>.idx. Mirrors _IndexReader; the .bin is never read."""
    path = prefix + ".idx"
    if not os.path.isfile(path):
        raise SystemExit(f"ERROR: no index at {path}")
    with open(path, "rb") as stream:
        if stream.read(9) != _INDEX_HEADER:
            raise SystemExit(f"ERROR: {path} is not a Megatron index (bad magic)")
        try:
            version = struct.unpack("<Q", stream.read(8))[0]
            struct.unpack("<B", stream.read(1))                 # dtype code
            count = struct.unpack("<Q", stream.read(8))[0]      # sequences
            documents = struct.unpack("<Q", stream.read(8))[0]  # document_indices entries
        except struct.error:
            raise SystemExit(f"ERROR: {path} is truncated")
        if version != 1:
            raise SystemExit(f"ERROR: {path} is index version {version}, expected 1")
        # --ap-sft requires one sequence per conversation.
        if documents != count + 1:
            raise SystemExit(
                f"ERROR: {path} holds {documents - 1} documents for {count} sequences; "
                "--ap-sft needs exactly one sequence per conversation"
            )
        offset = stream.tell()
        # Lengths (int32) and pointers (int64) precede the document boundaries.
        document_offset = offset + count * 12
        if os.fstat(stream.fileno()).st_size < document_offset + documents * 8:
            raise SystemExit(f"ERROR: {path} is truncated")
    document_indices = np.memmap(
        path, mode="r", dtype=np.int64, shape=(documents,), offset=document_offset
    )
    if not np.array_equal(document_indices, np.arange(count + 1)):
        raise SystemExit(f"ERROR: {path} needs exactly one sequence per conversation")
    if count == 0:
        return np.empty(0, dtype=np.int32)
    lengths = np.memmap(path, mode="r", order="C", dtype=np.int32, shape=(count,), offset=offset)
    return np.asarray(lengths)


# --- Reproduce the trainer's BFD packing count ---
def bfd_bin_count(packing_lengths, order, capacity, max_docs_per_bin):
    """Number of BFD bins. Transcribed from _build_sample_idx_bfd_python in gpt_dataset.py;
    only the bin count is kept, the document reordering is not needed here."""
    doc_lengths = packing_lengths[order].astype(np.int64)
    sorted_positions = np.argsort(-doc_lengths, kind="stable")

    bins_sorted = []   # (remaining capacity, bin id), kept sorted for bisect
    bin_sizes = []     # documents placed per bin

    def capped(bin_id):
        return max_docs_per_bin > 0 and bin_sizes[bin_id] >= max_docs_per_bin

    for pos in sorted_positions:
        length = int(doc_lengths[pos])
        if length > capacity:
            bin_sizes.append(1)
            continue
        if length == 0:
            if bins_sorted:
                _, bin_id = bins_sorted[0]
                bin_sizes[bin_id] += 1
                if capped(bin_id):
                    bins_sorted.pop(0)
            else:
                bin_id = len(bin_sizes)
                bin_sizes.append(1)
                if not capped(bin_id):
                    bisect.insort(bins_sorted, (capacity, bin_id))
            continue
        idx = bisect.bisect_left(bins_sorted, (length,))
        if idx < len(bins_sorted):
            remaining, bin_id = bins_sorted.pop(idx)
            bin_sizes[bin_id] += 1
            remaining -= length
            if remaining > 0 and not capped(bin_id):
                bisect.insort(bins_sorted, (remaining, bin_id))
        else:
            bin_id = len(bin_sizes)
            bin_sizes.append(1)
            remaining = capacity - length
            if remaining > 0 and not capped(bin_id):
                bisect.insort(bins_sorted, (remaining, bin_id))
    return len(bin_sizes)


def pack_dataset(prefix, seq_len, cp, sp, seed, strategy, pack_samples, max_docs_per_bin):
    """Reproduce ApertusSFTDataset._build_indices far enough to count packs."""
    raw = read_sequence_lengths(prefix)
    if raw.size == 0:
        raise SystemExit(f"ERROR: {prefix}.idx holds no documents")
    if (raw <= 0).any():
        raise SystemExit(f"ERROR: {prefix} has empty conversations, which --ap-sft rejects")

    # Megatron treats disabled context/sequence parallelism as size 1.
    cp, sp = max(1, cp), max(1, sp)
    left, right = (2 * cp if cp > 1 else 1), cp * sp
    granularity = left // math.gcd(left, right) * right
    if seq_len % granularity:
        raise SystemExit(
            f"ERROR: seq-len {seq_len} is not divisible by the CP/SP segment "
            f"alignment {granularity} (cp={cp}, sp={sp})"
        )
    retained = np.minimum(raw, seq_len).astype(np.int64)
    packing = (retained + granularity - 1) // granularity * granularity

    order = np.arange(raw.size, dtype=np.int32)
    np.random.RandomState(seed).shuffle(order)

    if not pack_samples:
        packs = int(raw.size)
    elif strategy == "bfd":
        packs = bfd_bin_count(packing, order, seq_len, max_docs_per_bin)
    else:  # greedy: fill in shuffled order, close the bin when the next doc will not fit
        packs, used = 0, None
        for length in packing[order]:
            if used is None or used + int(length) > seq_len:
                packs += 1
                used = int(length)
            else:
                used += int(length)
    return {
        "documents": int(raw.size),
        "packs": packs,
        "truncated": int(np.count_nonzero(raw > seq_len)),
        "padding": int(packs * seq_len - retained.sum()),
        "granularity": granularity,
    }


# --- Compare the packing copy with cached trainer indices ---
def whole_split(split_matrix):
    """True when the training split covers the whole dataset, which is all this tool models.
    A description records None when --train-data-path spoofed the split, or [[0.0, 1.0], ...]
    for --split 100,0,0. Anything else packs a subrange and is skipped."""
    if split_matrix is None:
        return True
    try:
        train = split_matrix[0]
    except (TypeError, IndexError):
        return False
    return train is not None and len(train) == 2 and float(train[0]) == 0.0 \
        and float(train[1]) == 1.0


def check_cached(cache_dir):
    """Compare this implementation against every index a previous job cached."""
    indices = sorted(glob.glob(os.path.join(cache_dir, "*-ApertusSFTDataset-sample_index.npy")))
    if not indices:
        print(f"ERROR: no cached indices under {cache_dir}; nothing was verified")
        return 1
    failures = skipped = 0
    print(f"{'seq':>6} {'cached':>9} {'computed':>9}  {'status':<8} dataset")
    for path in indices:
        cached = len(np.load(path, mmap_mode="r", allow_pickle=False)) - 1
        description = path[: -len("-sample_index.npy")] + "-description.txt"
        try:
            with open(description) as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            skipped += 1
            print(f"{'?':>6} {cached:>9} {'-':>9}  skip     (unreadable description)")
            continue
        seq = meta.get("sequence_length", "?")
        prefix = meta.get("dataset_path")
        reason = None
        if not prefix or not os.path.isfile(str(prefix) + ".idx"):
            reason = f"dataset gone: {prefix}"
        elif "random_seed" not in meta or "sequence_length" not in meta:
            reason = "description is missing random_seed or sequence_length"
        elif not whole_split(meta.get("split_matrix")):
            reason = f"training split is a subrange: {meta.get('split_matrix')}"
        if reason:
            skipped += 1
            print(f"{seq:>6} {cached:>9} {'-':>9}  skip     ({reason})")
            continue
        stats = pack_dataset(
            prefix,
            int(meta["sequence_length"]),
            int(meta.get("context_parallel_size") or 1),
            int(meta.get("sequence_parallel_size") or 1),
            int(meta["random_seed"]),
            str(meta.get("sft_packing_strategy", "bfd")),
            bool(meta.get("sft_pack_samples", True)),
            int(meta.get("max_docs_per_bin_sft", 0)),
        )
        ok = stats["packs"] == cached
        failures += not ok
        print(f"{meta['sequence_length']:>6} {cached:>9,} {stats['packs']:>9,}  "
              f"{'MATCH' if ok else 'MISMATCH':<8} {os.path.basename(str(prefix))}"
              f" ({stats['documents']:,} docs)")
    verified = len(indices) - failures - skipped
    print(f"\n{verified} matched, {skipped} skipped, {failures} mismatched "
          f"of {len(indices)} cached indices")
    if failures:
        print("MISMATCH: the packing copy has drifted from gpt_dataset.py and must be re-synced")
        return 1
    if not verified:
        print("ERROR: nothing was actually verified")
        return 1
    return 0


# --- Parse inputs, count packs, and report the iteration budget ---
def main():
    cache_default = os.environ.get("DATASET_CACHE_DIR") or os.path.join(
        os.environ.get("CACHE_DIR")
        or os.path.join(os.environ.get("SCRATCH", os.path.expanduser("~")),
                        "apertus-2-sft-cache"),
        "dataset",
    )

    # Parse options and handle cached-index verification.
    parser = argparse.ArgumentParser(
        description="Derive SFT train_iters from the dataset index, without running a job. "
                    "Defaults match sft-chonk.sh and sft-kda-9.3b.sh; the 1.5B script "
                    "uses --gbs 64.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", action="append", default=[], metavar="PREFIX",
                        help="dataset prefix without .bin/.idx; repeat for a blend")
    parser.add_argument("--data-root", help="directory to discover shards in, as the launch scripts do")
    parser.add_argument("--data-glob", default="tokens", help="shard glob under --data-root")
    parser.add_argument("--seq-len", type=int, default=8192, help="--seq-length")
    parser.add_argument("--gbs", type=int, default=256, help="--global-batch-size")
    parser.add_argument("--epochs", type=int, default=1, help="--ap-sft-epochs")
    parser.add_argument("--max-docs-per-bin", type=int, default=64, help="--max-docs-per-bin-sft")
    parser.add_argument("--packing-strategy", choices=("bfd", "greedy"), default="bfd",
                        help="--ap-sft-packing-strategy")
    parser.add_argument("--no-pack-samples", action="store_true",
                        help="one document per sample (--ap-sft-pack-samples off)")
    parser.add_argument("--seq-per-rank", type=int, default=8192,
                        help="tokens per rank per micro-batch; CP is derived as seq-len/this, "
                             "as sft-chonk.sh does; pass --cp 1 for the KDA scripts. "
                             "0 disables the derivation.")
    parser.add_argument("--cp", type=int, default=None,
                        help="--context-parallel-size; overrides the seq-per-rank derivation")
    parser.add_argument("--sp", type=int, default=0,
                        help="--sequence-parallel-size, as the run config records it "
                             "(0 when sequence parallelism is off)")
    parser.add_argument("--seed", type=int, default=42,
                        help="--seed; drives the document shuffle, which only affects greedy")
    parser.add_argument("--quiet", action="store_true", help="print train_iters alone")
    parser.add_argument("--check", nargs="?", const=cache_default, metavar="DIR",
                        help="verify this implementation against the indices cached under DIR "
                             f"(default {cache_default}) and exit")
    args = parser.parse_args()

    if args.check:
        if args.data or args.data_root:
            parser.error("--check takes no dataset; it reads the cached indices")
        return check_cached(args.check)

    # Resolve dataset prefixes and validate packing settings.
    prefixes = list(args.data)
    if args.data_root:
        found = sorted(
            path[: -len(".bin")]
            for path in glob.glob(os.path.join(args.data_root, args.data_glob + ".bin"))
        )
        if not found:
            parser.error(f"no {args.data_glob}.bin under {args.data_root}")
        prefixes.extend(found)
    if not prefixes:
        parser.error("--data or --data-root is required (or use --check)")
    for name, value in (("--seq-len", args.seq_len), ("--gbs", args.gbs),
                        ("--epochs", args.epochs)):
        if value < 1:
            parser.error(f"{name} must be positive")
    for name, value in (("--max-docs-per-bin", args.max_docs_per_bin), ("--sp", args.sp),
                        ("--seq-per-rank", args.seq_per_rank)):
        if value < 0:
            parser.error(f"{name} must be nonnegative")
    # Derive CP like the launch script; CP affects packing-length alignment.
    if args.cp is None:
        args.cp = max(1, args.seq_len // args.seq_per_rank) if args.seq_per_rank else 1
    elif args.cp < 1:
        parser.error("--cp must be positive")

    # Count packs and derive the exact training iteration budget.
    # Each prefix is packed independently; an exhaustive blend sums their pack counts.
    per_dataset = [
        (prefix, pack_dataset(prefix, args.seq_len, args.cp, args.sp, args.seed,
                              args.packing_strategy, not args.no_pack_samples,
                              args.max_docs_per_bin))
        for prefix in prefixes
    ]
    stats = {
        key: sum(entry[key] for _, entry in per_dataset)
        for key in ("documents", "packs", "truncated", "padding")
    }
    stats["granularity"] = per_dataset[0][1]["granularity"]
    physical = stats["packs"] * args.seq_len
    stats["utilization"] = (
        100.0 * (physical - stats["padding"]) / physical if physical else 0.0
    )
    iters_per_epoch = -(-stats["packs"] // args.gbs)   # Integer ceil avoids float rounding.
    train_iters = args.epochs * iters_per_epoch

    # Print the detailed report or the machine-readable iteration total.
    if args.quiet:
        print(train_iters)
        return 0
    if len(per_dataset) == 1:
        print(f"dataset       {per_dataset[0][0]}")
    else:
        print(f"datasets      {len(per_dataset)} prefixes, packed independently and blended:")
        for prefix, entry in per_dataset:
            print(f"              {entry['packs']:>10,} packs  {entry['documents']:>9,} docs  "
                  f"{os.path.basename(prefix)}")
    print(f"              {stats['documents']:,} documents, {stats['truncated']:,} truncated "
          f"at seq-len {args.seq_len}")
    if args.no_pack_samples:
        print("packing       off: one document per sample")
    else:
        print(f"packing       {args.packing_strategy}, max {args.max_docs_per_bin} docs/bin, "
              f"segment alignment {stats['granularity']} (cp={args.cp}, sp={args.sp})")
    print(f"              {stats['packs']:,} packs/epoch, {stats['utilization']:.2f}% utilization, "
          f"{stats['padding']:,} padding tokens")
    print(f"schedule      GBS {args.gbs} -> {iters_per_epoch:,} iterations/epoch"
          f"  ({args.gbs * iters_per_epoch - stats['packs']:,} padded samples in the last batch)")
    print(f"TOTAL_ITERS   {train_iters:,}   ({args.epochs} epochs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
