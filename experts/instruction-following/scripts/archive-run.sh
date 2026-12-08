#!/usr/bin/env bash
# Archive a finished training run, including DEBUG/failure logs, on the xfer partition.
# bash experts/instruction-following/scripts/archive-run.sh RUN_DIR --after-job JOB_ID [--checkpoints DIR] [--dry-run]
set -euo pipefail

stage_user="$(id -un)"
scratch_root="/iopsstor/scratch/cscs/$stage_user/ifgym/runs"
store_root="/capstor/store/cscs/swissai/infra01/users/$stage_user/ifgym/runs"
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { echo "Usage: bash $0 RUN_DIR --after-job JOB_ID [--checkpoints DIR] [--dry-run]"; }

check_checkpoints() {
    checkpoint_dir="$(realpath -m -- "$1")"
    case "$checkpoint_dir/" in
        "/capstor/scratch/cscs/$stage_user/ifgym/checkpoints/"?*/|"$scratch_root/"?*/) ;;
        *) die "checkpoints must be in your IF-Gym scratch checkpoint/run directories" ;;
    esac
}

copy_verified() {
    local source="$1" destination="$2" differences
    shift 2
    rsync -aH --no-owner --no-group --partial-dir=.rsync-partial --delay-updates --info=stats2 "$@" -- "$source/" "$destination/"
    differences="$(rsync -aH --no-owner --no-group --checksum --dry-run --itemize-changes "$@" -- "$source/" "$destination/")"
    [[ -z "$differences" ]] || { printf '%s\n' "$differences" >&2; die "checksum verification found differences; rerun the archive"; }
}

check_paths() {
    source_dir="$(realpath -e -- "$1")"
    destination_dir="$(realpath -m -- "$2")"
    [[ -d "$source_dir" ]] || die "run directory is missing"
    case "$source_dir/" in "$scratch_root/"?*/) ;; *) die "run must be below $scratch_root" ;; esac
    case "$destination_dir/" in "$store_root/"?*/) ;; *) die "archive must be below your personal Store runs directory" ;; esac
    [[ "$(basename "$source_dir")" == "$(basename "$destination_dir")" ]] || die "run and archive names must match"
}

if [[ "${1:-}" == --worker ]]; then
    [[ $# == 3 || $# == 4 ]] || die "worker expects source, destination, and optional checkpoint directory"
    [[ "${SLURM_JOB_PARTITION:-}" == xfer ]] || die "copy worker must run on the xfer partition"
    check_paths "$2" "$3"
    checkpoint_dir=''
    [[ $# != 4 ]] || check_checkpoints "$4"
    if [[ -e "$destination_dir" ]]; then
        [[ -f "$destination_dir/.archive-source" ]] || die "existing destination is not a managed run archive"
        [[ "$(cat "$destination_dir/.archive-source")" == "$source_dir" ]] || die "archive belongs to another source"
    else
        mkdir -p "$store_root"
        mkdir "$destination_dir"
        printf '%s\n' "$source_dir" > "$destination_dir/.archive-source"
    fi
    exec 9>"$destination_dir/.archive.lock"
    flock -n 9 || die "another archive job is copying this run"
    rm -f "$destination_dir/ARCHIVE_COMPLETE.txt"
    copy_options=()
    [[ -z "$checkpoint_dir" ]] || copy_options+=(--exclude=/checkpoints)
    copy_verified "$source_dir" "$destination_dir" "${copy_options[@]}"
    checkpoint_status=not-requested
    if [[ -n "$checkpoint_dir" ]]; then
        checkpoint_status=not-created
        if [[ -d "$checkpoint_dir" ]]; then
            [[ ! -L "$destination_dir/checkpoints" ]] || die "archive checkpoint destination must not be a symlink"
            mkdir -p "$destination_dir/checkpoints"
            copy_verified "$checkpoint_dir" "$destination_dir/checkpoints"
            checkpoint_status=verified
        else
            echo "No checkpoint directory was created; preserving the run's logs and other outputs."
        fi
    fi
    printf 'source=%s\nverified_utc=%s\ntransfer_job=%s\ncheckpoint_source=%s\ncheckpoint_status=%s\n' "$source_dir" "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$checkpoint_dir" "$checkpoint_status" > "$destination_dir/ARCHIVE_COMPLETE.txt"
    echo "Verified archive: $destination_dir"
    exit 0
fi

[[ "${1:-}" != --help ]] || { usage; exit 0; }
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
source_dir="$1"; shift
after_job=''; checkpoint_dir=''; dry_run=0
while (($#)); do
    case "$1" in
        --after-job) [[ $# -ge 2 ]] || die "--after-job needs a job ID"; after_job="$2"; shift 2 ;;
        --checkpoints) [[ $# -ge 2 ]] || die "--checkpoints needs a directory"; check_checkpoints "$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ "$after_job" =~ ^[0-9]+$ ]] || die "--after-job requires a numeric Slurm job ID"
check_paths "$source_dir" "$store_root/$(basename "$source_dir")"
log_root="/iopsstor/scratch/cscs/$stage_user/ifgym/transfer-logs"
archive_cmd=(sbatch --account=infra01 --partition=xfer --qos=normal --nodes=1 --ntasks=1 --time=1-00:00:00 "--dependency=afterany:$after_job" --job-name=ifgym-archive-run "--output=$log_root/%j-archive.out" "$(realpath -e -- "$0")" --worker "$source_dir" "$destination_dir")
[[ -z "$checkpoint_dir" ]] || archive_cmd+=("$checkpoint_dir")
if ((dry_run)); then printf '%q ' "${archive_cmd[@]}"; printf '\n'; exit 0; fi
mkdir -p "$log_root"
unset SLURM_MEM_PER_CPU
"${archive_cmd[@]}"
