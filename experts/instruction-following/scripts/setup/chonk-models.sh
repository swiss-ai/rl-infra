#!/usr/bin/env bash
# Versioned SFT inputs and small user-owned loading overlays. No filesystem probes.
ifgym_chonk_export_path() {
    case "$1:$2" in
        kisti:chonk-v1) printf '%s\n' /appsdata/hanint06/chonk-lc-16k-v0.1-ep1-iter_0019374 ;;
        kisti:chonk-v2) printf '%s\n' /appsdata/hanint05/hf-exports/bridge/chonk-lc-16k-v0.2-iter_0018315 ;;
        clariden:chonk-v1) printf '%s\n' /capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-16k-v0.1-ep1-iter_0019374 ;;
        clariden:chonk-v2) printf '%s\n' /capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-16k-v0.2-iter_0018315 ;;
        clariden:chonk-v3) printf '%s\n' /capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-131k-v0.3-iter_0017903 ;;
        kisti:chonk-v3)
            [[ -n "${KISTI_CHONK_SOURCE:-}" ]] || {
                echo "KISTI Chonk v3 requires an explicit KISTI_CHONK_SOURCE or staged model path" >&2; return 2;
            }
            printf '%s\n' "${KISTI_CHONK_SOURCE}" ;;
        *) echo "Unknown cluster/Chonk version: $1 $2" >&2; return 2 ;;
    esac
}
ifgym_chonk_overlay_path() {
    local source
    source="$(ifgym_chonk_export_path kisti "$1")" || return
    printf '%s/models/%s-ifgym\n' "${KISTI_SCRATCH:-/scratch/${USER}}" "${source##*/}"
}
