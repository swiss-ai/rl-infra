#!/bin/bash
# Puts the knowledge expert's judge, Qwen3.8-27B at revision 1d4bf0f in bf16 (the factuality eval harness's judge),
# into the store at the path experts/knowledge/base.yaml names (env.judge_pool.generation.model_name). Once per
# cluster; safe to re-run (files already complete are skipped). It copies about 55 GB, so run it in a job:
#
#   sbatch -A infra01 -p debug -t 01:30:00 -o stage_judge-%j.out --wrap "bash experts/knowledge/scripts/stage_judge.sh"
#
# Source: a Hugging Face cache that already holds the revision (HF_HUB_CACHE, default ${SCRATCH}/hf_home/hub), else
# a download from huggingface.co. DEST replaces the store path; DRY_RUN=1 shows what it would do.
set -euo pipefail

REPO=Qwen/Qwen3.8-27B
REV=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
DEST="${DEST:-/capstor/store/cscs/swissai/infra01/datasets/factuality-expert/models/Qwen3.8-27B-${REV:0:7}}"
SNAP="${HF_HUB_CACHE:-${SCRATCH:?set SCRATCH}/hf_home/hub}/models--Qwen--Qwen3.8-27B/snapshots/${REV}"

if [[ -f "${SNAP}/config.json" ]]; then
    echo "== copying ${SNAP} -> ${DEST}"
    [[ "${DRY_RUN:-0}" == 1 ]] && exit 0
    mkdir -p "${DEST}"
    # The cache's files are links into its blobs: copy what they point to.
    cp -rLu "${SNAP}/." "${DEST}/"
else
    echo "== downloading ${REPO}@${REV} -> ${DEST}"
    [[ "${DRY_RUN:-0}" == 1 ]] && exit 0
    mkdir -p "${DEST}"
    curl -fsS "https://huggingface.co/api/models/${REPO}/revision/${REV}?blobs=true" | python3 -c '
import json, sys
for s in json.load(sys.stdin)["siblings"]:
    print(s["rfilename"], s.get("size") or 0)
' | REPO="${REPO}" REV="${REV}" DEST="${DEST}" xargs -n 2 -P "${JOBS:-4}" bash -c '
        file=$1 size=$2
        if [[ -s "${DEST}/${file}" && "$(stat -c %s "${DEST}/${file}")" == "${size}" ]]; then exit 0; fi
        echo "== ${file}"
        curl -fsSL --retry 5 --create-dirs -C - -o "${DEST}/${file}" "https://huggingface.co/${REPO}/resolve/${REV}/${file}"
    ' _
fi
echo "${REPO}@${REV}" > "${DEST}/REVISION"

# Every shard the index names is there and readable.
n_index=$(python3 -c "import json,sys; print(len(set(json.load(open(sys.argv[1]))['weight_map'].values())))" \
    "${DEST}/model.safetensors.index.json")
n=$(find "${DEST}/" -maxdepth 1 -name '*.safetensors' | wc -l)
[[ "${n}" == "${n_index}" ]] || { echo "ERROR: ${DEST}: ${n} of ${n_index} shards" >&2; exit 1; }
for f in "${DEST}"/*.safetensors; do head -c 1 "${f}" > /dev/null; done
echo "== judge ready: ${DEST} (${n} shards, $(du -sh "${DEST}" | cut -f1))"
