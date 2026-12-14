#!/bin/bash
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --no-requeue
# The export job of export_kda.sh (what and why there): resolve the iteration, run hfconverter's Stage 2 in this
# allocation, then write the RL-source config.json and README.md.
set -euo pipefail
for v in SRC OUT REPO HF_ENV TOKENIZER_DIR; do [ -n "${!v:-}" ] || { echo "ERROR: $v is not set (submit with export_kda.sh)"; exit 1; }; done
if [ -f "$SRC/common.pt" ]; then
    ITER_DIR=$SRC
else
    [ -f "$SRC/latest_checkpointed_iteration.txt" ] || { echo "ERROR: $SRC has neither common.pt nor a tracker file"; exit 1; }
    it=$(tr -d '[:space:]' < "$SRC/latest_checkpointed_iteration.txt")
    # hfconverter's provenance check takes only an iter_<N> folder (links resolved), and ema.sbatch writes one.
    [ "$it" != release ] || { echo "ERROR: $SRC is a release checkpoint; rename release/ to iter_<N> (the source's iteration) and write N to the tracker"; exit 1; }
    ITER_DIR=$SRC/iter_$(printf %07d "$it")
fi
[ -f "$ITER_DIR/common.pt" ] || { echo "ERROR: $ITER_DIR has no common.pt"; exit 1; }
echo "START $(date): export $ITER_DIR -> $OUT (hfconverter $(git -C "$REPO" rev-parse --short HEAD))"
mkdir -p "$OUT"
TD_ITER_DIR=$ITER_DIR HF_OUT_DIR=$OUT bash "$REPO/cluster/stage2_export.sbatch"
# RL-source layout (as models/SFT/minichonk-5b-sft-iter4440): stage_model.sh inserts the auto_map entries after
# `    "AutoConfig": ...` in a 2-space-indented file, so the file is rewritten with that indentation.
srun --ntasks=1 --environment="$HF_ENV" python3 - "$OUT" "$ITER_DIR" "${SLURM_JOB_ID}" <<'PYEOF'
import json, os, sys
out, src, job = sys.argv[1:4]
path = os.path.join(out, "config.json")
config = json.load(open(path))
config["auto_map"] = {"AutoConfig": "configuration_apertus2.Apertus2Config"}
if config.get("moe_router_enable_expert_bias") is False:
    del config["moe_router_enable_expert_bias"]
with open(path + ".tmp", "w") as f:
    json.dump(config, f, indent=2)
    f.write("\n")
os.replace(path + ".tmp", path)
info = json.load(open(os.path.join(out, "conversion_info.json")))
with open(os.path.join(out, "README.md"), "w") as f:
    f.write(f"Hugging Face export of {src} for RL (rl-infra shared/sft-checkpoint/export_kda.sh, job {job}).\n\n"
            f"- Exporter: hfconverter {info.get('converter_commit', info.get('git_commit', '?'))}; tokenizer: "
            f"{os.environ.get('TOKENIZER_DIR')}.\n"
            "- config.json: without moe_router_enable_expert_bias (false = absent) and with auto_map AutoConfig only;\n"
            "  rl-infra's model staging adds the modeling code and auto_map.\n")
print("RL-source config written:", path)
PYEOF
echo "END $(date): $OUT"
