#!/usr/bin/env bash
# Bayes-PFL zero-shot protocol = the authors' test.sh (same arguments): MVTec AD with VisA-trained weights, VisA with MVTec-trained weights.
# usage: GPU=0 PY=python CODE=code DATA=data OUT=reproduction/results DATASETS="mvtec visa" SEEDS="333 1 2 3 4" bash reproduction/scripts/run_reproduction.sh
# SMOKE=1: MVTec AD with the authors' seed only.
set -u
GPU=${GPU:-0}; PY=${PY:-python}; CODE=${CODE:-code}; DATA=${DATA:-data}; OUT=${OUT:-reproduction/results}
DATASETS=${DATASETS:-"mvtec visa"}; SEEDS=${SEEDS:-"333 1 2 3 4"}
[ "${SMOKE:-0}" = 1 ] && { DATASETS=mvtec; SEEDS=333; }
mkdir -p "$OUT/logs"; CODE=$(cd "$CODE" && pwd); DATA=$(cd "$DATA" && pwd); OUT=$(cd "$OUT" && pwd)
for s in $SEEDS; do for ds in $DATASETS; do
  [ "$ds" = mvtec ] && w=train_visa || w=train_mvtec
  d="$OUT/logs/$ds/seed$s"
  if grep -q "PRO mean" "$d/log.txt" 2>/dev/null; then echo "skip $ds $s"; continue; fi
  set -- --dataset "$ds" --data_path "$DATA" --checkpoint_path "./bayes_weight/$w.pth" --save_path "$d" --pretrained_path ./pretrained_weight/ViT-L-14-336px.pt \
    --prompt_context_len 5 --prompt_num 3 --prompt_state_len 5 --device_id "$GPU" --features_list 6 12 18 24 --pretrained openai --image_size 518 \
    --seed "$s" --config_path ./open_clip_local/model_configs/ViT-L-14-336.json --model ViT-L-14-336 --sample_num 10 --num_flows 10
  printf 'bayespfl\t%s\t%s\tpython reproduction/run_bayespfl.py --code code -- %s\n' "$ds" "$s" "$*" >> "$OUT/commands.tsv"
  "$PY" reproduction/run_bayespfl.py --code "$CODE" -- "$@" > "$OUT/raw_${ds}_$s.out" 2>&1 || echo "FAILED $ds $s"
done; done
echo ALL_DONE
