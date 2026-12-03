#!/bin/bash
# Detector anatomy dump (src/anatomy.py, docs/preregistration_detector_anatomy.md) for one robot pair.
# Args: <task> <grounded_result_name> <stock_result_name>
TASK=$1; G=$2; S=$3
echo "host $(hostname)  start $(date)"
tar -xzf code.tar.gz
export PYTHONPATH=$PWD
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} LP_NUM_THREADS=${LP_NUM_THREADS:-2}
mkdir -p g s old an
tar -xzf "$G.tar.gz" -C g
tar -xzf "$S.tar.gz" -C s
tar -xzf "real_$G.tar.gz" -C old
status=0
for pair in "grounded g" "stock s"; do
  set -- $pair
  CK=""; [ -f "$2/run/checkpoint.pt" ] && CK="--train_ckpt $2/run/checkpoint.pt"
  python -m src.anatomy --task "$TASK" --model "$2/run/final_model.pt" --run "$1" \
      --episodes_file "old/preflight/episodes_$1.pt" $CK --out "an/$1" || status=$?
done
tar -czf anatomy.tar.gz an
echo "done $(date)  exit status $status"
exit $status
