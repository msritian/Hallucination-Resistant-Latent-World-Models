#!/bin/bash
# E3 stochastic-world audit (src/stochastic.py) for one robot and one noise level.
# Args: <task> <model_result_name> <sigma> [extra args for src.stochastic]
TASK=$1; G=$2; SIG=$3; shift 3
echo "host $(hostname)  start $(date)"
tar -xzf code.tar.gz
export PYTHONPATH=$PWD
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} LP_NUM_THREADS=${LP_NUM_THREADS:-2}
mkdir -p g st
tar -xzf "$G.tar.gz" -C g run/final_model.pt
python -m src.stochastic --task "$TASK" --model g/run/final_model.pt --sigma "$SIG" --out st "$@"
status=$?
tar -czf stoch.tar.gz st
echo "done $(date)  exit status $status"
exit $status
