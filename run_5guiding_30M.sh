#!/bin/bash
# Faithful 30M (7812 updates) guiding policies, one per discrete preference.
# pref 0-3 → the 4 A100s (gpu07 hold 24388518, one process per GPU via CVD).
# pref 4   → 1 Blackwell GPU (gpu14, raise).
set -u
PROJ=/bigdata/jlilab/lgong024/proj/human-following-jax/training
CONDA=/bigdata/jlilab/lgong024/.conda/envs/hf_jax
COMMON="--stage 1 --num-envs 128 --total-timesteps 30000000 --human-num 40 \
--n-rays 360 --max-human-num 45 --n-boxes 6 --max-steps 200 --seed 215 \
--potential-reward-weight 1.0 --wandb-mode offline"

# ---- 4 guiding on the 4 A100s (one --overlap srun, 4 bg procs pinned by CVD) ----
setsid nohup srun --jobid=24388518 --overlap --gres=gpu:4 -c 16 bash -lc "
source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $CONDA
cd $PROJ
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=\$g PYTHONUNBUFFERED=1 python -u scripts/train.py \
    $COMMON --fixed-preference \$g --output runs/guiding30_p\$g \
    > runs/guiding30_p\$g.log 2>&1 &
done
wait
" > $PROJ/runs/guiding30_a100.log 2>&1 < /dev/null &
echo "A100 4-guiding (pref 0-3) launched"

# ---- 5th guiding on Blackwell ----
setsid nohup srun --account=raise --partition=raise --nodelist=gpu14 \
    --nodes=1 --ntasks=1 --gres=gpu:1 -c 8 -t 12:00:00 bash -lc "
source \$(conda info --base)/etc/profile.d/conda.sh; conda activate $CONDA
cd $PROJ
PYTHONUNBUFFERED=1 python -u scripts/train.py $COMMON --fixed-preference 4 \
    --output runs/guiding30_p4 --wandb-mode offline
" > $PROJ/runs/guiding30_p4.log 2>&1 < /dev/null &
echo "Blackwell guiding (pref 4) launched"
echo "ALL_5_30M_GUIDING_LAUNCHED"
