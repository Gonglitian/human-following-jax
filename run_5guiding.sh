#!/bin/bash
# Launch 5 faithful guiding policies (one per discrete preference 0..4) in
# parallel on the idle gpu14 Blackwell node. Each is a stage-1 PPO run pinned
# to one quantized preference distance, on the env-fixed code, num_envs=128
# (faithful update count). Outputs runs/guiding_p{i}/.../params.pkl.
set -u
PROJ=/bigdata/jlilab/lgong024/proj/human-following-jax/training
CONDA=/bigdata/jlilab/lgong024/.conda/envs/hf_jax
for i in 0 1 2 3 4; do
  setsid nohup srun --account=raise --partition=raise --nodelist=gpu14 \
      --nodes=1 --ntasks=1 --gres=gpu:1 -c 8 -t 12:00:00 \
      bash -lc "
source \$(conda info --base)/etc/profile.d/conda.sh
conda activate $CONDA
cd $PROJ
PYTHONUNBUFFERED=1 python -u scripts/train.py --stage 1 --fixed-preference $i \
    --num-envs 128 --total-timesteps 15000000 --human-num 40 \
    --n-rays 360 --max-human-num 45 --n-boxes 6 --max-steps 200 --seed 215 \
    --potential-reward-weight 1.0 --output runs/guiding_p$i --wandb-mode offline
" > $PROJ/runs/guiding_p$i.log 2>&1 < /dev/null &
  echo "launched guiding pref=$i (srun bg)"
  sleep 2
done
echo "ALL_5_GUIDING_LAUNCHED"
