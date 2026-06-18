#!/bin/bash
# Gather the 5 trained guiding policies into one dir as 0.pkl..4.pkl, then
# launch stage-2 grouped-KL meta distillation on gpu14 (env-fixed, num_envs=128).
set -eu
PROJ=/bigdata/jlilab/lgong024/proj/human-following-jax/training
CONDA=/bigdata/jlilab/lgong024/.conda/envs/hf_jax
GDIR=$PROJ/runs/guiding_set
mkdir -p $GDIR
for i in 0 1 2 3 4; do
  P=$(ls -t $PROJ/runs/guiding30_p$i/*/params.pkl 2>/dev/null | head -1)
  if [ -z "$P" ]; then echo "MISSING guiding p$i"; exit 1; fi
  cp "$P" "$GDIR/$i.pkl"
  echo "gathered p$i <- $P"
done
echo "=== launching stage-2 grouped-KL meta on gpu14 ==="
setsid nohup srun --account=raise --partition=raise --nodelist=gpu14 \
    --nodes=1 --ntasks=1 --gres=gpu:1 -c 8 -t 12:00:00 \
    bash -lc "
source \$(conda info --base)/etc/profile.d/conda.sh
conda activate $CONDA
cd $PROJ
PYTHONUNBUFFERED=1 python -u scripts/train.py --stage 2 \
    --guiding-policies-dir $GDIR --kl-weight 0.01 \
    --num-envs 128 --total-timesteps 30000000 --human-num 30 \
    --n-rays 360 --max-human-num 45 --n-boxes 6 --max-steps 200 --seed 215 \
    --potential-reward-weight 0.0 --output runs/meta_faithful --wandb-mode offline
" > $PROJ/runs/meta_faithful.log 2>&1 < /dev/null &
echo "META_LAUNCHED pid=$!"
