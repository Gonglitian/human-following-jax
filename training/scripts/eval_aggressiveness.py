#!/usr/bin/env python3
"""Train-free aggressiveness knob via OGM inflation — evaluate a FROZEN meta policy.

Idea (the "fogged goggles"): dilate the occupied cells of ``local_ogm`` by ``c``
cells *before feeding the frozen policy*, so the policy PERCEIVES bigger static
obstacles and steers wider — with NO retraining and WITHOUT changing the true
environment. We then measure the REAL static-obstacle clearance (``min_obs_dist``
comes from the true env), collision safety (OCR/HCR), and following quality, and
sweep ``c`` to see whether clearance rises monotonically while safety holds.

Usage (on tasl-labserver, in the hf_jax uv venv):
    python scripts/eval_aggressiveness.py \
        --params ckpts_local/ckpts/meta_faithful/20260527_021040/params.pkl \
        --inflate 0 1 2 3 --n-episodes 128 --seeds 3
    # CRL+ACI flagship: add --aci-input and point --params at crl_pipeline/meta
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy

DISCOMFORT_OBS = 0.50   # env discomfort_dist_obstacle (m) — "intrusion" if closer
RES = 0.2               # OGM cell size (m); inflation of c cells = c*RES metres


def dilate_ogm(ogm, c):
    """Binary dilation of occupied (==1) cells by ``c`` cells (Chebyshev / square
    structuring element) over the last two (H, W) dims. ``ogm`` is int8 {0,1} of
    shape (..., H, W). ``c`` is a static python int. Returns int8, same shape.
    Applied ONLY to the policy's observation — the true env is untouched."""
    if c <= 0:
        return ogm
    x = ogm.astype(jnp.float32)
    k = 2 * c + 1
    win = (1,) * (x.ndim - 2) + (k, k)
    strides = (1,) * x.ndim
    x = lax.reduce_window(x, -jnp.inf, lax.max, win, strides, 'SAME')
    return (x > 0.5).astype(jnp.int8)


def run_c(model, params, env_cfg, lcfg, ocfg, hcfg, c,
          n_episodes, max_steps, seed):
    """Roll out n_episodes with the frozen policy while inflating its OGM by c."""
    @jax.jit
    def reset_v(keys):
        return jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
            keys, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def step_v(state, keys, actions):
        return jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(
            keys, state, actions, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def act(params, obs):
        _v, mean, _log_std = model.apply(params, obs)
        return mean            # deterministic

    def inflate(obs):
        return {**obs, 'local_ogm': dilate_ogm(obs['local_ogm'], c)}

    keys = jax.random.split(jax.random.PRNGKey(seed), n_episodes)
    state, obs = reset_v(keys)
    buf = {k: [] for k in ('min_obs', 'box_col', 'hum_col',
                           'target_dist', 'desired_dist', 'done')}
    key = jax.random.PRNGKey(seed + 1)
    for _t in range(max_steps):
        key, k_env = jax.random.split(key)
        action = act(params, inflate(obs))          # policy sees inflated OGM
        env_keys = jax.random.split(k_env, n_episodes)
        state, obs, _rew, done, info = step_v(state, env_keys, action)
        buf['min_obs'].append(np.array(info['min_obs_dist']))
        buf['box_col'].append(np.array(info['box_collision']))
        buf['hum_col'].append(np.array(info['human_collision']))
        buf['target_dist'].append(np.array(info['target_dist']))
        buf['desired_dist'].append(np.array(info['desired_dist']))
        buf['done'].append(np.array(done))

    A = {k: np.stack(v, 0) for k, v in buf.items()}     # each (T, N)
    dones = A['done']
    first_done = np.argmax(dones, 0)
    ep_len = np.where(dones.any(0), first_done + 1, max_steps)

    cm, cl, intr, ferr, td, ocr, hcr = ([] for _ in range(7))
    for n in range(n_episodes):
        L = int(ep_len[n])
        mo = A['min_obs'][:L, n]
        cm.append(mo.mean()); cl.append(mo.min())
        intr.append(np.mean(mo < DISCOMFORT_OBS))
        ferr.append(np.mean(np.abs(A['target_dist'][:L, n] - A['desired_dist'][:L, n])))
        td.append(A['target_dist'][:L, n].mean())
        ocr.append(float(A['box_col'][:L, n].any()))
        hcr.append(float(A['hum_col'][:L, n].any()))
    return dict(clearance=float(np.mean(cm)), closest=float(np.mean(cl)),
                intrusion=float(np.mean(intr)), follow_err=float(np.mean(ferr)),
                target_dist=float(np.mean(td)), OCR=float(np.mean(ocr)),
                HCR=float(np.mean(hcr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--aci-input', action='store_true', default=False)
    ap.add_argument('--n-episodes', type=int, default=128)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--human-num', type=int, default=30)
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--pref-index', type=int, default=2,
                    help='fixed following-distance preference (0..4); held constant so '
                         'only obstacle clearance varies')
    ap.add_argument('--inflate', type=int, nargs='+', default=[0, 1, 2, 3],
                    help='OGM dilation radii in cells (c*0.2 m)')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=str, default='outputs/aggr_sweep.json')
    args = ap.parse_args()

    lcfg = LidarConfig(); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num,
                         aci_input=args.aci_input)
    with open(args.params, 'rb') as f:
        params = pickle.load(f)
    print(f'[aggr] {args.params}\n[aggr] aci_input={args.aci_input} pref={args.pref_index} '
          f'inflate={args.inflate} n_ep={args.n_episodes} seeds={args.seeds}', flush=True)
    print(f'[aggr] {"c":>3} {"infl_m":>6} | {"clearance":>9} {"closest":>8} {"intrusion":>9} '
          f'| {"OCR":>5} {"HCR":>5} | {"follow_err":>10} {"tgt_dist":>8}', flush=True)

    rows = {}
    t0 = time.perf_counter()
    for c in args.inflate:
        accs = []
        for s in range(args.seeds):
            env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                                n_boxes=args.n_boxes, max_steps=args.max_steps,
                                fixed_pref_index=args.pref_index, aci_input=args.aci_input)
            accs.append(run_c(model, params, env_cfg, lcfg, ocfg, hcfg, c,
                              args.n_episodes, args.max_steps, seed=args.seed + 1000 * s))
        agg = {k: float(np.mean([a[k] for a in accs])) for k in accs[0]}
        rows[str(c)] = agg
        print(f'[aggr] {c:>3} {c*RES:>6.1f} | {agg["clearance"]:>9.3f} {agg["closest"]:>8.3f} '
              f'{agg["intrusion"]:>9.3f} | {agg["OCR"]:>5.3f} {agg["HCR"]:>5.3f} | '
              f'{agg["follow_err"]:>10.3f} {agg["target_dist"]:>8.3f}', flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(rows, open(args.out, 'w'), indent=2)
    print(f'[aggr] done in {time.perf_counter()-t0:.1f}s → {args.out}', flush=True)


if __name__ == '__main__':
    main()
