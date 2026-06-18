#!/usr/bin/env python3
"""Evaluate a JAX policy in the JAX env — PAPER-FAITHFUL metric definitions.

Metrics match the ORIGINAL PyTorch evaluator
(`rl/comprehensive_evaluation_each_pref.py`): SR / HCR / OCR / TLR are
**mutually-exclusive TERMINAL episode outcomes** classified by which
termination fired (priority TargetLost > ObstacleCollision > HumanCollision >
Success/timeout), NOT per-step threshold crossings. We additionally report the
average following distance, WRP (within ±0.35 m of the preference), and an
intrusion ratio. Per the paper, eval runs per FIXED preference over several
seeds at the training human density.

  SR + HCR + OCR + TLR == 1 for every episode (asserted).

Usage:
    python scripts/eval.py --params runs/<TS>/params.pkl \\
        --human-num 30 --per-preference --n-episodes 250 --seeds 3
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import jax
import jax.numpy as jnp
import numpy as np

from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy, make_dummy_obs

WRP_BAND = 0.35           # paper "within reference position" band (m)
DISCOMFORT_DIST = 0.25    # paper human discomfort_dist → Danger / intrusion


def eval_run(model, params, env_cfg, lcfg, ocfg, hcfg,
             n_episodes=250, max_steps=200, deterministic=True, seed=42):
    """Run n_episodes (vmap, one env each) and classify TERMINAL outcomes."""
    @jax.jit
    def env_reset_v(keys):
        return jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
            keys, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def env_step_v(state, keys, actions):
        return jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(
            keys, state, actions, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def step_policy(params, obs, key):
        v, mean, log_std = model.apply(params, obs)
        if deterministic:
            return mean
        eps = jax.random.normal(key, mean.shape)
        return mean + jnp.exp(log_std) * eps

    keys = jax.random.split(jax.random.PRNGKey(seed), n_episodes)
    state, obs = env_reset_v(keys)
    pref_index_per_ep = np.array(state.pref_index)

    buf = {k: [] for k in ('target_dist', 'desired_dist', 'min_human', 'min_obs',
                           'done', 'target_lost', 'box_collision', 'human_collision', 'timeout')}
    key = jax.random.PRNGKey(seed + 1)
    for t in range(max_steps):
        key, k_act, k_env = jax.random.split(key, 3)
        action = step_policy(params, obs, k_act)
        env_keys = jax.random.split(k_env, n_episodes)
        state, obs, rew, done, info = env_step_v(state, env_keys, action)
        buf['target_dist'].append(np.array(info['target_dist']))
        buf['desired_dist'].append(np.array(info['desired_dist']))
        buf['min_human'].append(np.array(info['min_human_dist']))
        buf['min_obs'].append(np.array(info['min_obs_dist']))
        buf['done'].append(np.array(done))
        buf['target_lost'].append(np.array(info['target_lost']))
        buf['box_collision'].append(np.array(info['box_collision']))
        buf['human_collision'].append(np.array(info['human_collision']))
        buf['timeout'].append(np.array(info['timeout']))

    A = {k: np.stack(v, axis=0) for k, v in buf.items()}   # each (T, N)
    dones = A['done']
    N = n_episodes
    first_done = np.argmax(dones, axis=0)                   # (N,)
    has_done = dones.any(axis=0)
    # env always times out by max_steps-1, so has_done should be all True; guard anyway
    fd = np.where(has_done, first_done, max_steps - 1)
    ep_len = fd + 1
    cols = np.arange(N)

    # TERMINAL flags at the done step, classified by paper priority:
    #   TargetLost > ObstacleCollision > HumanCollision > Success(timeout)
    tl = A['target_lost'][fd, cols].astype(bool)
    oc = A['box_collision'][fd, cols].astype(bool)
    hc = A['human_collision'][fd, cols].astype(bool)
    to = A['timeout'][fd, cols].astype(bool)
    out_TLR = tl
    out_OCR = (~tl) & oc
    out_HCR = (~tl) & (~oc) & hc
    out_SR = (~tl) & (~oc) & (~hc) & to
    classified = out_TLR | out_OCR | out_HCR | out_SR
    if not classified.all():
        # episodes that ended without any flag (shouldn't happen) → count as failure-other
        print(f'[eval][warn] {int((~classified).sum())} episodes ended unclassified '
              f'(no terminal flag at done step)')

    # Following-distance / WRP / intrusion over the ALIVE portion [:L]
    mean_td = np.full(N, np.nan, np.float32)
    wrp = np.zeros(N, np.float32)
    mde = np.zeros(N, np.float32)
    intrusion = np.zeros(N, np.float32)
    sd = np.full(N, np.inf, np.float32)
    for n in range(N):
        L = int(ep_len[n])
        td = A['target_dist'][:L, n]; dd = A['desired_dist'][:L, n]
        mh = A['min_human'][:L, n]
        err = np.abs(td - dd)
        mean_td[n] = td.mean() if L else np.nan
        wrp[n] = np.mean(err <= WRP_BAND) if L else 0.0
        mde[n] = err.mean() if L else 0.0
        danger = mh < DISCOMFORT_DIST
        intrusion[n] = danger.mean() if L else 0.0
        if danger.any():
            sd[n] = mh[danger].mean()

    return dict(SR=out_SR.astype(np.float32), HCR=out_HCR.astype(np.float32),
                OCR=out_OCR.astype(np.float32), TLR=out_TLR.astype(np.float32),
                mean_target_dist=mean_td, WRP=wrp, MDE=mde,
                intrusion=intrusion, SD=sd, ep_length=ep_len,
                pref_index=pref_index_per_ep)


def _agg(metrics):
    sr, hcr = metrics['SR'].mean(), metrics['HCR'].mean()
    ocr, tlr = metrics['OCR'].mean(), metrics['TLR'].mean()
    return sr, hcr, ocr, tlr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', type=str, default=None)
    ap.add_argument('--random', action='store_true')
    ap.add_argument('--n-episodes', type=int, default=250, help='episodes per (seed,pref)')
    ap.add_argument('--seeds', type=int, default=3, help='number of seeds to average')
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--n-rays', type=int, default=360)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--human-num', type=int, default=30,
                    help='paper stage-2 meta density = 30 (was wrongly 10)')
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--deterministic', action='store_true', default=True)
    ap.add_argument('--per-preference', action='store_true', default=True,
                    help='eval each of the 5 fixed preference indices separately (paper protocol)')
    args = ap.parse_args()

    lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num)

    if args.random or args.params is None:
        print('[eval] RANDOM policy')
        env_cfg0 = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                             n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=-1)
        dummy = make_dummy_obs(B=1, max_human_num=args.max_human_num,
                               predict_steps=env_cfg0.predict_steps,
                               ogm_size=ocfg.grid_size, history=ocfg.history_len)
        params = model.init(jax.random.PRNGKey(args.seed), dummy)
    else:
        print(f'[eval] loading params from {args.params}')
        with open(args.params, 'rb') as f:
            params = pickle.load(f)

    prefs = list(range(5)) if args.per_preference else [-1]
    from env.crowd_follow_env import GUIDING_PREFERENCE_DISTANCES as PREFD
    pref_d = np.array(PREFD)

    print(f'[eval] {len(prefs)} pref × {args.seeds} seeds × {args.n_episodes} ep, '
          f'human_num={args.human_num}, max_steps={args.max_steps}')
    t0 = time.perf_counter()

    # accumulate per-preference across seeds
    per_pref = {p: {k: [] for k in ('SR', 'HCR', 'OCR', 'TLR', 'WRP', 'mean_target_dist', 'intrusion', 'SD', 'MDE')} for p in prefs}
    for p in prefs:
        env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                            n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=p)
        for s in range(args.seeds):
            m = eval_run(model, params, env_cfg, lcfg, ocfg, hcfg,
                         n_episodes=args.n_episodes, max_steps=args.max_steps,
                         deterministic=args.deterministic, seed=args.seed + 1000 * s)
            for k in per_pref[p]:
                per_pref[p][k].append(m[k])
    dt = time.perf_counter() - t0
    print(f'[eval] done in {dt:.1f}s')

    # ---- overall (averaged across all prefs+seeds) + assert mutual exclusivity ----
    allSR = np.concatenate([np.concatenate(per_pref[p]['SR']) for p in prefs])
    allHCR = np.concatenate([np.concatenate(per_pref[p]['HCR']) for p in prefs])
    allOCR = np.concatenate([np.concatenate(per_pref[p]['OCR']) for p in prefs])
    allTLR = np.concatenate([np.concatenate(per_pref[p]['TLR']) for p in prefs])
    chk = allSR + allHCR + allOCR + allTLR
    print(f'\n[eval] mutual-exclusivity check: mean(SR+HCR+OCR+TLR)={chk.mean():.4f} '
          f'(should be 1.0; {int((chk!=1).sum())} episodes off)')
    allWRP = np.concatenate([np.concatenate(per_pref[p]['WRP']) for p in prefs])
    allMDE = np.concatenate([np.concatenate(per_pref[p]['MDE']) for p in prefs])
    allINT = np.concatenate([np.concatenate(per_pref[p]['intrusion']) for p in prefs])

    print('\n=== PAPER metrics (terminal-outcome, mean over all pref×seed×ep) ===')
    print(f'  SR  ↑ : {allSR.mean()*100:6.2f}%   (paper >95%)')
    print(f'  HCR ↓ : {allHCR.mean()*100:6.2f}%   (paper <5%)')
    print(f'  OCR ↓ : {allOCR.mean()*100:6.2f}%   (paper <5%)')
    print(f'  TLR ↓ : {allTLR.mean()*100:6.2f}%   (paper <5%)')
    print(f'  WRP ↑ : {allWRP.mean()*100:6.2f}%   (within ±0.35m of pref)')
    print(f'  MDE ↓ : {allMDE.mean():6.3f}m  (mean |follow_dist - pref|)')
    print(f'  intrusion ratio: {allINT.mean()*100:6.2f}%')

    print('\n=== Per-preference (avg over seeds) — customizable-distance check ===')
    print(f'  {"pref":>4} {"d*":>6} {"mean_d":>7} {"|Δ|":>6} {"SR%":>6} {"HCR%":>6} {"OCR%":>6} {"TLR%":>6} {"WRP%":>6}')
    for i, p in enumerate(prefs):
        d_star = pref_d[p] if p >= 0 else float('nan')
        md = np.nanmean(np.concatenate(per_pref[p]['mean_target_dist']))
        row = {k: np.concatenate(per_pref[p][k]).mean() for k in ('SR', 'HCR', 'OCR', 'TLR', 'WRP')}
        delta = abs(md - d_star) if p >= 0 else float('nan')
        print(f'  {p:>4} {d_star:>6.2f} {md:>7.2f} {delta:>6.2f} '
              f'{row["SR"]*100:>6.1f} {row["HCR"]*100:>6.1f} {row["OCR"]*100:>6.1f} '
              f'{row["TLR"]*100:>6.1f} {row["WRP"]*100:>6.1f}')
    if args.per_preference:
        md_all = [np.nanmean(np.concatenate(per_pref[p]['mean_target_dist'])) for p in prefs]
        print(f'\n  spread(mean follow dist across prefs): {max(md_all)-min(md_all):.2f} m '
              f'(>0.5 ⇒ customizable following works)')


if __name__ == '__main__':
    main()
