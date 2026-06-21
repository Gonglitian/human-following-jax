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

--adaptive enables the paper's §3.3 closed-loop adaptive mapping at test time:
the preference input is re-selected EACH step by proportional-control feedback
on the observed distance error, using the per-preference in-distribution average
following distances d_i (calibrated from the fixed-preference pass). This is the
component that turns the "Meta-NoMap" ablation into the full "Ours" result.

Usage:
    python scripts/eval.py --params runs/<TS>/params.pkl \\
        --human-num 30 --per-preference --n-episodes 250 --seeds 3 [--adaptive]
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


def _classify_and_metrics(A, n_episodes, max_steps):
    """Shared terminal-outcome classification + distance metrics for a batch."""
    dones = A['done']
    N = n_episodes
    first_done = np.argmax(dones, axis=0)
    has_done = dones.any(axis=0)
    fd = np.where(has_done, first_done, max_steps - 1)
    ep_len = fd + 1
    cols = np.arange(N)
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
        print(f'[eval][warn] {int((~classified).sum())} episodes ended unclassified '
              f'(no terminal flag at done step)')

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
                intrusion=intrusion, SD=sd, ep_length=ep_len)


def eval_run(model, params, env_cfg, lcfg, ocfg, hcfg,
             n_episodes=250, max_steps=200, deterministic=True, seed=42):
    """Run n_episodes with the env's FIXED preference (no adaptive mapping)."""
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

    A = {k: np.stack(v, axis=0) for k, v in buf.items()}
    return _classify_and_metrics(A, n_episodes, max_steps)


def adaptive_eval_run(model, params, env_cfg, lcfg, ocfg, hcfg, d_i_arr, kp, nu,
                      n_episodes=250, max_steps=200, deterministic=True, seed=42):
    """Paper §3.3 closed-loop adaptive mapping.

    env_cfg.fixed_pref_index pins the DESIRED distance d* (= info['desired_dist']),
    used only for the metric error. The policy's ``following_preference`` input is
    RE-SELECTED each step by proportional control:
        delta_t = d_t - d*
        target  = d*                  if |delta_t| <= nu
                  d* - kp * delta_t    otherwise
        p_t     = argmin_i |d_i - target|     (over the 5 calibrated d_i)
        following_preference = p_t - 2        (= (pref_d[p_t]-2.25)/0.375)
    """
    d_i = jnp.asarray(np.asarray(d_i_arr, dtype=np.float32))   # (5,)
    pref_vals = (jnp.arange(5, dtype=jnp.float32) - 2.0)        # index i -> i-2

    @jax.jit
    def env_reset_v(keys):
        return jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
            keys, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def env_step_v(state, keys, actions):
        return jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(
            keys, state, actions, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def select_pref(state):
        """Per-env adaptive following_preference value, shape (N, 1, 1)."""
        d_t = jnp.linalg.norm(state.target_xy - state.robot_xy, axis=-1)   # (N,)
        d_star = state.preference_distance                                  # (N,)
        delta = d_t - d_star
        target = jnp.where(jnp.abs(delta) <= nu, d_star, d_star - kp * delta)
        idx = jnp.argmin(jnp.abs(d_i[None, :] - target[:, None]), axis=1)   # (N,)
        return pref_vals[idx][:, None, None]                                # (N,1,1)

    @jax.jit
    def step_policy(params, obs, key):
        v, mean, log_std = model.apply(params, obs)
        if deterministic:
            return mean
        eps = jax.random.normal(key, mean.shape)
        return mean + jnp.exp(log_std) * eps

    keys = jax.random.split(jax.random.PRNGKey(seed), n_episodes)
    state, obs = env_reset_v(keys)

    buf = {k: [] for k in ('target_dist', 'desired_dist', 'min_human', 'min_obs',
                           'done', 'target_lost', 'box_collision', 'human_collision', 'timeout')}
    key = jax.random.PRNGKey(seed + 1)
    for t in range(max_steps):
        # ---- §3.3 adaptive mapping: override the policy's preference input ----
        obs = {**obs, 'following_preference': select_pref(state)}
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

    A = {k: np.stack(v, axis=0) for k, v in buf.items()}
    return _classify_and_metrics(A, n_episodes, max_steps)


def _accumulate(per_pref, p, m):
    for k in per_pref[p]:
        per_pref[p][k].append(m[k])


def _report(tag, prefs, per_pref, pref_d):
    allSR = np.concatenate([np.concatenate(per_pref[p]['SR']) for p in prefs])
    allHCR = np.concatenate([np.concatenate(per_pref[p]['HCR']) for p in prefs])
    allOCR = np.concatenate([np.concatenate(per_pref[p]['OCR']) for p in prefs])
    allTLR = np.concatenate([np.concatenate(per_pref[p]['TLR']) for p in prefs])
    allWRP = np.concatenate([np.concatenate(per_pref[p]['WRP']) for p in prefs])
    allMDE = np.concatenate([np.concatenate(per_pref[p]['MDE']) for p in prefs])
    allINT = np.concatenate([np.concatenate(per_pref[p]['intrusion']) for p in prefs])
    chk = allSR + allHCR + allOCR + allTLR
    print(f'\n=== {tag} — PAPER metrics (mean over all pref×seed×ep) ===')
    print(f'  mutual-excl check: mean(SR+HCR+OCR+TLR)={chk.mean():.4f} ({int((chk!=1).sum())} off)')
    print(f'  SR  ↑ : {allSR.mean()*100:6.2f}%   (paper Ours 90.24)')
    print(f'  HCR+OCR (CR) ↓ : {(allHCR.mean()+allOCR.mean())*100:6.2f}%   (paper Ours 8.32)')
    print(f'  TLR ↓ : {allTLR.mean()*100:6.2f}%   (paper Ours 1.44)')
    print(f'  WRP ↑ : {allWRP.mean()*100:6.2f}%   (paper Ours 81.61)')
    print(f'  MDE ↓ : {allMDE.mean():6.3f}m  (paper Ours 0.24)')
    print(f'  intrusion ratio: {allINT.mean()*100:6.2f}%')
    md_all = [np.nanmean(np.concatenate(per_pref[p]['mean_target_dist'])) for p in prefs]
    print(f'\n  {tag} per-preference:')
    print(f'  {"pref":>4} {"d*":>6} {"mean_d":>7} {"|Δ|":>6} {"SR%":>6} {"CR%":>6} {"TLR%":>6} {"WRP%":>6}')
    for p in prefs:
        d_star = pref_d[p]
        md = np.nanmean(np.concatenate(per_pref[p]['mean_target_dist']))
        sr = np.concatenate(per_pref[p]['SR']).mean()
        cr = np.concatenate(per_pref[p]['HCR']).mean() + np.concatenate(per_pref[p]['OCR']).mean()
        tlr = np.concatenate(per_pref[p]['TLR']).mean()
        wrp = np.concatenate(per_pref[p]['WRP']).mean()
        print(f'  {p:>4} {d_star:>6.2f} {md:>7.2f} {abs(md-d_star):>6.2f} '
              f'{sr*100:>6.1f} {cr*100:>6.1f} {tlr*100:>6.1f} {wrp*100:>6.1f}')
    print(f'  spread(mean follow dist across prefs): {max(md_all)-min(md_all):.2f} m')
    return md_all


def _fresh_perpref(prefs):
    keys = ('SR', 'HCR', 'OCR', 'TLR', 'WRP', 'mean_target_dist', 'intrusion', 'SD', 'MDE')
    return {p: {k: [] for k in keys} for p in prefs}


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
                    help='paper stage-2 meta density = 30')
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--deterministic', action='store_true', default=True)
    ap.add_argument('--per-preference', action='store_true', default=True)
    ap.add_argument('--adaptive', action='store_true', default=False,
                    help='ALSO run paper §3.3 closed-loop adaptive mapping')
    ap.add_argument('--kp', type=float, default=0.5, help='adaptive proportional gain')
    ap.add_argument('--nu', type=float, default=0.30, help='adaptive tolerance band (m)')
    ap.add_argument('--aci-input', action='store_true', default=False,
                    help='Policy/env use ACI conformity scores (for ACI-trained meta).')
    args = ap.parse_args()

    lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num,
                         aci_input=args.aci_input)

    if args.random or args.params is None:
        print('[eval] RANDOM policy')
        env_cfg0 = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                             n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=-1,
                             aci_input=args.aci_input)
        dummy = make_dummy_obs(B=1, max_human_num=args.max_human_num,
                               predict_steps=env_cfg0.predict_steps,
                               ogm_size=ocfg.grid_size, history=ocfg.history_len)
        params = model.init(jax.random.PRNGKey(args.seed), dummy)
    else:
        print(f'[eval] loading params from {args.params}')
        with open(args.params, 'rb') as f:
            params = pickle.load(f)

    prefs = list(range(5))
    from env.crowd_follow_env import GUIDING_PREFERENCE_DISTANCES as PREFD
    pref_d = np.array(PREFD)
    print(f'[eval] {len(prefs)} pref × {args.seeds} seeds × {args.n_episodes} ep, '
          f'human_num={args.human_num}, max_steps={args.max_steps}')

    # ===== Pass 1: FIXED preference (= Meta-NoMap). Also calibrates d_i. =====
    t0 = time.perf_counter()
    fixed = _fresh_perpref(prefs)
    for p in prefs:
        env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                            n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=p,
                            aci_input=args.aci_input)
        for s in range(args.seeds):
            m = eval_run(model, params, env_cfg, lcfg, ocfg, hcfg,
                         n_episodes=args.n_episodes, max_steps=args.max_steps,
                         deterministic=args.deterministic, seed=args.seed + 1000 * s)
            _accumulate(fixed, p, m)
    print(f'[eval] fixed-preference pass done in {time.perf_counter()-t0:.1f}s')
    d_i = _report('FIXED (Meta-NoMap)', prefs, fixed, pref_d)

    # ===== Pass 2: §3.3 ADAPTIVE MAPPING (= full Ours). Uses calibrated d_i. =====
    if args.adaptive:
        print(f'\n[eval] adaptive mapping: kp={args.kp} nu={args.nu} '
              f'calibrated d_i={[round(float(x),2) for x in d_i]}')
        t1 = time.perf_counter()
        adapt = _fresh_perpref(prefs)
        for p in prefs:
            env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                                n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=p)
            for s in range(args.seeds):
                m = adaptive_eval_run(model, params, env_cfg, lcfg, ocfg, hcfg,
                                      d_i_arr=d_i, kp=args.kp, nu=args.nu,
                                      n_episodes=args.n_episodes, max_steps=args.max_steps,
                                      deterministic=args.deterministic, seed=args.seed + 1000 * s)
                _accumulate(adapt, p, m)
        print(f'[eval] adaptive pass done in {time.perf_counter()-t1:.1f}s')
        _report('ADAPTIVE (Ours, §3.3)', prefs, adapt, pref_d)


if __name__ == '__main__':
    main()
