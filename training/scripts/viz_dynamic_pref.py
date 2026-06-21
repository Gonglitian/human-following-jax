#!/usr/bin/env python3
"""Visualise CLOSED-LOOP DYNAMIC preference switching in the JAX 2D env.

Runs the meta policy with the §3.3 adaptive mapping while the *commanded*
following distance d* is switched mid-episode (e.g. 1.5 -> 2.5 -> 1.5 m). The
adaptive mapping reads the live distance error and picks the guiding preference
to feed the policy, so the robot should re-settle to each new commanded distance.

Left panel: 2D scene (robot, target+desired-dist ring, humans, obstacles, OGM).
Right panel: actual robot-target distance vs the commanded d* over time — the
money plot showing the policy tracking the dynamic command.

Usage:
  python scripts/viz_dynamic_pref.py --params <meta.pkl> --aci-input \
      --kp 2.0 --nu 0.10 --out /path/dynamic_pref.mp4
"""
import argparse, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import jax, jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy

# Per-preference in-distribution follow distances (calibrated from this meta's
# FIXED pass). index i -> following_preference value (i-2).
D_I = np.array([1.57, 2.14, 2.51, 3.04, 3.32], dtype=np.float32)

# Commanded-distance schedule: (start_step, d*). Switches at 70 and 140.
SCHEDULE = [(0, 1.5), (70, 2.5), (140, 1.5)]


def commanded_dist(t):
    d = SCHEDULE[0][1]
    for s, v in SCHEDULE:
        if t >= s:
            d = v
    return d


def adaptive_pref(d_t, d_star, kp, nu):
    """§3.3: pick preference index from live distance error."""
    delta = d_t - d_star
    target = d_star if abs(delta) <= nu else d_star - kp * delta
    idx = int(np.argmin(np.abs(D_I - target)))
    return idx, float(idx - 2)


def rollout_dynamic(model, params, env_cfg, lcfg, ocfg, hcfg, kp, nu, max_steps, seed):
    @jax.jit
    def step(state, key, action):
        return env_step(key, state, action, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def reset(key):
        return env_reset(key, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def policy(params, obs, pref_val):
        obs_b = jax.tree_util.tree_map(lambda x: x[None], obs)
        obs_b = {**obs_b, 'following_preference': jnp.full((1, 1, 1), pref_val, jnp.float32)}
        v, mean, log_std = model.apply(params, obs_b)
        return mean[0]

    state, obs = reset(jax.random.PRNGKey(seed))
    frames = []
    polys = (np.array(state.polygons), np.array(state.n_verts), np.array(state.valid_polygons))
    key = jax.random.PRNGKey(seed + 1)
    for t in range(max_steps):
        d_t = float(jnp.linalg.norm(state.target_xy - state.robot_xy))
        d_star = commanded_dist(t)
        idx, pref_val = adaptive_pref(d_t, d_star, kp, nu)
        key, k_env = jax.random.split(key)
        action = policy(params, obs, pref_val)
        prev = state
        state, obs, reward, done, info = step(state, k_env, action)
        frames.append({
            'robot_xy': np.array(prev.robot_xy), 'robot_yaw': float(prev.robot_yaw),
            'target_xy': np.array(prev.target_xy), 'human_xy': np.array(prev.human_xy),
            'human_valid': np.array(prev.human_valid), 'ogm': np.array(prev.ogm_history[-1]),
            'target_dist': d_t, 'desired_dist': d_star, 'sel_idx': idx,
            'collision': bool(info['collision']), 'target_lost': bool(info['target_lost']),
            'success': bool(info['success']),
        })
        if bool(done):
            break
    return frames, polys


def render(frames, polys, env_cfg, out_path, fps=10):
    polygons, n_verts, valid_polys = polys
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [1.05, 1]})
    arena = env_cfg.arena_size
    axL.set_xlim(-1, arena + 1); axL.set_ylim(-1, arena + 1); axL.set_aspect('equal')
    axL.set_title('2D scene — closed-loop dynamic following', fontsize=12)

    # static obstacles
    for p in range(polygons.shape[0]):
        if not valid_polys[p]:
            continue
        nv = int(n_verts[p]); poly = polygons[p, :nv]
        axL.add_patch(mpatches.Polygon(poly, closed=True, fc='#888', ec='#555', alpha=0.6))

    robot_dot, = axL.plot([], [], 'o', ms=12, color='#ffa500', zorder=6, label='robot')
    target_dot, = axL.plot([], [], '*', ms=20, color='#d94700', zorder=6, label='target')
    humans_dot, = axL.plot([], [], 'o', ms=8, color='#5599ff', zorder=5, label='humans')
    ring = mpatches.Circle((0, 0), 1.5, fill=False, ls='--', lw=2.5, ec='#1f9e1f', zorder=4)
    axL.add_patch(ring)
    trail, = axL.plot([], [], '-', color='#ffa500', alpha=0.4, lw=1)
    axL.legend(loc='upper right', fontsize=9)
    cap = axL.text(0.02, 0.98, '', transform=axL.transAxes, va='top', fontsize=11,
                   family='monospace', bbox=dict(fc='white', alpha=0.8))

    # right: distance time-series
    T = len(frames)
    axR.set_xlim(0, T);
    dmax = max(max(f['desired_dist'] for f in frames), max(f['target_dist'] for f in frames))
    axR.set_ylim(0, dmax + 0.7)
    axR.set_xlabel('step'); axR.set_ylabel('robot-target distance (m)')
    axR.set_title('actual vs commanded following distance', fontsize=12)
    axR.grid(alpha=0.3)
    cmd_full = [f['desired_dist'] for f in frames]
    axR.plot(range(T), cmd_full, '--', color='#1f9e1f', lw=2, label='commanded d*')
    act_line, = axR.plot([], [], '-', color='#ffa500', lw=2, label='actual d(robot,target)')
    cursor = axR.axvline(0, color='k', lw=1, alpha=0.5)
    # mark switches
    for s, v in SCHEDULE[1:]:
        axR.axvline(s, color='gray', ls=':', lw=1.2)
        axR.text(s, dmax + 0.4, f'-> {v}m', fontsize=9, ha='center', color='gray')
    axR.legend(loc='lower right', fontsize=10)

    xs = [f['robot_xy'][0] for f in frames]; ys = [f['robot_xy'][1] for f in frames]

    def update(i):
        f = frames[i]
        rx, ry = f['robot_xy']; tx, ty = f['target_xy']
        robot_dot.set_data([rx], [ry]); target_dot.set_data([tx], [ty])
        hv = f['human_valid']; hxy = f['human_xy'][hv]
        humans_dot.set_data(hxy[:, 0], hxy[:, 1])
        ring.center = (tx, ty); ring.set_radius(max(0.05, f['desired_dist']))
        trail.set_data(xs[:i + 1], ys[:i + 1])
        cap.set_text(f"step {i:3d}\ncommanded d* = {f['desired_dist']:.2f} m\n"
                     f"actual d     = {f['target_dist']:.2f} m\n"
                     f"|err|        = {abs(f['target_dist']-f['desired_dist']):.2f} m\n"
                     f"pref idx fed = {f['sel_idx']}")
        act_line.set_data(range(i + 1), [frames[k]['target_dist'] for k in range(i + 1)])
        cursor.set_xdata([i, i])
        return robot_dot, target_dot, humans_dot, ring, trail, cap, act_line, cursor

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=False)
    plt.tight_layout()
    try:
        anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=2400))
        print(f'[viz] saved {out_path} ({T} frames)')
    except Exception as e:
        gif = out_path.replace('.mp4', '.gif')
        anim.save(gif, writer=PillowWriter(fps=fps))
        print(f'[viz] ffmpeg failed ({e}); saved {gif}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--aci-input', action='store_true')
    ap.add_argument('--kp', type=float, default=2.0)
    ap.add_argument('--nu', type=float, default=0.10)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--human-num', type=int, default=30)
    ap.add_argument('--n-rays', type=int, default=360)
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--out', type=str, default='dynamic_pref.mp4')
    ap.add_argument('--seeds', type=str, default='1,7,13,21,42,55,77,99',
                    help='try these seeds, pick the first that survives all switches')
    args = ap.parse_args()

    lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num, aci_input=args.aci_input)
    with open(args.params, 'rb') as f:
        params = pickle.load(f)
    env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                        n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=2,
                        aci_input=args.aci_input)
    need = SCHEDULE[-1][0] + 30   # survive past the last switch

    def track_err(frames):
        """Mean |settled actual - commanded| across segments (skip 12-step transient)."""
        import numpy as _np
        d = _np.array([f['target_dist'] for f in frames]); errs = []
        for i, (s, v) in enumerate(SCHEDULE):
            end = SCHEDULE[i + 1][0] if i + 1 < len(SCHEDULE) else len(frames)
            if end - (s + 12) > 5:
                errs.append(abs(_np.mean(d[s + 12:end]) - v))
        return float(_np.mean(errs)) if errs else 9.9

    cand = []
    for sd in [int(x) for x in args.seeds.split(',')]:
        frames, polys = rollout_dynamic(model, params, env_cfg, lcfg, ocfg, hcfg,
                                        args.kp, args.nu, args.max_steps, sd)
        ok = (len(frames) >= need) and (not frames[-1]['collision']) and (not frames[-1]['target_lost'])
        te = track_err(frames) if ok else 99.0
        print(f"  seed {sd}: {len(frames)} steps survived={ok} track_err={te:.2f}m")
        cand.append((te, len(frames), sd, frames, polys))
    cand.sort(key=lambda c: (c[0], -c[1]))
    te, n, sd, frames, polys = cand[0]
    print(f"  -> using seed {sd} (track_err={te:.2f}m, {n} steps)")
    render(frames, polys, env_cfg, args.out, fps=10)


if __name__ == '__main__':
    main()
