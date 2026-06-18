#!/usr/bin/env python3
"""JAX-native 2D top-down rollout visualization for the human-following env.

Loads a trained policy (stage-1 guiding OR stage-2 meta), rolls out N
episodes in a single env (no vmap), and renders matplotlib animations
showing robot, target, humans, polygons, OGM overlay. Output: mp4 or gif.

Usage:
    python scripts/visualize_rollout.py --params runs/v11_meta/.../params.pkl \\
        --stage 2 --pref-index 2 --episodes 3 --out viz_v11_meta.mp4

Notes:
    * Uses single env (no vmap) for clarity. Speed isn't a concern here.
    * Renders 4 panels per frame:
        - top-down arena (polygons + robot + target + humans + trails)
        - filtered OGM (3-value: -1 unknown / 0 free / 1 occupied)
        - reward + distance time series
        - pref / collision / target_lost flag bar
"""
from __future__ import annotations
import argparse, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
import jax, jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from env.crowd_follow_env import (
    EnvConfig, env_reset, env_step, GUIDING_PREFERENCE_DISTANCES,
)
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy


def rollout(model, params, env_cfg, lcfg, ocfg, hcfg,
            max_steps=200, deterministic=True, seed=42):
    """Run one episode, recording per-step state for rendering."""
    @jax.jit
    def step(state, key, action):
        return env_step(key, state, action, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def reset(key):
        return env_reset(key, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def policy(params, obs, key):
        # Policy was trained with a batch axis (B, …); add B=1 for single-env
        # rollout, then strip it off the chosen action.
        obs_b = jax.tree_util.tree_map(lambda x: x[None], obs)
        v, mean, log_std = model.apply(params, obs_b)
        if deterministic:
            return mean[0]
        eps = jax.random.normal(key, mean.shape)
        return (mean + jnp.exp(log_std) * eps)[0]

    state, obs = reset(jax.random.PRNGKey(seed))
    frames = []
    polygons_np = np.array(state.polygons)
    n_verts_np = np.array(state.n_verts)
    valid_polys_np = np.array(state.valid_polygons)

    key = jax.random.PRNGKey(seed + 1)
    for t in range(max_steps):
        key, k_act, k_env = jax.random.split(key, 3)
        action = policy(params, obs, k_act)
        action_np = np.array(action)
        prev_state = state
        state, obs, reward, done, info = step(state, k_env, action)
        frames.append({
            'robot_xy': np.array(prev_state.robot_xy),
            'robot_yaw': float(prev_state.robot_yaw),
            'target_xy': np.array(prev_state.target_xy),
            'human_xy': np.array(prev_state.human_xy),
            'human_valid': np.array(prev_state.human_valid),
            'ogm': np.array(prev_state.ogm_history[-1]),  # latest frame
            'action': action_np,
            'reward': float(reward),
            'target_dist': float(info['target_dist']),
            'desired_dist': float(info['desired_dist']),
            'min_human_dist': float(info['min_human_dist']),
            'min_obs_dist': float(info['min_obs_dist']),
            'collision': bool(info['collision']),
            'target_lost': bool(info['target_lost']),
            'success': bool(info['success']),
        })
        if bool(done):
            break
    print(f"  episode terminated after {len(frames)} steps "
          f"(coll={frames[-1]['collision']}, lost={frames[-1]['target_lost']}, "
          f"succ={frames[-1]['success']})")
    return frames, polygons_np, n_verts_np, valid_polys_np


def render_animation(frames, polygons, n_verts, valid_polys, env_cfg, lcfg, ocfg,
                     title, out_path, fps=4):
    """4-panel animation: arena, ogm, time-series, status."""
    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.5, 1, 0.5])
    ax_arena = fig.add_subplot(gs[0, 0])
    ax_ogm = fig.add_subplot(gs[0, 1])
    ax_ts = fig.add_subplot(gs[1, :])
    ax_status = fig.add_subplot(gs[2, :])

    arena_size = env_cfg.arena_size
    ax_arena.set_xlim(-arena_size, arena_size)
    ax_arena.set_ylim(-arena_size, arena_size)
    ax_arena.set_aspect('equal')
    ax_arena.set_title('Top-down view')
    ax_arena.grid(alpha=0.3)

    # Static polygons (gray)
    for p, nv, valid in zip(polygons, n_verts, valid_polys):
        if not valid:
            continue
        pts = p[:nv]
        poly = plt.Polygon(pts, closed=True, alpha=0.4, color='gray', ec='black')
        ax_arena.add_patch(poly)

    # Dynamic patches (we'll update each frame)
    robot_patch = plt.Circle((0, 0), env_cfg.robot_radius,
                             color='red', alpha=0.8, label='robot')
    target_patch = plt.Circle((0, 0), env_cfg.human_radius,
                              color='green', alpha=0.8, label='target')
    ax_arena.add_patch(robot_patch)
    ax_arena.add_patch(target_patch)
    robot_heading = ax_arena.plot([], [], 'r-', lw=2)[0]
    robot_trail = ax_arena.plot([], [], 'r:', alpha=0.5)[0]
    target_trail = ax_arena.plot([], [], 'g:', alpha=0.5)[0]
    human_patches = []
    for _ in range(env_cfg.max_human_num):
        p = plt.Circle((0, 0), 0.2, color='blue', alpha=0.5)
        ax_arena.add_patch(p)
        human_patches.append(p)
    ax_arena.legend(loc='upper right', fontsize=8)
    info_text = ax_arena.text(0.02, 0.98, '', transform=ax_arena.transAxes,
                              verticalalignment='top', fontsize=9,
                              bbox=dict(boxstyle='round', alpha=0.7,
                                        facecolor='white'))

    # OGM panel: 3-value (-1 unknown=gray, 0 free=white, 1 occupied=black)
    ax_ogm.set_title('Filtered OGM (latest)\n-1=unknown 0=free +1=occupied')
    ax_ogm.set_xticks([])
    ax_ogm.set_yticks([])
    ogm_im = ax_ogm.imshow(np.zeros((ocfg.grid_size, ocfg.grid_size)),
                           cmap='gray_r', vmin=-1, vmax=1, origin='lower')

    # Time-series panel
    ax_ts.set_xlim(0, len(frames))
    ax_ts.set_ylim(0, 6)
    ax_ts.set_title('Distance / reward')
    ax_ts.set_xlabel('step')
    ax_ts.grid(alpha=0.3)
    td_line, = ax_ts.plot([], [], 'b-', label='target_dist')
    dd_line, = ax_ts.plot([], [], 'g--', label='desired_dist')
    mh_line, = ax_ts.plot([], [], 'r-', alpha=0.5, label='min_human_dist')
    mo_line, = ax_ts.plot([], [], 'm-', alpha=0.5, label='min_obs_dist')
    ax_ts.legend(loc='upper right', fontsize=8)
    ax_ts_r = ax_ts.twinx()
    ax_ts_r.set_ylim(-25, 5)
    rw_line, = ax_ts_r.plot([], [], 'k-', alpha=0.4, label='reward')
    ax_ts_r.set_ylabel('reward', color='gray')

    # Status panel
    ax_status.set_xticks([])
    ax_status.set_yticks([])
    ax_status.set_xlim(0, 1)
    ax_status.set_ylim(0, 1)
    status_text = ax_status.text(0.5, 0.5, '', ha='center', va='center',
                                 fontsize=12, fontweight='bold')

    robot_xys = np.array([f['robot_xy'] for f in frames])
    target_xys = np.array([f['target_xy'] for f in frames])

    def update(i):
        f = frames[i]
        rx, ry = f['robot_xy']
        tx, ty = f['target_xy']
        robot_patch.center = (rx, ry)
        target_patch.center = (tx, ty)
        ang = f['robot_yaw']
        robot_heading.set_data([rx, rx + 0.4 * np.cos(ang)],
                               [ry, ry + 0.4 * np.sin(ang)])
        robot_trail.set_data(robot_xys[:i + 1, 0], robot_xys[:i + 1, 1])
        target_trail.set_data(target_xys[:i + 1, 0], target_xys[:i + 1, 1])
        for j, hp in enumerate(human_patches):
            if j < f['human_valid'].shape[0] and f['human_valid'][j]:
                hp.center = tuple(f['human_xy'][j])
                hp.set_alpha(0.5)
            else:
                hp.set_alpha(0)
        info_text.set_text(
            f"step={i}\n"
            f"target_dist={f['target_dist']:.2f} (want={f['desired_dist']:.2f})\n"
            f"min_h={f['min_human_dist']:.2f}  min_o={f['min_obs_dist']:.2f}\n"
            f"action=[{f['action'][0]:+.2f}, {f['action'][1]:+.2f}]")

        # OGM
        ogm_im.set_array(f['ogm'].astype(np.float32))

        # time-series
        xs = np.arange(i + 1)
        td_line.set_data(xs, [frames[k]['target_dist'] for k in range(i + 1)])
        dd_line.set_data(xs, [frames[k]['desired_dist'] for k in range(i + 1)])
        mh_line.set_data(xs, [frames[k]['min_human_dist'] for k in range(i + 1)])
        mo_line.set_data(xs, [frames[k]['min_obs_dist'] for k in range(i + 1)])
        rw_line.set_data(xs, [frames[k]['reward'] for k in range(i + 1)])

        flags = []
        if f['collision']: flags.append('COLLISION')
        if f['target_lost']: flags.append('TARGET LOST')
        if f['success']: flags.append('SUCCESS')
        status_text.set_text(f"{title} | " + (' | '.join(flags) if flags else 'OK'))
        status_text.set_color('red' if (f['collision'] or f['target_lost']) else
                              'green' if f['success'] else 'black')
        return (robot_patch, target_patch, robot_heading, robot_trail,
                target_trail, ogm_im, td_line, dd_line, mh_line, mo_line,
                rw_line, info_text, status_text, *human_patches)

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=1000 / fps, blit=False, repeat=False)
    # Try mp4 first; fall back to gif
    try:
        anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=1500))
        print(f"  saved {out_path}")
    except Exception as e:
        gif = str(Path(out_path).with_suffix('.gif'))
        print(f"  ffmpeg failed ({e}); trying gif → {gif}")
        anim.save(gif, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--stage', type=int, default=2)
    ap.add_argument('--pref-index', type=int, default=2,
                    help='preference index 0..4 (stage 2) or -1 to randomize')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--n-rays', type=int, default=360)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--human-num', type=int, default=30)
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', type=str, default='runs/viz')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = EnvConfig(
        max_human_num=args.max_human_num, human_num=args.human_num,
        n_boxes=args.n_boxes, max_steps=args.max_steps, stage=args.stage,
        fixed_pref_index=args.pref_index if args.stage == 1 else -1,
    )
    lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num)

    with open(args.params, 'rb') as f:
        params = pickle.load(f)
    print(f"loaded params from {args.params}")

    pref_dists = np.array(GUIDING_PREFERENCE_DISTANCES)
    for ep in range(args.episodes):
        seed = args.seed + ep * 1000
        title = (f"stage{args.stage} pref={args.pref_index} "
                 f"(d={pref_dists[args.pref_index]:.2f}m) ep{ep}")
        print(f"=== episode {ep} (seed={seed}) ===")
        frames, polys, n_verts, valid = rollout(
            model, params, env_cfg, lcfg, ocfg, hcfg,
            max_steps=args.max_steps, deterministic=True, seed=seed,
        )
        out = out_dir / f"rollout_stage{args.stage}_pref{args.pref_index}_ep{ep}.mp4"
        render_animation(frames, polys, n_verts, valid, env_cfg, lcfg, ocfg,
                         title=title, out_path=str(out))


if __name__ == '__main__':
    main()
