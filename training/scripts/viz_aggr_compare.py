#!/usr/bin/env python3
"""Side-by-side comparison of the train-free OGM-inflation aggressiveness knob.

Same seed (identical obstacles + target motion) rolled out twice with the FROZEN
policy: LEFT = no inflation (aggressive), RIGHT = OGM inflated by --inflate cells
(conservative). Both robots animate over the identical arena so the wider berth
the "conservative" robot keeps around static obstacles is directly visible.

Collisions with static obstacles (``box_collision``, computed by the true env from
the true robot body vs true polygons — NOT from the inflated OGM) are HIGHLIGHTED:
the robot turns bright yellow and a red ✖ is dropped at the contact point, and the
panel title reads COLLIDED. This makes the OGM-inflation safety trade-off visible.

Usage (tasl-labserver, hf_jax venv):
    python scripts/viz_aggr_compare.py --params <meta.pkl> [--aci-input] \
        --inflate 5 --seed 7 --out ../outputs/aggr_compare.mp4
    # find a seed where c=INFL collides but c=0 doesn't (no rendering):
    python scripts/viz_aggr_compare.py --params <meta.pkl> [--aci-input] \
        --inflate 5 --scan 40
"""
from __future__ import annotations
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy

RES = 0.2


def dilate_ogm(ogm, c):
    if c <= 0:
        return ogm
    x = ogm.astype(jnp.float32)
    k = 2 * c + 1
    win = (1,) * (x.ndim - 2) + (k, k)
    strides = (1,) * x.ndim
    x = lax.reduce_window(x, -jnp.inf, lax.max, win, strides, 'SAME')
    return (x > 0.5).astype(jnp.int8)


def rollout_infl(model, params, env_cfg, lcfg, ocfg, hcfg, c, max_steps, seed):
    @jax.jit
    def step(state, key, action):
        return env_step(key, state, action, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def reset(key):
        return env_reset(key, env_cfg, lcfg, ocfg, hcfg)

    @jax.jit
    def policy(params, obs):
        obs_b = jax.tree_util.tree_map(lambda x: x[None], obs)
        obs_b = {**obs_b, 'local_ogm': dilate_ogm(obs_b['local_ogm'], c)}
        _v, mean, _s = model.apply(params, obs_b)
        return mean[0]

    state, obs = reset(jax.random.PRNGKey(seed))
    polys = np.array(state.polygons)
    nverts = np.array(state.n_verts)
    valid = np.array(state.valid_polygons)
    frames = []
    key = jax.random.PRNGKey(seed + 1)
    for _t in range(max_steps):
        key, k_env = jax.random.split(key)
        action = policy(params, obs)
        prev = state
        state, obs, _r, done, info = step(state, k_env, action)
        frames.append(dict(
            robot_xy=np.array(prev.robot_xy), target_xy=np.array(prev.target_xy),
            human_xy=np.array(prev.human_xy), human_valid=np.array(prev.human_valid),
            min_obs=float(info['min_obs_dist']),
            box_col=bool(info['box_collision'])))
        if bool(done):
            break
    collided = any(f['box_col'] for f in frames)
    return frames, polys, nverts, valid, collided


def _draw_static(ax, polys, nverts, valid, a_sz, sub, c, cmin, collided):
    ax.set_xlim(-a_sz, a_sz); ax.set_ylim(-a_sz, a_sz)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    tag = "  —  COLLIDED ✖" if collided else "  —  no collision"
    col = 'red' if collided else 'green'
    ax.set_title(f"{sub}: OGM inflate c={c} ({c*RES:.1f} m)\n"
                 f"closest to obstacle = {cmin:.2f} m{tag}", fontsize=11, color=col)
    for p, nv, v in zip(polys, nverts, valid):
        if v:
            ax.add_patch(plt.Polygon(p[:nv], closed=True, alpha=0.45, color='gray', ec='black'))


def render_compare(fA, cA, colA, fB, cB, colB, polys, nverts, valid, env_cfg, title, out_path, fps=5):
    a_sz = env_cfg.arena_size
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8), constrained_layout=True)
    fig.suptitle(title, fontsize=12)
    runs = [(axes[0], fA, cA, colA, 'AGGRESSIVE'), (axes[1], fB, cB, colB, 'CONSERVATIVE')]
    dyn = []
    for ax, frames, c, collided, sub in runs:
        cmin = min(fr['min_obs'] for fr in frames)
        _draw_static(ax, polys, nverts, valid, a_sz, sub, c, cmin, collided)
        robot = plt.Circle((0, 0), env_cfg.robot_radius, color='red', alpha=0.85, zorder=5)
        target = plt.Circle((0, 0), env_cfg.human_radius, color='green', alpha=0.85, zorder=5)
        ax.add_patch(robot); ax.add_patch(target)
        trail, = ax.plot([], [], 'r:', alpha=0.6, lw=1.5)
        humans = [ax.add_patch(plt.Circle((0, 0), 0.2, color='blue', alpha=0.0)) for _ in range(env_cfg.max_human_num)]
        flag = ax.text(0.5, 0.02, '', transform=ax.transAxes, ha='center', va='bottom',
                       fontsize=13, fontweight='bold', color='red')
        rxys = np.array([fr['robot_xy'] for fr in frames])
        dyn.append(dict(frames=frames, robot=robot, target=target, trail=trail,
                        humans=humans, flag=flag, rxys=rxys, ax=ax, hit_marked=False))
    n = max(len(d['frames']) for d in dyn)

    def update(i):
        arts = []
        for d in dyn:
            j = min(i, len(d['frames']) - 1)
            fr = d['frames'][j]
            d['robot'].center = tuple(fr['robot_xy']); d['target'].center = tuple(fr['target_xy'])
            d['trail'].set_data(d['rxys'][:j + 1, 0], d['rxys'][:j + 1, 1])
            if fr['box_col']:
                d['robot'].set_color('yellow'); d['robot'].set_ec('red')
                d['flag'].set_text('✖ COLLISION')
                if not d['hit_marked']:
                    d['ax'].plot(fr['robot_xy'][0], fr['robot_xy'][1], marker='x',
                                 color='red', ms=16, mew=4, zorder=6)
                    d['hit_marked'] = True
            else:
                d['robot'].set_color('red'); d['robot'].set_ec('none')
            for k, hp in enumerate(d['humans']):
                if k < fr['human_valid'].shape[0] and fr['human_valid'][k]:
                    hp.center = tuple(fr['human_xy'][k]); hp.set_alpha(0.45)
                else:
                    hp.set_alpha(0.0)
            arts += [d['robot'], d['target'], d['trail'], d['flag'], *d['humans']]
        return arts

    anim = FuncAnimation(fig, update, frames=n, interval=1000 / fps, blit=False, repeat=False)
    try:
        anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=1800))
        print(f"  saved {out_path}")
    except Exception as e:
        gif = str(Path(out_path).with_suffix('.gif'))
        print(f"  ffmpeg failed ({e}); gif → {gif}")
        anim.save(gif, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--aci-input', action='store_true', default=False)
    ap.add_argument('--inflate', type=int, default=5, help='conservative-side inflation (cells)')
    ap.add_argument('--pref-index', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--human-num', type=int, default=30)
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--scan', type=int, default=0,
                    help='if >0, scan seeds 0..N-1 (no render) and report which collide')
    ap.add_argument('--out', type=str, default='outputs/aggr_compare.mp4')
    args = ap.parse_args()

    lcfg = LidarConfig(); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num, aci_input=args.aci_input)
    with open(args.params, 'rb') as f:
        params = pickle.load(f)
    env_cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                        n_boxes=args.n_boxes, max_steps=args.max_steps,
                        fixed_pref_index=args.pref_index, aci_input=args.aci_input)

    if args.scan > 0:
        print(f"[scan] seed | c0_collide c{args.inflate}_collide  (looking for: c0=NO, "
              f"c{args.inflate}=YES)", flush=True)
        picks = []
        for s in range(args.scan):
            _, _, _, _, col0 = rollout_infl(model, params, env_cfg, lcfg, ocfg, hcfg, 0, args.max_steps, s)
            _, _, _, _, colC = rollout_infl(model, params, env_cfg, lcfg, ocfg, hcfg, args.inflate, args.max_steps, s)
            mark = "  <== PICK" if (colC and not col0) else ""
            if colC and not col0:
                picks.append(s)
            print(f"[scan] {s:>4} |   {int(col0)}         {int(colC)}{mark}", flush=True)
        print(f"[scan] seeds where c=0 clean but c={args.inflate} collides: {picks}", flush=True)
        return

    print(f"[viz] {args.params} | c=0 vs c={args.inflate} | seed={args.seed}", flush=True)
    fA, polys, nverts, valid, colA = rollout_infl(model, params, env_cfg, lcfg, ocfg, hcfg, 0, args.max_steps, args.seed)
    fB, _, _, _, colB = rollout_infl(model, params, env_cfg, lcfg, ocfg, hcfg, args.inflate, args.max_steps, args.seed)
    print(f"[viz] collided: aggressive(c=0)={colA}  conservative(c={args.inflate})={colB}", flush=True)
    import os
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    render_compare(fA, 0, colA, fB, args.inflate, colB, polys, nverts, valid, env_cfg,
                   title="Train-free aggressiveness via OGM inflation (frozen policy, same seed)",
                   out_path=args.out)


if __name__ == '__main__':
    main()
