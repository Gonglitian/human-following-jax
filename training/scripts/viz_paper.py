"""原 human-following repo 风格的单面板 rollout 可视化(gif/mp4)。

复用 scripts/visualize_rollout.py 的 rollout() 与 env/policy 搭建,只替换渲染:
橙色 robot(+红边+朝向箭头)、深橙 target human、浅蓝 distractor humans(+速度箭头)、
灰色障碍多边形、robot/target 轨迹、跟随距离虚线环、无坐标轴 —— 对齐原 repo
crowd_sim_following.plot_scenario 的配色与构图。

用法:
  python scripts/viz_paper.py --params runs/v15_meta/<ts>/params.pkl \
      --stage 2 --pref-index 2 --episodes 8 --human-num 8 --n-boxes 4 \
      --n-rays 360 --max-human-num 45 --seed 7 --out-dir runs/viz_v15_paper
"""
import sys, os, pickle, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import visualize_rollout as vr  # rollout(), EnvConfig, LidarConfig, OgmConfig, HumanConfig, ITMetaPolicy, GUIDING_PREFERENCE_DISTANCES

# 原 repo 配色(crowd_sim_following.plot_scenario)
C_ROBOT      = "#ffa500"
C_ROBOT_EDGE = "#CC0000"
C_ARROW_ROB  = "#ff6600"
C_TARGET     = "#d94700"
C_HUMAN      = "#96cbfd"
C_ARROW_HUM  = "#073f93"
C_OBST       = "#9a9a9a"
C_BAND       = "#f6a780"


def render_paper(frames, polygons, n_verts, valid_polys, env_cfg, title, out_path, fps=8):
    rr = env_cfg.robot_radius
    hr = env_cfg.human_radius
    A = env_cfg.arena_size

    fig, ax = plt.subplots(figsize=(8, 8), dpi=130)
    ax.set_xlim(-A, A); ax.set_ylim(-A, A)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#cccccc")

    # 静态障碍多边形
    for p, nv, valid in zip(polygons, n_verts, valid_polys):
        if not valid:
            continue
        ax.add_patch(plt.Polygon(p[:nv], closed=True, alpha=0.45, fc=C_OBST, ec="black", lw=0.8))

    # 跟随距离虚线环(以 target 为心,半径 = desired_dist)
    band_ring = plt.Circle((0, 0), 1.0, fill=False, ec=C_BAND, ls="--", lw=1.5, alpha=0.9)
    ax.add_patch(band_ring)

    # 轨迹
    robot_trail, = ax.plot([], [], ":", color=C_ARROW_ROB, lw=1.6, alpha=0.7)
    target_trail, = ax.plot([], [], ":", color=C_TARGET, lw=1.6, alpha=0.7)

    # distractor humans
    max_h = env_cfg.max_human_num
    human_patches = []
    for _ in range(max_h):
        c = plt.Circle((0, 0), hr, fc=C_HUMAN, ec="#3b6fb0", lw=0.8, alpha=0.95, zorder=4)
        ax.add_patch(c); human_patches.append(c)
    hum_quiv = ax.quiver(np.zeros(max_h), np.zeros(max_h), np.zeros(max_h), np.zeros(max_h),
                         color=C_ARROW_HUM, scale=18, width=0.004, zorder=5)

    # target human
    target_patch = plt.Circle((0, 0), hr, fc=C_TARGET, ec="#7a2800", lw=1.2, alpha=0.98, zorder=6)
    ax.add_patch(target_patch)

    # robot + 红边 + 朝向箭头
    robot_patch = plt.Circle((0, 0), rr, fc=C_ROBOT, alpha=0.98, zorder=7)
    robot_edge = plt.Circle((0, 0), rr, fill=False, ec=C_ROBOT_EDGE, lw=1.8, zorder=8)
    ax.add_patch(robot_patch); ax.add_patch(robot_edge)
    rob_quiv = ax.quiver([0.], [0.], [0.], [0.], color=C_ARROW_ROB, scale=12, width=0.008, zorder=9)

    cap = ax.text(0.02, 0.985, "", transform=ax.transAxes, va="top", ha="left", fontsize=11,
                  family="monospace",
                  bbox=dict(boxstyle="round", fc="white", ec="#bbbbbb", alpha=0.85))
    status = ax.text(0.98, 0.985, "", transform=ax.transAxes, va="top", ha="right",
                     fontsize=12, fontweight="bold")

    # 图例
    from matplotlib.lines import Line2D
    leg = [Line2D([0],[0], marker="o", color="w", markerfacecolor=C_ROBOT, markeredgecolor=C_ROBOT_EDGE, markersize=11, label="robot"),
           Line2D([0],[0], marker="o", color="w", markerfacecolor=C_TARGET, markersize=11, label="target human"),
           Line2D([0],[0], marker="o", color="w", markerfacecolor=C_HUMAN, markersize=11, label="other humans"),
           Line2D([0],[0], ls="--", color=C_BAND, label="desired-dist ring")]
    ax.legend(handles=leg, loc="lower right", fontsize=8, framealpha=0.85)

    robot_xys = np.array([f["robot_xy"] for f in frames])
    target_xys = np.array([f["target_xy"] for f in frames])
    human_xyz = [f["human_xy"] for f in frames]
    human_val = [f["human_valid"] for f in frames]

    def update(i):
        f = frames[i]
        rx, ry = f["robot_xy"]; tx, ty = f["target_xy"]; yaw = f["robot_yaw"]
        robot_patch.center = (rx, ry); robot_edge.center = (rx, ry)
        rob_quiv.set_offsets([[rx, ry]]); rob_quiv.set_UVC([np.cos(yaw)], [np.sin(yaw)])
        target_patch.center = (tx, ty)
        band_ring.center = (tx, ty); band_ring.set_radius(max(0.05, f["desired_dist"]))
        robot_trail.set_data(robot_xys[:i+1, 0], robot_xys[:i+1, 1])
        target_trail.set_data(target_xys[:i+1, 0], target_xys[:i+1, 1])

        hx = human_xyz[i]; hv = human_val[i]
        prev = human_xyz[i-1] if i > 0 else hx
        offs = np.zeros((max_h, 2)); us = np.zeros(max_h); vs = np.zeros(max_h)
        for j, hp in enumerate(human_patches):
            if j < hv.shape[0] and hv[j]:
                hp.center = tuple(hx[j]); hp.set_alpha(0.95)
                offs[j] = hx[j]
                d = hx[j] - prev[j]; n = np.hypot(*d)
                if n > 1e-4:
                    us[j], vs[j] = d / n
            else:
                hp.set_alpha(0.0)
        hum_quiv.set_offsets(offs); hum_quiv.set_UVC(us, vs)

        cap.set_text(f"step {i:3d}\nd(robot,target)={f['target_dist']:.2f}m\nwant={f['desired_dist']:.2f}m  "
                     f"|err|={abs(f['target_dist']-f['desired_dist']):.2f}m")
        flags = []
        if f["collision"]: flags.append("COLLISION")
        if f["target_lost"]: flags.append("TARGET LOST")
        if f["success"]: flags.append("SUCCESS")
        status.set_text(" | ".join(flags) if flags else "following")
        status.set_color("#CC0000" if (f["collision"] or f["target_lost"]) else
                         "#1a7f37" if f["success"] else "#333333")
        return ()

    ax.set_title(title, fontsize=11)
    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=False, repeat=True)
    try:
        anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=2400))
        print(f"  saved {out_path}")
    except Exception as e:
        gif = str(Path(out_path).with_suffix(".gif"))
        anim.save(gif, writer=PillowWriter(fps=fps))
        print(f"  ffmpeg N/A ({type(e).__name__}); saved gif -> {gif}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--pref-index", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--n-rays", type=int, default=360)
    ap.add_argument("--max-human-num", type=int, default=45)
    ap.add_argument("--human-num", type=int, default=8)
    ap.add_argument("--n-boxes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-steps", type=int, default=20, help="只保存步数 >= 此值的 episode")
    ap.add_argument("--out-dir", type=str, default="runs/viz_v15_paper")
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = vr.EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                           n_boxes=args.n_boxes, max_steps=args.max_steps, stage=args.stage,
                           fixed_pref_index=args.pref_index if args.stage == 1 else -1)
    lcfg = vr.LidarConfig(n_rays=args.n_rays); ocfg = vr.OgmConfig(); hcfg = vr.HumanConfig()
    model = vr.ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num)
    with open(args.params, "rb") as fh:
        params = pickle.load(fh)
    pref_d = np.array(vr.GUIDING_PREFERENCE_DISTANCES)

    kept = 0
    for ep in range(args.episodes):
        seed = args.seed + ep * 1000
        print(f"=== episode {ep} (seed={seed}) ===")
        frames, polys, n_verts, valid = vr.rollout(model, params, env_cfg, lcfg, ocfg, hcfg,
                                                    max_steps=args.max_steps, deterministic=True, seed=seed)
        if len(frames) < args.min_steps:
            print(f"  skip (only {len(frames)} steps < {args.min_steps})"); continue
        title = f"DynaMem human-following (v15) | pref {args.pref_index} (d*={pref_d[args.pref_index]:.2f}m) | ep{ep} | {len(frames)} steps"
        out = out_dir / f"v15_paper_pref{args.pref_index}_ep{ep}_{len(frames)}steps.mp4"
        render_paper(frames, polys, n_verts, valid, env_cfg, title, str(out), fps=args.fps)
        kept += 1
    print(f"KEPT {kept} episodes (>= {args.min_steps} steps)")


if __name__ == "__main__":
    main()
