#!/usr/bin/env python3
"""Sweep §3.3 adaptive-mapping (kp, nu) by RE-EVAL only (no retrain). Calibrates
d_i ONCE from the fixed pass, then sweeps adaptive over the (kp,nu) grid. Supports
--aci-input for ACI-trained meta."""
import argparse, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent))

import jax, numpy as np
from env.crowd_follow_env import EnvConfig, GUIDING_PREFERENCE_DISTANCES
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig
from policy.it_meta import ITMetaPolicy
from eval import eval_run, adaptive_eval_run

KPS = [0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
NUS = [0.10, 0.20, 0.30]


def agg(perpref, prefs):
    cat = lambda k: np.concatenate([np.concatenate(perpref[p][k]) for p in prefs])
    sr, hcr, ocr, tlr = cat('SR').mean(), cat('HCR').mean(), cat('OCR').mean(), cat('TLR').mean()
    return dict(MDE=cat('MDE').mean(), WRP=cat('WRP').mean()*100,
                SR=sr*100, CR=(hcr+ocr)*100, TLR=tlr*100)


def run_passes(model, params, lcfg, ocfg, hcfg, args, prefs, adaptive=False, d_i=None, kp=0.5, nu=0.3):
    keys = ('SR', 'HCR', 'OCR', 'TLR', 'WRP', 'mean_target_dist', 'intrusion', 'SD', 'MDE')
    per = {p: {k: [] for k in keys} for p in prefs}
    for p in prefs:
        cfg = EnvConfig(max_human_num=args.max_human_num, human_num=args.human_num,
                        n_boxes=args.n_boxes, max_steps=args.max_steps, fixed_pref_index=p,
                        aci_input=args.aci_input)
        for s in range(args.seeds):
            if adaptive:
                m = adaptive_eval_run(model, params, cfg, lcfg, ocfg, hcfg, d_i_arr=d_i,
                                      kp=kp, nu=nu, n_episodes=args.n_episodes,
                                      max_steps=args.max_steps, seed=args.seed + 1000 * s)
            else:
                m = eval_run(model, params, cfg, lcfg, ocfg, hcfg, n_episodes=args.n_episodes,
                             max_steps=args.max_steps, seed=args.seed + 1000 * s)
            for k in per[p]:
                per[p][k].append(m[k])
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--n-episodes', type=int, default=150)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=200)
    ap.add_argument('--n-rays', type=int, default=360)
    ap.add_argument('--max-human-num', type=int, default=45)
    ap.add_argument('--human-num', type=int, default=30)
    ap.add_argument('--n-boxes', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--aci-input', action='store_true')
    args = ap.parse_args()

    lcfg = LidarConfig(n_rays=args.n_rays); ocfg = OgmConfig(); hcfg = HumanConfig()
    model = ITMetaPolicy(action_dim=2, max_human_num=args.max_human_num, aci_input=args.aci_input)
    with open(args.params, 'rb') as f:
        params = pickle.load(f)
    prefs = list(range(5))

    print(f'[sweep] params={args.params} aci={args.aci_input} | {args.n_episodes}ep x {args.seeds}seeds x 5pref')
    t0 = time.perf_counter()
    fixed = run_passes(model, params, lcfg, ocfg, hcfg, args, prefs, adaptive=False)
    d_i = np.array([np.nanmean(np.concatenate(fixed[p]['mean_target_dist'])) for p in prefs])
    base = agg(fixed, prefs)
    print(f'[sweep] calibrated d_i = {[round(float(x),2) for x in d_i]}  ({time.perf_counter()-t0:.0f}s)')
    print(f'[BASELINE Meta-NoMap]  MDE={base["MDE"]:.3f}  WRP={base["WRP"]:.1f}%  '
          f'SR={base["SR"]:.1f}  CR={base["CR"]:.1f}  TLR={base["TLR"]:.1f}')
    print('\n   kp    nu |    MDE     WRP%     SR%     CR%    TLR%')
    print('  ' + '-' * 48)
    results = []
    for kp in KPS:
        for nu in NUS:
            per = run_passes(model, params, lcfg, ocfg, hcfg, args, prefs,
                             adaptive=True, d_i=d_i, kp=kp, nu=nu)
            a = agg(per, prefs)
            results.append((kp, nu, a))
            print(f'  {kp:4.1f} {nu:5.2f} | {a["MDE"]:6.3f}  {a["WRP"]:6.1f}  '
                  f'{a["SR"]:6.1f}  {a["CR"]:6.1f}  {a["TLR"]:6.1f}', flush=True)
    ok = [r for r in results if r[2]['SR'] >= base['SR'] - 2.0]
    best = min(ok or results, key=lambda r: r[2]['MDE'])
    print(f'\n[BEST by MDE]  kp={best[0]} nu={best[1]}  ->  MDE={best[2]["MDE"]:.3f}  '
          f'WRP={best[2]["WRP"]:.1f}%  SR={best[2]["SR"]:.1f}  CR={best[2]["CR"]:.1f}  TLR={best[2]["TLR"]:.1f}')
    bestw = max(ok or results, key=lambda r: r[2]['WRP'])
    print(f'[BEST by WRP]  kp={bestw[0]} nu={bestw[1]}  ->  MDE={bestw[2]["MDE"]:.3f}  '
          f'WRP={bestw[2]["WRP"]:.1f}%  SR={bestw[2]["SR"]:.1f}  CR={bestw[2]["CR"]:.1f}  TLR={bestw[2]["TLR"]:.1f}')
    print(f'[sweep] total {time.perf_counter()-t0:.0f}s')


if __name__ == '__main__':
    main()
