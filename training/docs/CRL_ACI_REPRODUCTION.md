# Faithful JAX Reproduction of the Paper's Training Algorithm (CRL + ACI)

**Date:** 2026-06-21 · **Meta ckpt:** `runs/crl_pipeline/meta/20260620_152553/params.pkl`

Paper: *Closed-Loop Customizable Human Following via Distilling Monotonic
Constrained Policies* (CoRL 2026).

---

## 1. The problem we found

The earlier JAX reproduction (plain PPO + potential-based reward shaping) produced
a **compressed, non-monotonic** following-distance range. The meta policy could
only follow at ~1.9–2.8 m regardless of the requested preference:

| | per-preference achieved distance | range | MDE | WRP |
|---|---|---|---|---|
| old plain-PPO meta | `[1.92, 2.18, 2.77, 2.60, 2.43]` (compressed, out of order) | ~0.5 m | 0.40 | 57.5% |

**Diagnosis:** this is exactly the paper's **RL-DRP** ablation behaviour (Fig 3 /
§4.1) — reward-penalty tuning works at the middle distance but fails at the
boundaries (paper: 0.28 m err at 1.4 m, 0.57 m at 3.2 m). The paper's headline
result uses **CRL (constrained RL / PPO-Lagrangian)** for the guiding policies,
which our reproduction had replaced with reward shaping.

The real CRL recipe lives on the original repo's `lidar_crl` branch (the
`pure_rl_*` branches we had cloned carry the PPO-Lagrangian code as **dead code**,
never instantiated). It is a **3-cost PPO-Lagrangian + DtACI conformal** method.

---

## 2. What we implemented (fully faithful)

### 2a. 3-cost PPO-Lagrangian (`src/training/ppo_crl.py`)
- 3 separate cost critics (following / human-safety / obstacle-safety), each a
  full ITMetaPolicy whose value head is used, Adam at `lr/2`.
- per-cost GAE (same γ/λ as reward); combined advantage
  `Â' = (Â^R − Σ_k λ_k Â^{C_k}) / (1 + Σ_k λ_k)` (ppo_lag.py:154).
- 3 Lagrange multipliers λ via **Adam, EQUALITY (unclamped, can go negative)** —
  matches `lagrange.py` (the ReLU projection is defined-but-unused). Updated once
  per PPO update from the mean **completed-episode** cost.
- **following (distance) cost** `C = k·(d − d_comfort)` with `k=0.05`,
  `d_comfort=0.6`; the 5 guiding vary `following_cost_limit ℓ ∈ {9, 12.5, 16,
  19.5, 23}` → monotone distances.

### 2b. DtACI conformal (`src/env/aci.py` + env integration)
- Per-agent (target + humans) DtACI predictors (5 horizons, 3 experts, α=0.1,
  γ=[0.05,0.1,0.2]) track the (1−α) quantile of the trajectory-prediction error.
- Conformity scores (a) augment the policy obs (`aci_input`: human/target features
  12→17) and (b) inflate the humans' future footprints into the **human-safety
  intrusion cost**.
- All recurrence is jit/scan/vmap-safe; ACI state lives in the env state.

### 2c. Pipeline
`scripts/train.py --constrain-cost --aci-input` (stage-1 guiding, one cost limit
per preference) → `--stage 2 --aci-input --kl-weight 0.01` (grouped-KL meta) →
`scripts/eval.py --aci-input --adaptive` (§3.3 closed-loop adaptive mapping).
30M steps each. See `proj/_build/pipeline_crl_{guiding,meta,eval}.sh`.

---

## 3. Final results vs paper (250 ep × 3 seeds, kp=2.0 / nu=0.10)

| metric | old plain-PPO | **CRL+ACI (this work)** | paper Ours |
|---|---|---|---|
| follow-dist range / monotonic | 0.5 m / no | **1.5 m / yes** ✅ | 1.5 m / yes |
| MDE ↓ | 0.40 | **0.269** | 0.24 |
| WRP ↑ | 57.5 | **77.0%** | 81.6 |
| SR ↑ | 91.0 | **89.5%** ✅ | 90.2 |
| CR ↓ | 6.3 | **8.32%** ✅ (exact match) | 8.32 |
| TLR ↓ | 2.3 | **1.76%** | 1.44 |

Per-preference (adaptive), tightly tracking the full 1.5–3.0 m range:
`pref0→1.62, pref1→1.93, pref2→2.21, pref3→2.55, pref4→2.92` (|Δ| 0.04–0.12).

**Conclusion:** the paper's full method (3-cost PPO-Lagrangian constrained RL +
DtACI conformal + §3.3 adaptive mapping) is faithfully reproduced in JAX; all five
metrics land within a few points of the paper (CR exact, SR matched), and the core
contribution — **monotonic, full-range controllable following distance** — is
recovered (range 0.5 m → 1.5 m).

---

## 4. Closed-loop DYNAMIC preference switching (the headline use case)

`scripts/viz_dynamic_pref.py` switches the commanded distance mid-episode and uses
the §3.3 adaptive mapping to re-settle. Demo `1.5 → 2.5 → 1.5 m` (seed 77):

| commanded | settled actual | err |
|---|---|---|
| 1.5 m (step 0–70) | 1.51 m | 0.01 |
| 2.5 m (step 70–140) | 2.47 m | 0.03 |
| 1.5 m (step 140–200) | 1.40 m | 0.10 |

Across 18 seeds, 17 survive with mean tracking error mostly 0.05–0.21 m → reliable
real-time adaptation to dynamic preference changes. Video:
`runs/crl_pipeline/dynamic_pref_1.5-2.5-1.5.gif`.

---

## 5. Remaining gap & options

The last ~0.03 MDE / ~5 pt WRP / ~0.3 TLR gap comes from the cost-limit→distance
calibration overshooting at the high end (fixed-pref distances `[1.57, 2.14, 2.51,
3.04, 3.32]` vs targets `[1.5, 1.88, 2.25, 2.62, 3.0]`); kp=2.0 compensates at
test time. To fully close it: **recalibrate the 5 cost limits** (lower the high-end
ℓ, e.g. 19.5→~17, 23→~19) so achieved distances match targets, then lower kp would
suffice and TLR would drop. Cost: one retraining of the 5 guiding (~11 h).
