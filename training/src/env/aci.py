"""DtACI — Dynamic-time Adaptive Conformal Inference, JAX port of the original
PyTorch ``dt_aci/one_step_dtai.py`` (lidar_crl branch).

Per (agent, horizon) online conformal calibration of the human-trajectory
prediction error. Each agent (target + humans) holds ``ACI_H`` DtACI predictors
(one per future step 1..H); each predictor is an expert-aggregation (E experts
with different learning rates) that tracks the (1-α) quantile of the
nonconformity score β = ‖actual pos − const-velocity prediction made k steps ago‖.

The calibrated conformity scores (a) augment the policy observation
(``aci_input``: human/target features 12→17) and (b) inflate the humans' future
footprints to form the human-safety *intrusion* cost (= human_safety_cost in the
3-cost PPO-Lagrangian). All recurrence is pure & vmap/scan-safe; state lives in
the env state. Constants mirror human.py:22-37 + config.aci_related.
"""
import jax
import jax.numpy as jnp

ACI_H = 5                                          # pred_horizon_aci (human.py:22)
ACI_E = 3                                          # experts (DtACI default gammas len)
ACI_ALPHA = 0.1                                    # config.aci_related.alpha
ACI_GAMMAS = jnp.asarray([0.05, 0.1, 0.2], jnp.float32)   # one_step_dtai.py default
ACI_SIGMA = 1.0 / 1000.0
ACI_ETA = 2.72
# intrusion-cost config (config.aci_related)
ACI_CONSIDERED_STEPS = 2
ACI_CURRENT_BUFFER = 0.25
ACI_EXTRA_BUFFER = 0.0


def aci_init(n_agents):
    """Initial DtACI state for ``n_agents`` agents. Returns (ep, ew, ce).

    ep[:, i, :] = (i+1)/10 (per-horizon initial_pred, human.py:37); ew=1; ce=0.
    """
    init_pred = (jnp.arange(ACI_H, dtype=jnp.float32) + 1.0) / 10.0       # (H,)
    ep = jnp.broadcast_to(init_pred[None, :, None], (n_agents, ACI_H, ACI_E)).astype(jnp.float32)
    ew = jnp.ones((n_agents, ACI_H, ACI_E), jnp.float32)
    ce = jnp.zeros((n_agents, ACI_H), jnp.int32)
    return ep, ew, ce


def aci_conformity(ep, ce):
    """make_prediction: ep[current_expert] clipped to [0,1]. → (n_agents, H)."""
    pred = jnp.take_along_axis(ep, ce[..., None], axis=-1)[..., 0]        # (A, H)
    return jnp.clip(pred, 0.0, 1.0)


def aci_update(ep, ew, ce, beta, valid, key):
    """DtACI.update_true_value, vectorised over (agents, horizons).

    beta  : (A, H) nonconformity (truth) per horizon.
    valid : (A, H) bool — only update horizons with enough history / valid agent.
    Mirrors one_step_dtai.py:46-67 (pinball loss, expert-α step, exp-weight
    aggregation, stochastic expert selection). Returns new (ep, ew, ce).
    """
    b = beta[..., None]                                                   # (A,H,1)
    u = b - ep                                                            # (A,H,E)
    losses = ACI_ALPHA * u - jnp.minimum(u, 0.0)                          # pinball(β−ep, α)
    ep_new = ep - ACI_GAMMAS * (ACI_ALPHA - (ep < b).astype(jnp.float32))
    bar = ew * jnp.exp(-ACI_ETA * losses)
    nxt = (1.0 - ACI_SIGMA) * bar / jnp.sum(bar, -1, keepdims=True) + ACI_SIGMA / ACI_E
    probs = nxt / jnp.sum(nxt, -1, keepdims=True)
    ce_new = jax.random.categorical(key, jnp.log(probs), axis=-1).astype(jnp.int32)   # (A,H)
    m = valid[..., None]
    ep = jnp.where(m, ep_new, ep)
    ew = jnp.where(m, nxt, ew)
    ce = jnp.where(valid, ce_new, ce)
    return ep, ew, ce


def aci_beta(cur_pos, hist_pos, hist_vel, dt):
    """Nonconformity per (agent, horizon): β_i = ‖cur_pos − (p_{t-(i+1)} +
    v_{t-(i+1)}·(i+1)·dt)‖. hist_*[:, i] = state (i+1) steps ago. → (A, H)."""
    ks = (jnp.arange(ACI_H, dtype=jnp.float32) + 1.0)                     # (H,)
    pred = hist_pos + hist_vel * (ks[None, :, None] * dt)                 # (A,H,2)
    return jnp.linalg.norm(cur_pos[:, None, :] - pred, axis=-1)           # (A,H)


def aci_hist_push(hist_pos, hist_vel, cur_pos, cur_vel):
    """Prepend current (pos,vel), drop oldest. hist_*: (A, H, 2)."""
    hp = jnp.concatenate([cur_pos[:, None, :], hist_pos[:, :ACI_H - 1, :]], axis=1)
    hv = jnp.concatenate([cur_vel[:, None, :], hist_vel[:, :ACI_H - 1, :]], axis=1)
    return hp, hv


def aci_intrusion_cost(conformity, cur_pos, cur_vel, robot_xy, agent_radius,
                       robot_radius, agent_valid, dt, penalty_factor):
    """conformal_intrusion_cost (= human_safety cost), crowd_sim_train.py:1136-1158.

    For each agent, over forward const-velocity points j=0..considered_steps:
      intrusion_start = agent_r + aci_covered + robot_r + extra_buffer,
      aci_covered = conformity[:, j-1] (j≥1) else current_buffer,
      intrude = max(0, intrusion_start − ‖pred_j − robot‖).
    Cost = max intrusion over all (agent, j) · penalty_factor · dt.
    """
    J = ACI_CONSIDERED_STEPS + 1
    ks = jnp.arange(J, dtype=jnp.float32)                                 # 0..considered
    pred = cur_pos[:, None, :] + cur_vel[:, None, :] * (ks[None, :, None] * dt)  # (A,J,2)
    dist = jnp.linalg.norm(pred - robot_xy[None, None, :], axis=-1)       # (A,J)
    # aci_covered: j=0 → current_buffer; j≥1 → conformity[:, j-1]
    covered = jnp.concatenate(
        [jnp.full((conformity.shape[0], 1), ACI_CURRENT_BUFFER, jnp.float32),
         conformity[:, :ACI_CONSIDERED_STEPS]], axis=1)                   # (A,J)
    intrusion_start = agent_radius[:, None] + covered + robot_radius + ACI_EXTRA_BUFFER
    intrude = jnp.maximum(intrusion_start - dist, 0.0)                    # (A,J)
    intrude = jnp.where(agent_valid[:, None], intrude, 0.0)
    max_intrude = jnp.max(intrude, initial=0.0)
    return max_intrude * penalty_factor * dt
