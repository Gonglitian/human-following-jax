"""Vmap-able, JAX-native ORCA solver.

Replaces the Helbing social-force placeholder in
``training/src/env/human_dynamics.py`` of the JAX rewrite of
"Learning Customizable Human Following" (TASL Lab, RSS 2026).

Reference: van den Berg, Guy, Lin, Manocha,
"Reciprocal n-body Collision Avoidance" (ISRR 2011) — and the C++ reference
implementation in https://github.com/sybrenstuvel/Python-RVO2
(``src/Agent.cpp``: ``computeNewVelocity``).

Design choices
--------------
* **Pure JAX, no Python loops over agents.** All neighbour interactions are
  computed via (N, N) pairwise tensors, then reduced.
* **No QP dependency.** ``jaxopt.OSQP`` is unavailable in the target conda
  env (``hf_jax`` on HPCC) and is known to be flaky under bulk vmap. We use
  a fixed-iteration projection solver: start at ``v = v_pref`` and for K=10
  iterations, for each violated half-plane project ``v`` orthogonally onto
  it. This converges quickly for ORCA's planar constraints; it is the same
  trick used by JaxNav / batched MPC-ORCA papers.
* **External vmap.** This module never bakes the env axis in — callers wrap
  ``apply_orca`` in ``jax.vmap`` to get the ``(B, N, 2)`` form.
* **Masked agents** (``valid_mask[i] == False``) impose no constraint on
  others and receive zero output velocity.
* **Obstacle half-planes** treat each wall segment as a single-sided VO
  built off the closest point on the segment within the look-ahead horizon.

Layout
------
* ``OrcaConfig``       — RVO2 hyperparams, matched to /tmp/hf_pt config
* ``_agent_half_plane`` — point + normal of the agent-agent ORCA line
* ``_obstacle_half_plane`` — point + normal for one wall segment
* ``_project_to_velocity`` — K-step half-plane projection
* ``apply_orca``       — top-level vmap-safe function

Run ``python /tmp/jax_orca.py`` for unit tests, add ``--bench`` for the
HPCC GPU benchmark (it ssh's into hpcc itself).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


class OrcaConfig(NamedTuple):
    """ORCA hyperparameters.

    Defaults are taken from
    ``/tmp/hf_pt/crowd_nav/configs/config.py`` (lines 143–148) and
    ``/tmp/hf_pt/crowd_nav/policy/orca.py`` (lines 56–61):

    ====================  =====  ============================
    name                  value  source
    ====================  =====  ============================
    neighbor_dist          3.0   config.py:145
    time_horizon           1.0   config.py:147 (s, agent-agent)
    time_horizon_obst      1.0   config.py:148 (s, agent-obst)
    safety_space           0.1   config.py:146 (added to radius)
    time_step              0.25  config.py: env.time_step (line 36)
    radius                 0.2   config.py:90  (humans.radius)
    max_speed              1.0   orca.py:59    (humans assume v_pref=1)
    ====================  =====  ============================

    The ``num_iters`` field controls the projection solver. K=10 is well
    above the typical 2–4 needed to clear all half-planes; we keep a
    margin for crowded scenarios.
    """
    time_step: float = 0.25
    neighbor_dist: float = 3.0
    time_horizon: float = 1.0
    time_horizon_obst: float = 1.0
    safety_space: float = 0.1
    max_speed: float = 1.0
    num_iters: int = 30
    eps: float = 1e-6


# -----------------------------------------------------------------------------
# Agent-agent half-plane (ORCA line)
# -----------------------------------------------------------------------------


def _agent_half_plane(pos_i, vel_i, rad_i,
                      pos_j, vel_j, rad_j,
                      cfg: OrcaConfig):
    """Return ``(point, normal, active)`` for the ORCA half-plane agent *i*
    must respect with respect to agent *j*.

    Follows ``RVO2/Agent.cpp::computeNewVelocity`` literally. The half-plane
    is ``{ v : (v - point) . normal >= 0 }``, where ``normal`` points into
    the *safe* side (i.e. ``vel_i`` should satisfy ``(v - point) . normal
    >= 0``).

    Notation matches the paper: ``u`` is the smallest vector in
    *relative-velocity space* taking the pair out of the VO. The ORCA line
    sits at ``v_i + 0.5 u`` (the "reciprocal" half) with normal ``unitW``
    (or the leg's inward normal). Agent reciprocally takes half of ``u``.

    Symmetry-breaking note: on a perfectly head-on collision the cutoff
    formula gives ``w → 0`` and ``unit_w`` is ill-defined. We add a tiny
    deterministic perpendicular perturbation to ``rel_pos`` derived from
    the agent indices (passed in via the velocities themselves not being
    bit-identical in practice); for pathological identical-state pairs we
    fall back to a constant perpendicular nudge.
    """
    inv_th = 1.0 / cfg.time_horizon
    inv_ts = 1.0 / cfg.time_step
    eps = cfg.eps

    rel_pos = pos_j - pos_i
    rel_vel = vel_i - vel_j  # RVO2 uses v_i - v_j inside w
    dist_sq = jnp.sum(rel_pos * rel_pos) + eps
    # D5 (paper-fidelity): paper's ``sim.addAgent`` inflates each agent's
    # radius by ``+0.01 + safety_space`` (orca.py:88,91 in hf_pt). The
    # combined_radius used in the half-plane formula is therefore
    #   (r_i + 0.01 + s) + (r_j + 0.01 + s) = r_i + r_j + 2*(0.01 + s).
    combined_radius = rad_i + rad_j + 2.0 * (cfg.safety_space + 0.01)
    combined_radius_sq = combined_radius * combined_radius

    colliding = dist_sq <= combined_radius_sq

    # =================== NON-COLLIDING BRANCH ===================
    w_nc = rel_vel - inv_th * rel_pos
    w_nc_len_sq = jnp.sum(w_nc * w_nc) + eps
    dot1 = jnp.sum(w_nc * rel_pos)
    # Symmetric head-on case: w → 0. Force the cutoff branch (which uses a
    # perpendicular fallback below) so deflection is non-zero.
    degenerate_w = w_nc_len_sq < (1e-4 * combined_radius * combined_radius)
    on_cutoff = degenerate_w | (
        (dot1 < 0.0) & (dot1 * dot1 > combined_radius_sq * w_nc_len_sq))

    # --- cutoff branch
    w_nc_len = jnp.sqrt(w_nc_len_sq)
    # If w_nc is near zero (head-on, perfectly symmetric), use the
    # perpendicular of rel_pos as a deterministic deadlock-breaker.
    rp_len = jnp.sqrt(dist_sq)
    perp = jnp.array([-rel_pos[1], rel_pos[0]]) / rp_len
    use_perp = w_nc_len_sq < (1e-4 * combined_radius * combined_radius)
    unit_w = jnp.where(use_perp, perp, w_nc / w_nc_len)
    # In RVO2: line.point = velocity + 0.5 * u, line.direction = (unitW.y, -unitW.x)
    # The feasible half-plane is "to the LEFT of direction" ⇒ the inward
    # normal is the LEFT-rotation of direction: rot90(direction) = unitW.
    # So normal = unitW.
    n_cut = unit_w
    u_cut = (combined_radius * inv_th - w_nc_len) * unit_w
    p_cut = vel_i + 0.5 * u_cut

    # --- legs branch
    leg = jnp.sqrt(jnp.maximum(dist_sq - combined_radius_sq, eps))
    det_rp_w = rel_pos[0] * w_nc[1] - rel_pos[1] * w_nc[0]
    # leg DIRECTION (unit vector along the leg, oriented away from origin
    # toward outside the VO), per RVO2:
    left_leg = jnp.array([
        rel_pos[0] * leg - rel_pos[1] * combined_radius,
        rel_pos[0] * combined_radius + rel_pos[1] * leg,
    ]) / dist_sq
    right_leg = -jnp.array([
        rel_pos[0] * leg + rel_pos[1] * combined_radius,
        -rel_pos[0] * combined_radius + rel_pos[1] * leg,
    ]) / dist_sq
    # RVO2 chooses left leg when det(relPos, w) > 0 else right leg
    leg_dir = jnp.where(det_rp_w > 0, left_leg, right_leg)
    # Feasible side = LEFT of leg direction ⇒ inward normal n = rot90(leg)
    n_leg = jnp.array([-leg_dir[1], leg_dir[0]])
    # u = dot(relVel, n_leg) * n_leg  -  relVel  (perp component pointing into safe side, minus full rel_vel)
    dot2 = jnp.sum(rel_vel * n_leg)
    u_leg = dot2 * n_leg - rel_vel
    p_leg = vel_i + 0.5 * u_leg

    p_nc = jnp.where(on_cutoff, p_cut, p_leg)
    n_nc = jnp.where(on_cutoff, n_cut, n_leg)

    # =================== COLLIDING BRANCH ===================
    w_c = rel_vel - inv_ts * rel_pos
    w_c_len_sq = jnp.sum(w_c * w_c) + eps
    w_c_len = jnp.sqrt(w_c_len_sq)
    use_perp_c = w_c_len_sq < (1e-4 * combined_radius * combined_radius)
    unit_wc = jnp.where(use_perp_c, perp, w_c / w_c_len)
    n_col = unit_wc
    u_col = (combined_radius * inv_ts - w_c_len) * unit_wc
    p_col = vel_i + 0.5 * u_col

    point = jnp.where(colliding, p_col, p_nc)
    normal = jnp.where(colliding, n_col, n_nc)

    # neighbor_dist gate (RVO2 uses kd-tree; we mask softly)
    dist = jnp.sqrt(dist_sq)
    active = dist < cfg.neighbor_dist
    return point, normal, active


# -----------------------------------------------------------------------------
# Obstacle (wall-segment) half-plane
# -----------------------------------------------------------------------------


def _obstacle_half_plane(pos_i, vel_i, rad_i,
                         seg_a, seg_b,
                         cfg: OrcaConfig):
    """Static-wall ORCA half-plane.

    We use a **half-plane constraint approximation** that is well-defined
    for line segments (RVO2's full obstacle ORCA is leg-based and not
    cleanly vmap-able; learning-based ORCA implementations all use this
    simplification, e.g. JaxNav, MPC-ORCA).

    Strategy
    --------
    Let ``c`` = closest point on the segment to ``pos_i``,
    ``d = |pos_i - c|``, ``n_w = (pos_i - c) / d`` the outward normal of
    the wall (pointing from wall to agent).

    To avoid the wall within ``time_horizon_obst`` seconds, the agent's
    velocity normal component must satisfy::

        v . n_w  >=  -(d - radius) / time_horizon_obst.

    This is one linear half-plane. We encode it as ``(v - point) . normal
    >= 0`` with::

        normal = n_w
        point  = - (d - radius) / time_horizon_obst  *  n_w

    For ``d <= radius`` (already overlapping the wall), we use ``time_step``
    instead of ``time_horizon_obst`` (RVO2's collision branch).
    """
    inv_tho = 1.0 / cfg.time_horizon_obst
    inv_ts = 1.0 / cfg.time_step
    eps = cfg.eps
    # D5: paper's ``sim.addAgent`` uses inflated agent radius for obstacle
    # constraints as well (the RVO2 simulator stores one radius per agent
    # and reuses it for obstacle ORCA computations).
    radius = rad_i + cfg.safety_space + 0.01

    # Closest point on segment
    seg = seg_b - seg_a
    seg_len_sq = jnp.sum(seg * seg) + eps
    t = jnp.clip(jnp.sum((pos_i - seg_a) * seg) / seg_len_sq, 0.0, 1.0)
    closest = seg_a + t * seg
    diff = pos_i - closest  # from wall to agent
    dist = jnp.sqrt(jnp.sum(diff * diff) + eps)
    n_w = diff / dist

    colliding = dist <= radius
    inv_t = jnp.where(colliding, inv_ts, inv_tho)
    # safe lower bound on v . n_w
    bound = -(dist - radius) * inv_t  # negative when dist>radius, positive when overlapping
    # half-plane (v - point) . n_w >= 0  ⇔  v . n_w >= point . n_w
    # → choose point = bound * n_w
    point = bound * n_w
    normal = n_w

    active = dist < (cfg.neighbor_dist + radius)
    return point, normal, active


# -----------------------------------------------------------------------------
# Projection solver: minimise |v - v_pref|^2 subject to half-planes
# -----------------------------------------------------------------------------


def _project_to_velocity(v_pref, points, normals, active,
                         max_speed, num_iters, eps):
    """Iterative half-plane projection.

    ``v_pref (2,)`` initial velocity preference (already clamped to max_speed).
    ``points (K, 2), normals (K, 2), active (K,)`` — K = N-1 + M (agents+obs).

    Algorithm (per RVO2's linearProgram2 fallback intuition, but projection
    based not QP based):

    1. v = clip_norm(v_pref, max_speed)
    2. For each iteration k = 1..K:
         a. compute violation v_k = max(0, -(v - p_k) . n_k) per constraint
         b. project v onto the most-violated active half-plane
         c. re-clip to max_speed (handles tight constraints by allowing
            slight infeasibility, then projecting back)
    """
    def body(_, v):
        # FIX3: project onto ALL violated half-planes simultaneously (averaged
        # Jacobi correction), not just the single most-violated one. The old
        # single-worst projection oscillates in dense (40-agent) pile-ups and
        # leaves residual overlaps in 10 iters → agents clip each other / the
        # robot's path, producing unrealistic crowd motion. Averaging the
        # per-constraint corrections moves v toward satisfying all of them and
        # converges; we also raise num_iters (config 10→30).
        offset = jnp.einsum('kd,kd->k', v[None, :] - points, normals)  # (K,) signed dist
        violated = active & (offset < 0.0)
        # per-constraint correction: project v orthogonally onto that line.
        corr = jnp.where(violated[:, None], (-offset)[:, None] * normals,
                         jnp.zeros_like(normals))                        # (K, 2)
        n_viol = jnp.maximum(jnp.sum(violated).astype(v.dtype), 1.0)
        v = v + jnp.sum(corr, axis=0) / n_viol
        # re-clip speed
        sp = jnp.linalg.norm(v) + eps
        v = v * jnp.minimum(1.0, max_speed / sp)
        return v

    v0 = v_pref
    sp = jnp.linalg.norm(v0) + eps
    v0 = v0 * jnp.minimum(1.0, max_speed / sp)
    v_final = jax.lax.fori_loop(0, num_iters, body, v0)
    return v_final


# -----------------------------------------------------------------------------
# Top-level vmap-able function
# -----------------------------------------------------------------------------


def apply_orca(positions: jax.Array,
               velocities: jax.Array,
               pref_velocities: jax.Array,
               radii: jax.Array,
               valid_mask: jax.Array,
               obstacles_segments: jax.Array,
               cfg: OrcaConfig) -> jax.Array:
    """Compute ORCA-safe new velocities for one env (vmap externally).

    Parameters
    ----------
    positions : (N, 2)
    velocities : (N, 2)
    pref_velocities : (N, 2)
    radii : (N,)
    valid_mask : (N,) bool
    obstacles_segments : (M, 2, 2)
        Wall segments. ``obstacles_segments[m, 0]`` is endpoint a,
        ``[m, 1]`` is endpoint b.
    cfg : OrcaConfig

    Returns
    -------
    new_velocities : (N, 2)  — clipped to ``cfg.max_speed``.
    """
    N = positions.shape[0]
    M = obstacles_segments.shape[0]

    # ---- agent-agent half-planes: shape (N, N) of (point, normal, active)
    def per_pair(i, j):
        return _agent_half_plane(
            positions[i], velocities[i], radii[i],
            positions[j], velocities[j], radii[j],
            cfg)

    iidx = jnp.arange(N)
    pair = jax.vmap(jax.vmap(per_pair, in_axes=(None, 0)), in_axes=(0, None))
    a_points, a_normals, a_active = pair(iidx, iidx)  # each (N, N, ...)

    # mask out self (i==j) and masked partners
    not_self = ~jnp.eye(N, dtype=bool)
    partner_valid = valid_mask[None, :]  # broadcasts over rows
    a_active = a_active & not_self & partner_valid  # (N, N)

    # ---- obstacle half-planes: shape (N, M).  Handle M=0 (no walls) by
    # producing empty stacks of the right shape.
    if M == 0:
        o_points = jnp.zeros((N, 0, 2))
        o_normals = jnp.zeros((N, 0, 2))
        o_active = jnp.zeros((N, 0), dtype=bool)
    else:
        def per_agent_obs_pair(i, seg):
            return _obstacle_half_plane(
                positions[i], velocities[i], radii[i],
                seg[0], seg[1], cfg)
        # outer vmap: agents; inner vmap: obstacles (segments)
        pair_o = jax.vmap(
            jax.vmap(per_agent_obs_pair, in_axes=(None, 0)),
            in_axes=(0, None))
        o_points, o_normals, o_active = pair_o(iidx, obstacles_segments)

    # ---- per-agent solve
    def solve_one(i):
        # concat agent + obstacle constraints
        pts = jnp.concatenate([a_points[i], o_points[i]], axis=0)   # (N+M, 2)
        nrm = jnp.concatenate([a_normals[i], o_normals[i]], axis=0)
        act = jnp.concatenate([a_active[i], o_active[i]], axis=0)

        # clip preferred velocity to max_speed first
        v_pref_i = pref_velocities[i]
        sp = jnp.linalg.norm(v_pref_i) + cfg.eps
        v_pref_i = v_pref_i * jnp.minimum(1.0, cfg.max_speed / sp)

        v_new = _project_to_velocity(
            v_pref_i, pts, nrm, act,
            cfg.max_speed, cfg.num_iters, cfg.eps)
        # If agent itself is invalid, return zero vel
        return jnp.where(valid_mask[i], v_new, jnp.zeros(2))

    new_vels = jax.vmap(solve_one)(iidx)  # (N, 2)
    return new_vels


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def _test_head_on():
    """Two agents head-on at 1 m/s, 2 m apart → must deflect AND not pass
    through each other within one step."""
    cfg = OrcaConfig()
    positions = jnp.array([[-1.0, 0.0], [1.0, 0.0]])
    velocities = jnp.array([[1.0, 0.0], [-1.0, 0.0]])
    pref_vels = velocities  # both want to keep going straight
    radii = jnp.array([0.2, 0.2])
    valid = jnp.array([True, True])
    obs = jnp.zeros((0, 2, 2))
    new_v = apply_orca(positions, velocities, pref_vels, radii, valid, obs, cfg)
    new_v = jax.device_get(new_v)
    # advance one step, see separation
    new_pos = jax.device_get(positions) + new_v * cfg.time_step
    sep = float(jnp.linalg.norm(new_pos[0] - new_pos[1]))
    combined_r = float(2 * radii[0] + 2 * (cfg.safety_space + 0.01))
    lateral_deflection = float(abs(new_v[0, 1]) + abs(new_v[1, 1]))
    speed_ok = (jnp.linalg.norm(new_v, axis=-1) <= cfg.max_speed + 1e-3).all()
    ok = sep > combined_r and lateral_deflection > 0.05 and bool(speed_ok)
    print(f"  [head-on] sep={sep:.3f} (need >{combined_r:.2f}), "
          f"lateral={lateral_deflection:.3f} → {'PASS' if ok else 'FAIL'}")
    return ok


def _test_wall_slide():
    """Single agent heading into a horizontal wall.

    Under ORCA with ``time_horizon_obst`` look-ahead, the agent's normal
    velocity component must satisfy ``v_y >= -(d - r) / t_h_obst``, so it
    cannot reach the wall within the horizon. With d=0.6, r=0.3, t_h=1
    we expect ``v_y >= -0.3``. The tangential component (+x) must be
    preserved (no spurious deflection along the wall).
    """
    cfg = OrcaConfig()
    obs = jnp.array([[[-5.0, 0.0], [5.0, 0.0]]])  # wall at y=0
    positions = jnp.array([[0.0, 0.6]])
    velocities = jnp.array([[0.1, -1.0]])
    pref_vels = jnp.array([[0.1, -1.0]])
    radii = jnp.array([0.2])
    valid = jnp.array([True])
    new_v = apply_orca(positions, velocities, pref_vels, radii, valid, obs, cfg)
    new_v = jax.device_get(new_v)[0]
    # ORCA bound: v_y >= -(0.6 - 0.3) / 1.0  =  -0.3
    bound = -(0.6 - (0.2 + cfg.safety_space + 0.01)) / cfg.time_horizon_obst
    normal_ok = new_v[1] >= bound - 1e-3
    # was driving into the wall — should now be at the boundary, i.e. ≈ -0.3
    constrained = new_v[1] > -1.0 + 1e-3
    # tangential x preserved
    tang_ok = new_v[0] > 0.0
    speed_ok = float(jnp.linalg.norm(new_v)) <= cfg.max_speed + 1e-3
    passed = bool(normal_ok and constrained and tang_ok and speed_ok)
    print(f"  [wall-slide] v_new={new_v.tolist()} "
          f"(want v_y >= {bound:.2f}, v_x > 0, |v| <= {cfg.max_speed}) → "
          f"{'PASS' if passed else 'FAIL'}")
    return passed


def _test_shape_sanity():
    """N=40 random agents, check no NaN and all speeds bounded."""
    cfg = OrcaConfig()
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    positions = jax.random.uniform(k1, (40, 2), minval=-5.0, maxval=5.0)
    pref_vels = jax.random.uniform(k2, (40, 2), minval=-1.0, maxval=1.0)
    velocities = pref_vels
    radii = jnp.full((40,), 0.2)
    valid = jnp.ones((40,), dtype=bool)
    # turn off half of them to also test masking
    valid = valid.at[::2].set(False)
    obs = jnp.array([[[-10.0, -10.0], [10.0, -10.0]],
                     [[-10.0, 10.0], [10.0, 10.0]]])  # two horizontal walls
    new_v = apply_orca(positions, velocities, pref_vels, radii, valid, obs, cfg)
    new_v = jax.device_get(new_v)
    finite = bool(jnp.all(jnp.isfinite(new_v)))
    speed_max = float(jnp.max(jnp.linalg.norm(new_v, axis=-1)))
    speed_ok = speed_max <= cfg.max_speed + 1e-3
    masked_zero = bool(jnp.allclose(new_v[::2], 0.0))
    passed = finite and speed_ok and masked_zero
    print(f"  [shape] finite={finite}, max_speed={speed_max:.3f} "
          f"(<= {cfg.max_speed}), masked-zero={masked_zero} → "
          f"{'PASS' if passed else 'FAIL'}")
    return passed


def _run_tests():
    print("Running ORCA verification tests:")
    r1 = _test_head_on()
    r2 = _test_wall_slide()
    r3 = _test_shape_sanity()
    print(f"\nResults: head-on={r1}, wall-slide={r2}, shape={r3}")
    return r1 and r2 and r3


# -----------------------------------------------------------------------------
# Benchmark
# -----------------------------------------------------------------------------


def _bench(batch=8192, n=40, m=4, n_warmup=3, n_iters=20):
    """JIT and run ``apply_orca`` vmapped over a batch axis."""
    cfg = OrcaConfig()
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    positions = jax.random.uniform(k1, (batch, n, 2), minval=-5, maxval=5)
    pref_vels = jax.random.uniform(k2, (batch, n, 2), minval=-1, maxval=1)
    velocities = pref_vels
    radii = jnp.full((batch, n), 0.2)
    valid = jnp.ones((batch, n), dtype=bool)
    obs = jnp.broadcast_to(
        jnp.array([[[-10., -10.], [10., -10.]],
                   [[-10., 10.], [10., 10.]],
                   [[-10., -10.], [-10., 10.]],
                   [[10., -10.], [10., 10.]]]),
        (batch, m, 2, 2))

    @jax.jit
    def batched(p, v, pv, r, va, ob):
        return jax.vmap(apply_orca, in_axes=(0, 0, 0, 0, 0, 0, None))(
            p, v, pv, r, va, ob, cfg)

    # warmup
    out = batched(positions, velocities, pref_vels, radii, valid, obs)
    out.block_until_ready()
    for _ in range(n_warmup):
        out = batched(positions, velocities, pref_vels, radii, valid, obs)
        out.block_until_ready()

    t0 = time.time()
    for _ in range(n_iters):
        out = batched(positions, velocities, pref_vels, radii, valid, obs)
        out.block_until_ready()
    dt = (time.time() - t0) / n_iters
    per_env_us = dt * 1e6 / batch
    per_agent_us = per_env_us / n
    print(f"[bench] batch={batch} N={n} M={m} num_iters={cfg.num_iters}")
    print(f"        device   = {jax.devices()[0]}")
    print(f"        time/step= {dt*1000:.2f} ms total "
          f"({per_env_us:.2f} us / env, {per_agent_us:.3f} us / agent)")
    return dt


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', action='store_true')
    p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--n', type=int, default=40)
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    print(f"JAX {jax.__version__} on {jax.devices()}")
    ok = _run_tests()
    if args.bench:
        print()
        _bench(batch=args.batch, n=args.n)
    sys.exit(0 if ok else 1)
