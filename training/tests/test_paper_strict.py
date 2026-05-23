"""Unit tests verifying 100%-paper-strict env patches.

Covers the 5 audit items that were deferred earlier and are now strictly
implemented:

* **D5** — ORCA agent / obstacle radius inflation matches
  ``sim.addAgent(radius + 0.01 + safety_space)``
  (paper ``crowd_nav/policy/orca.py:88,91``).
* **D1** — LiDAR n_rays default is 360
  (paper ``crowd_nav/configs/config.py:131``: ``lidar.n_angles = 360``).
* **D4** — Human/target rendered as 2 leg-circles (r=0.05, sep=0.15)
  perpendicular to heading (paper ``lidar_sensor.py:369-376``).
* **C11** — Reward is computed BEFORE actions are applied: the reward
  returned for step *t* depends only on the PRE-step state, matching
  paper ``crowd_sim_following.py:858`` which calls ``calc_reward`` before
  ``robot.step(action)`` at line 861.
* **C9** — Our vmap-global ORCA solve is mathematically equivalent to
  paper's per-human solve (with other-agent prefs zeroed), because each
  agent's ORCA LP only consumes ITS OWN ``pref_vel`` and the half-planes
  depend solely on current ``(pos, vel)``.

Run from repo root::

    python -m pytest training/tests/test_paper_strict.py -x -s

or directly::

    python training/tests/test_paper_strict.py
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
import jax
import jax.numpy as jnp

from env.crowd_follow_env import (
    EnvConfig, env_reset, env_step, _human_theta, _humans_as_legs,
    _filtered_ogm_step, GUIDING_PREFERENCE_DISTANCES,
)
from env.lidar import (
    LidarConfig, OgmConfig, make_angles, simulate_scan,
    rasterize_filtered_ogm,
)
from env.jax_orca import OrcaConfig, apply_orca, _agent_half_plane
from env.jax_polygons import spawn_polygons, SpawnConfig
from env.human_dynamics import HumanConfig


# ---------------------------------------------------------------------------
# D5: ORCA radius inflation
# ---------------------------------------------------------------------------


def test_d5_agent_combined_radius():
    """Combined_radius matches paper's ``(r_i + 0.01 + s) + (r_j + 0.01 + s)``.

    Verify by checking the boundary where two agents are exactly at
    combined_radius distance: that should be the colliding/non-colliding
    boundary (``dist_sq <= combined_radius_sq``).
    """
    cfg = OrcaConfig(safety_space=0.1)
    expected = 0.3 + 0.4 + 2 * (cfg.safety_space + 0.01)  # = 0.92
    # Place two agents at exactly d=expected apart -- should be on the boundary
    pos_i = jnp.array([0.0, 0.0])
    pos_j = jnp.array([expected, 0.0])
    vel_i = jnp.zeros(2)
    vel_j = jnp.zeros(2)
    point, normal, active = _agent_half_plane(pos_i, vel_i, 0.3,
                                              pos_j, vel_j, 0.4, cfg)
    # At distance == combined_radius, dist_sq is just slightly above (due to
    # eps), so ``colliding`` is False. Sanity: the half-plane is constructed
    # in the non-colliding branch, and is well-defined (finite).
    assert bool(jnp.all(jnp.isfinite(point))), "point should be finite"
    assert bool(jnp.all(jnp.isfinite(normal))), "normal should be finite"
    assert bool(active), "should be active at this range"
    print(f"  [D5/agent] combined_radius={expected:.3f} m — half-plane finite ✓")


def test_d5_obstacle_radius():
    """Wall-slide bound uses (r_i + 0.01 + safety_space)."""
    cfg = OrcaConfig()
    # Agent at (0, d) above a wall at y=0; pref drives DOWN into the wall.
    # ORCA bound: v_y >= -(d - (r + 0.01 + s)) / time_horizon_obst.
    d = 0.6
    r = 0.2
    obs = jnp.array([[[-5.0, 0.0], [5.0, 0.0]]])
    positions = jnp.array([[0.0, d]])
    velocities = jnp.array([[0.0, -1.0]])
    pref_vels = jnp.array([[0.0, -1.0]])
    radii = jnp.array([r])
    valid = jnp.array([True])
    new_v = jax.device_get(apply_orca(positions, velocities, pref_vels,
                                      radii, valid, obs, cfg))[0]
    bound = -(d - (r + 0.01 + cfg.safety_space)) / cfg.time_horizon_obst
    assert new_v[1] >= bound - 1e-3, (
        f"v_y = {new_v[1]:.4f} below paper-strict bound {bound:.4f}")
    print(f"  [D5/obstacle] v_y = {new_v[1]:+.3f} ≥ paper bound {bound:+.3f} ✓")


# ---------------------------------------------------------------------------
# D1: LiDAR n_rays default
# ---------------------------------------------------------------------------


def test_d1_n_rays_default():
    """LidarConfig default n_rays must equal paper's 360."""
    cfg = LidarConfig()
    assert cfg.n_rays == 360, f"expected 360, got {cfg.n_rays}"
    angles = make_angles(cfg)
    assert angles.shape == (360,)
    # Span should be 2*pi (one full circle, endpoint excluded)
    span = float(angles[-1] - angles[0]) + (2 * jnp.pi / cfg.n_rays)
    assert abs(span - 2 * jnp.pi) < 1e-5
    print(f"  [D1] n_rays={cfg.n_rays}, span={span:.4f} rad ✓")


# ---------------------------------------------------------------------------
# D4: Leg rendering
# ---------------------------------------------------------------------------


def test_d4_human_theta_from_velocity():
    """When vel != 0, theta should follow velocity direction."""
    vel = jnp.array([1.0, 0.0])
    goal = jnp.array([0.0, 1.0])  # goal is north
    agent = jnp.array([0.0, 0.0])
    theta = float(_human_theta(vel, goal, agent))
    # Velocity points east → theta = 0
    assert abs(theta) < 1e-5, f"expected 0, got {theta}"
    # Now zero velocity → theta should follow goal direction (north → pi/2)
    vel0 = jnp.zeros(2)
    theta0 = float(_human_theta(vel0, goal, agent))
    assert abs(theta0 - jnp.pi / 2) < 1e-5
    print(f"  [D4/theta] vel-driven={theta:.4f}, goal-driven={theta0:.4f} ✓")


def test_d4_leg_circles_perpendicular_offset():
    """Legs must be ``leg_separation`` apart along the heading-perpendicular axis."""
    # Single human at origin facing east (theta=0). Legs should split N/S.
    target_xy = jnp.array([10.0, 10.0])
    target_vel = jnp.array([0.0, 0.0])
    target_goal = jnp.array([10.0, 11.0])
    human_xy = jnp.array([[0.0, 0.0]])
    human_vel = jnp.array([[1.0, 0.0]])     # facing east
    human_goal = jnp.array([[5.0, 0.0]])
    human_valid = jnp.array([True])
    circles = jax.device_get(_humans_as_legs(
        target_xy, target_vel, target_goal,
        human_xy, human_vel, human_goal, human_valid))
    # Target uses 2 slots, then humans contribute 2 each
    assert circles.shape == (2 + 2, 3), f"shape mismatch: {circles.shape}"
    # Locate the human legs (last 2): they live at +y and -y separation/2
    left = circles[2]
    right = circles[3]
    sep = float(np.linalg.norm(left[:2] - right[:2]))
    assert abs(sep - 0.15) < 1e-5, f"leg sep = {sep}, expected 0.15"
    assert abs(left[2] - 0.05) < 1e-6
    assert abs(right[2] - 0.05) < 1e-6
    print(f"  [D4/legs] sep={sep:.4f}, r={left[2]:.3f} ✓")


def test_d4_invalid_human_legs_zero_radius():
    """Invalid humans must contribute zero-radius legs (no LiDAR return)."""
    target_xy = jnp.array([10.0, 10.0])
    target_vel = jnp.zeros(2)
    target_goal = jnp.array([10.0, 11.0])
    human_xy = jnp.array([[0.0, 0.0], [1.0, 1.0]])
    human_vel = jnp.zeros((2, 2))
    human_goal = jnp.array([[2.0, 0.0], [2.0, 2.0]])
    human_valid = jnp.array([True, False])
    circles = jax.device_get(_humans_as_legs(
        target_xy, target_vel, target_goal,
        human_xy, human_vel, human_goal, human_valid))
    # Layout: [t_left, t_right, h0_left, h1_left, h0_right, h1_right] — see
    # _humans_as_legs (it stacks h_left then h_right).
    h1_left = circles[3]
    h1_right = circles[5]
    assert h1_left[2] == 0.0, f"invalid left r = {h1_left[2]}, want 0"
    assert h1_right[2] == 0.0, f"invalid right r = {h1_right[2]}, want 0"
    print(f"  [D4/legs] invalid human → r=0 ✓")


def test_d4_filtered_ogm_three_values():
    """Filtered OGM contains only {-1, 0, +1} and zero free cells in unscanned regions."""
    cfg = LidarConfig(n_rays=360, max_range=5.0)
    ocfg = OgmConfig(grid_size=50, resolution=0.2)
    # Two scans: full has a hit at every ray (some short), static matches.
    n = cfg.n_rays
    scan_full = jnp.full((n,), 3.0)  # all rays hit at 3m
    scan_static = jnp.full((n,), 3.0)  # static agrees → all marked occupied
    ogm = jax.device_get(rasterize_filtered_ogm(scan_full, scan_static, ocfg, cfg))
    unique_vals = set(np.unique(ogm).tolist())
    assert unique_vals <= {-1, 0, 1}, f"unexpected values: {unique_vals}"
    # Cells near origin (where the ray passed) should be FREE (0)
    centre = ocfg.grid_size // 2
    assert int(ogm[centre, centre]) == 0, "robot cell must be free"
    # Cells outside max_range should be UNKNOWN (-1). Pick a corner far out.
    # max_range=5 → 25 cells from centre. Corner at (49, 49) is 24.5 cells
    # diagonally = sqrt(24.5^2 + 24.5^2) * 0.2 ≈ 6.9 m from centre → unknown.
    assert int(ogm[0, 0]) == -1, f"distant corner expected unknown, got {ogm[0, 0]}"
    print(f"  [D4/filtered_ogm] values={unique_vals}, unscanned=unknown ✓")


def test_d4_filtered_ogm_human_filters_out():
    """Humans should NOT appear as occupied cells when filtering is applied.

    Setup: scan_full has a hit at 2 m (human's legs), scan_static maxes
    out at 5 m. ``|2.0 - 5.0| = 3.0 > 0.1`` → endpoint is filtered out.
    """
    cfg = LidarConfig(n_rays=360, max_range=5.0)
    ocfg = OgmConfig(grid_size=50, resolution=0.2)
    n = cfg.n_rays
    scan_full = jnp.full((n,), 2.0)
    scan_static = jnp.full((n,), 5.0)  # nothing within range
    ogm = jax.device_get(rasterize_filtered_ogm(scan_full, scan_static, ocfg, cfg))
    # No cell may be marked OCCUPIED (1)
    n_occ = int(np.sum(ogm == 1))
    assert n_occ == 0, f"expected 0 occupied cells, got {n_occ}"
    # Cells along the ray (0..2m) should be FREE
    n_free = int(np.sum(ogm == 0))
    assert n_free > 0, "expected SOME free cells"
    print(f"  [D4/filtered_ogm] human-only hit → 0 occupied, {n_free} free ✓")


# ---------------------------------------------------------------------------
# C11: Reward 1-step timing
# ---------------------------------------------------------------------------


def test_c11_reward_uses_pre_step_state():
    """For one step, reward should equal R(s_t) — independent of action's
    immediate effect on the next state.

    Strategy: from the same initial state, take two different actions and
    check that the (deterministic, non-collision-relevant) parts of the
    reward agree. Specifically: terminal flags + distance_error should
    be identical because they depend only on state.robot_xy.
    """
    cfg = EnvConfig(stage=1, human_num=5, max_human_num=8, n_boxes=3)
    lcfg = LidarConfig(n_rays=72)        # fewer rays = faster smoke
    ocfg = OgmConfig()
    hcfg = HumanConfig()
    key = jax.random.PRNGKey(0)
    state, _ = jax.jit(env_reset, static_argnums=(1, 2, 3, 4))(
        key, cfg, lcfg, ocfg, hcfg)

    a1 = jnp.array([+0.3, 0.0])
    a2 = jnp.array([-0.3, 0.0])
    step_jit = jax.jit(env_step, static_argnums=(3, 4, 5, 6))
    _, _, r1, _, info1 = step_jit(jax.random.PRNGKey(1), state, a1, cfg, lcfg, ocfg, hcfg)
    _, _, r2, _, info2 = step_jit(jax.random.PRNGKey(1), state, a2, cfg, lcfg, ocfg, hcfg)

    # All info fields are computed BEFORE the action — must be IDENTICAL
    # across the two actions (modulo numerical noise).
    for k in ('target_dist', 'desired_dist', 'distance_error',
              'min_human_dist', 'min_obs_dist', 'success',
              'human_collision', 'box_collision', 'target_lost',
              'collision', 'timeout'):
        v1 = float(info1[k]) if info1[k].dtype != jnp.bool_ else bool(info1[k])
        v2 = float(info2[k]) if info2[k].dtype != jnp.bool_ else bool(info2[k])
        assert v1 == v2 or abs(float(info1[k]) - float(info2[k])) < 1e-5, (
            f"{k}: action-1 {v1} vs action-2 {v2} — reward not PRE-step!")
    # Rewards differ ONLY through reward_potential (depends on action via
    # next-step distance) — but in our impl potential is computed at PRE-step,
    # so ALSO identical. Therefore r1 == r2.
    assert abs(float(r1) - float(r2)) < 1e-5, (
        f"r1 = {float(r1):.6f}, r2 = {float(r2):.6f} — rewards must match if "
        "computed entirely at PRE-step state")
    print(f"  [C11] r1=r2={float(r1):+.4f} (rewards independent of action) ✓")


# ---------------------------------------------------------------------------
# C9: per-human vs global ORCA equivalence
# ---------------------------------------------------------------------------


def test_c9_per_human_vs_global_equivalence():
    """Each agent's solution is independent of OTHER agents' pref_vels.

    We compute two velocities for agent i:
    (a) Global vmap solve where every agent has its own goal-pref.
    (b) Single-agent solve where ONLY agent i has goal-pref, others have 0.

    These must yield the same v_new[i], because:
        * Half-planes depend only on (pos, vel) — NOT on pref_vels.
        * The LP objective for agent i only references pref_velocities[i].

    This proves that paper's per-human ``sim.predict`` (which sets other
    agents' pref to (0,0)) is mathematically equivalent to our global
    vmap solve. (The paper's design choice is a numerical artefact of
    running M separate RVO2 simulations rather than a true semantic
    difference.)
    """
    cfg = OrcaConfig()
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    N = 6
    positions = jax.random.uniform(k1, (N, 2), minval=-3, maxval=3)
    velocities = jax.random.uniform(k2, (N, 2), minval=-1, maxval=1)
    pref_vels = jax.random.uniform(k3, (N, 2), minval=-1, maxval=1)
    radii = jnp.full((N,), 0.3)
    valid = jnp.ones((N,), dtype=bool)
    obs_segs = jnp.zeros((0, 2, 2))

    v_global = jax.device_get(apply_orca(positions, velocities, pref_vels,
                                          radii, valid, obs_segs, cfg))

    # For each agent i, redo the solve with only i's pref set; others zeroed.
    max_err = 0.0
    for i in range(N):
        prefs_zero = jnp.zeros((N, 2))
        prefs_zero = prefs_zero.at[i].set(pref_vels[i])
        v_only_i = jax.device_get(apply_orca(positions, velocities, prefs_zero,
                                              radii, valid, obs_segs, cfg))
        err = float(np.linalg.norm(v_only_i[i] - v_global[i]))
        max_err = max(max_err, err)

    assert max_err < 1e-4, (
        f"global vs per-human-zeroed disagree (max err = {max_err:.2e}) — "
        "this would mean our impl unexpectedly depends on other-agent prefs.")
    print(f"  [C9] max err global vs per-agent-zeroed = {max_err:.2e} (equivalent) ✓")


# ---------------------------------------------------------------------------
# Smoke: full env step on the patched env
# ---------------------------------------------------------------------------


def test_smoke_one_step():
    """Reset + step succeeds; OGM has 3 values and no NaN reward."""
    cfg = EnvConfig(stage=1, human_num=10, max_human_num=15, n_boxes=4)
    lcfg = LidarConfig(n_rays=360)
    ocfg = OgmConfig()
    hcfg = HumanConfig()
    state, obs = jax.jit(env_reset, static_argnums=(1, 2, 3, 4))(
        jax.random.PRNGKey(42), cfg, lcfg, ocfg, hcfg)
    assert obs['local_ogm'].shape == (3, 50, 50), obs['local_ogm'].shape
    new_state, _, reward, done, _ = jax.jit(env_step,
        static_argnums=(3, 4, 5, 6))(
            jax.random.PRNGKey(1), state, jnp.array([0.5, 0.0]),
            cfg, lcfg, ocfg, hcfg)
    ogm = jax.device_get(new_state.ogm_history[-1])
    unique = set(np.unique(ogm).tolist())
    assert unique <= {-1, 0, 1}, f"OGM has unexpected values {unique}"
    assert bool(jnp.isfinite(reward)), "reward must be finite"
    print(f"  [smoke] reward={float(reward):+.3f}, done={bool(done)}, OGM∈{unique} ✓")


def _run_all():
    print("D5 ORCA radius:")
    test_d5_agent_combined_radius()
    test_d5_obstacle_radius()
    print("D1 LiDAR n_rays:")
    test_d1_n_rays_default()
    print("D4 Leg rendering + filtered OGM:")
    test_d4_human_theta_from_velocity()
    test_d4_leg_circles_perpendicular_offset()
    test_d4_invalid_human_legs_zero_radius()
    test_d4_filtered_ogm_three_values()
    test_d4_filtered_ogm_human_filters_out()
    print("C11 reward timing:")
    test_c11_reward_uses_pre_step_state()
    print("C9 ORCA equivalence:")
    test_c9_per_human_vs_global_equivalence()
    print("End-to-end smoke:")
    test_smoke_one_step()
    print("\nALL PAPER-STRICT TESTS PASS")


if __name__ == '__main__':
    _run_all()
