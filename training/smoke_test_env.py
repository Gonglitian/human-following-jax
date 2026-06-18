"""Smoke test for the new strict-paper env."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import jax
import jax.numpy as jnp
from env.crowd_follow_env import (
    EnvConfig, env_reset, env_step, GUIDING_PREFERENCE_DISTANCES,
)
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig

for stage in (1, 2):
    cfg = EnvConfig(stage=stage, human_num=(40 if stage == 1 else 30))
    state, obs = env_reset(jax.random.PRNGKey(0), cfg,
                           LidarConfig(), OgmConfig(), HumanConfig())
    print(f"--- stage={stage} ---")
    print(" pref_dist:", float(state.preference_distance))
    print(" pref_index:", int(state.pref_index))
    print(" robot_yaw0:", float(state.robot_yaw))
    print(" region_aabbs:", state.region_aabbs.shape)
    print(" human_radius range:", float(state.human_radius_arr.min()), float(state.human_radius_arr.max()))
    print(" human_v_pref range:", float(state.human_v_pref_arr.min()), float(state.human_v_pref_arr.max()))
    print(" target_recent_xy:", state.target_recent_xy.shape)
    print(" spatial_edges fill (last row):", float(obs['spatial_edges'][-1, 0]))
    print(" detected_human_num:", float(obs['detected_human_num'][0]))
    print(" following_preference:", float(obs['following_preference'][0, 0]))
    # try 5 steps with zero action
    s = state
    for i in range(5):
        s, obs2, r, d, info = env_step(
            jax.random.PRNGKey(1 + i), s, jnp.array([0.0, 0.0]),
            cfg, LidarConfig(), OgmConfig(), HumanConfig())
        print(f" step{i} r={float(r):.3f} done={bool(d)} "
              f"hcoll={bool(info['human_collision'])} bcoll={bool(info['box_collision'])} "
              f"tlost={bool(info['target_lost'])} tdist={float(info['target_dist']):.2f}")
        if bool(d):
            break
print("ALL_OK")
