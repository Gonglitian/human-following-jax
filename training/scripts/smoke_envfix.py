"""Smoke-test the FIX1 (neighbor_dist) + FIX2 (human re-goal) env changes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
import jax, jax.numpy as jnp
from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig

cfg = EnvConfig(human_num=30); lc = LidarConfig(); oc = OgmConfig(); hc = HumanConfig()
ks = jax.random.split(jax.random.PRNGKey(0), 8)
st, ob = jax.vmap(env_reset, in_axes=(0, None, None, None, None))(ks, cfg, lc, oc, hc)
print("reset OK; orca_neighbor_dist sample =", [float(x) for x in st.orca_neighbor_dist[:4]])
assert st.orca_neighbor_dist.shape == (8,)
g0 = st.human_goal.copy()
for i in range(8):
    a = jnp.zeros((8, 2))
    kk = jax.random.split(jax.random.PRNGKey(i + 1), 8)
    st, ob, r, d, info = jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(kk, st, a, cfg, lc, oc, hc)
print("step OK; human_goal", st.human_goal.shape, "reward", r.shape, "done", d.shape)
print("any human re-goaled vs reset:", bool((st.human_goal != g0).any()))
print("SMOKE_OK")
