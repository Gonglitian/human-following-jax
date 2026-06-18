"""One-shot unit smoke test for env_reset + env_step after the polygon/ORCA swap."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import jax, jax.numpy as jnp
from env.crowd_follow_env import EnvConfig, env_reset, env_step
from env.lidar import LidarConfig, OgmConfig
from env.human_dynamics import HumanConfig

cfg = EnvConfig(max_human_num=45, human_num=10)
lcfg = LidarConfig(n_rays=720)
ocfg = OgmConfig()
hcfg = HumanConfig()
key = jax.random.PRNGKey(0)
print('resetting...')
state, obs = env_reset(key, cfg, lcfg, ocfg, hcfg)
print('polygons', state.polygons.shape,
      'n_verts mean', float(state.n_verts.mean()),
      'valid', int(state.valid_polygons.sum()))
print('obstacle_segments', state.obstacle_segments.shape)
print('obs keys', sorted(obs.keys()))
print('initial Phi', float(state.prev_potential))

ks = jax.random.PRNGKey(1)
for i in range(5):
    ns, no, r, d, info = env_step(ks, state, jnp.array([0.5, 0.2]),
                                  cfg, lcfg, ocfg, hcfg)
    print('step %d: reward=%+.4f done=%s min_h=%.2f min_o=%.2f td=%.2f' % (
        i, float(r), bool(d),
        float(info['min_human_dist']),
        float(info['min_obs_dist']),
        float(info['target_dist'])))
    state = ns
    ks, _ = jax.random.split(ks)

# vmap over 16 envs
keys = jax.random.split(jax.random.PRNGKey(42), 16)
vstate, vobs = jax.vmap(env_reset, in_axes=(0, None, None, None, None))(
    keys, cfg, lcfg, ocfg, hcfg)
print('vmap reset OK, vstate.polygons', vstate.polygons.shape)
acts = jnp.zeros((16, 2))
step_keys = jax.random.split(jax.random.PRNGKey(7), 16)
v2, vobs2, vr, vd, vinfo = jax.vmap(env_step, in_axes=(0, 0, 0, None, None, None, None))(
    step_keys, vstate, acts, cfg, lcfg, ocfg, hcfg)
print('vmap step OK, rewards range [%.3f, %.3f] dones=%d' % (
    float(vr.min()), float(vr.max()), int(vd.sum())))
print('unit OK')
