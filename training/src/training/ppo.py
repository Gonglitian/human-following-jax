"""All-on-GPU PPO training loop (PureJaxRL-style).

The entire training loop — env rollouts, GAE, multi-epoch minibatch updates,
optimizer step — is JIT-compiled into a single XLA program with ``jax.lax.scan``.
This means there's zero Python overhead per step once the loop is launched.

Hyperparams default to match the original ``arguments.py``:
  num_processes = 128
  num_steps = 30        (rollout length)
  ppo_epoch = 5
  num_mini_batch = 8
  clip_param = 0.02     (small — matches paper's settings)
  value_loss_coef = 0.5
  entropy_coef = 0.0
  lr = 4e-5
  gamma = 0.99
  gae_lambda = 0.95
"""

from __future__ import annotations

from typing import NamedTuple, Any, Optional

import jax
import jax.numpy as jnp
import optax


class PPOConfig(NamedTuple):
    num_envs: int = 128
    num_steps: int = 30
    total_timesteps: int = 5_000_000
    ppo_epoch: int = 5
    num_mini_batch: int = 8
    clip_param: float = 0.02
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.0
    lr: float = 4e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.1   # paper arguments.py:108-112


class Rollout(NamedTuple):
    obs: Any            # pytree of (T, B, ...)
    actions: jax.Array  # (T, B, A)
    log_probs: jax.Array  # (T, B)
    values: jax.Array   # (T, B)
    rewards: jax.Array  # (T, B)
    dones: jax.Array    # (T, B)


# ----- Distribution helpers -----------------------------------------------------
def gaussian_log_prob(mean, log_std, action):
    """Log prob of multivariate diagonal Gaussian. ``mean, action: (..., A)``."""
    std = jnp.exp(log_std)
    z = (action - mean) / std
    return (-0.5 * jnp.sum(z ** 2, axis=-1)
            - jnp.sum(log_std, axis=-1)
            - 0.5 * action.shape[-1] * jnp.log(2 * jnp.pi))


def sample_action(key, mean, log_std):
    """Sample action from diagonal Gaussian; return (action, log_prob)."""
    eps = jax.random.normal(key, mean.shape)
    action = mean + jnp.exp(log_std) * eps
    log_prob = gaussian_log_prob(mean, log_std, action)
    return action, log_prob


def gaussian_kl(mu_q, log_std_q, mu_p, log_std_p):
    """KL(q || p) for diagonal Gaussians (per-sample, summed over action dims).

    Closed form:
        KL = Σᵢ [log(σ_p_i/σ_q_i) + (σ_q_i² + (μ_q_i - μ_p_i)²) / (2 σ_p_i²) - 0.5]

    Inputs broadcast over leading batch dims; output has those dims minus the
    last (action) axis. Used by stage-2 meta-policy distillation: q is the
    meta policy's action distribution, p is the matching guiding policy's.
    """
    var_q = jnp.exp(2.0 * log_std_q)
    var_p = jnp.exp(2.0 * log_std_p)
    return ((log_std_p - log_std_q)
            + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p)
            - 0.5).sum(axis=-1)


def diversity_loss(apply_fn, params, obs, key, pref_key='following_preference',
                   sigma_pref: float = 0.5, alpha: float = 0.2):
    """D³PO-style diversity regularizer for preference-conditioned policies.

    Reference: "Preference Conditioned Multi-Objective RL: Decomposed,
    Diversity-Driven Policy Optimization" (arXiv 2602.07764, NeurIPS 2026).

    The loss enforces that the action-distribution distance between two
    forward passes with the SAME state but DIFFERENT preferences is
    PROPORTIONAL to the L1 distance between those preferences:

        L_div = E_t [(KL(π(·|s_t, ω) || π(·|s_t, ω')) - α·|ω - ω'|)²]

    Adding this to the actor loss prevents preference mode collapse — the
    failure mode where 5 different preferences all map to the same action.

    With our fixed log_std=0 (constant_std=True), KL collapses to
    ||μ_a - μ_b||² / 2 — pure mean-distance.

    Args:
        apply_fn: model.apply.
        params: current policy params.
        obs: minibatch obs dict (contains ``pref_key``).
        key: PRNG for distractor sampling.
        pref_key: obs key for the preference scalar.
        sigma_pref: std of Gaussian noise added to current pref to form a
                    distractor preference. 0.5 covers ~1/4 of [-2, 2] range.
        alpha: target slope KL/|Δω|. Larger → encourages stronger
               preference-action sensitivity. 0.2 means a Δpref of 1
               should produce ||Δμ||² ≈ 0.4 → ||Δμ|| ≈ 0.63 m/s diff.
    """
    pref = obs[pref_key]                                       # (B, 1, 1)
    noise = jax.random.normal(key, pref.shape) * sigma_pref
    pref_distractor = pref + noise
    obs_distractor = dict(obs)
    obs_distractor[pref_key] = pref_distractor

    _, mu_a, ls_a = apply_fn(params, obs)
    _, mu_b, ls_b = apply_fn(params, obs_distractor)
    kl = gaussian_kl(mu_a, ls_a, mu_b, ls_b)                   # (B,)
    target = alpha * jnp.abs(pref - pref_distractor).reshape(kl.shape)
    return jnp.mean((kl - target) ** 2)


# ----- GAE --------------------------------------------------------------------
def compute_gae(rewards, values, dones, last_value, cfg: PPOConfig):
    """Generalised Advantage Estimation.

    All inputs ``(T, B)`` except ``last_value: (B,)``.
    Returns advantages ``(T, B)`` and returns ``(T, B)``.
    """
    T = rewards.shape[0]
    advantages = jnp.zeros_like(rewards)
    gae = jnp.zeros(rewards.shape[1])
    # We reverse-scan over time
    def body(carry, x):
        gae, next_value = carry
        rew, val, done = x
        not_done = 1.0 - done.astype(jnp.float32)
        delta = rew + cfg.gamma * next_value * not_done - val
        gae = delta + cfg.gamma * cfg.gae_lambda * not_done * gae
        return (gae, val), gae

    (gae_final, _), advantages = jax.lax.scan(
        body, (gae, last_value), (rewards, values, dones), reverse=True
    )
    returns = advantages + values
    return advantages, returns


# ----- PPO loss ---------------------------------------------------------------
def ppo_loss(params, apply_fn, obs, action, old_log_prob, advantage, ret,
             value_old, cfg: PPOConfig):
    """Standard PPO clipped objective."""
    value, mean, log_std = apply_fn(params, obs)
    value = value.squeeze(-1)
    log_prob = gaussian_log_prob(mean, log_std, action)
    ratio = jnp.exp(log_prob - old_log_prob)
    surrogate1 = ratio * advantage
    surrogate2 = jnp.clip(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantage
    policy_loss = -jnp.mean(jnp.minimum(surrogate1, surrogate2))

    # Value loss (clipped — match original ppo behavior)
    value_clipped = value_old + jnp.clip(value - value_old, -cfg.clip_param, cfg.clip_param)
    value_loss1 = (value - ret) ** 2
    value_loss2 = (value_clipped - ret) ** 2
    value_loss = 0.5 * jnp.mean(jnp.maximum(value_loss1, value_loss2))

    # Entropy of diagonal Gaussian: H = 0.5*A*(1 + log(2π)) + Σᵢ log(σᵢ)
    # (independent of batch since log_std is a shared parameter)
    A = action.shape[-1]
    entropy = 0.5 * A * (1.0 + jnp.log(2.0 * jnp.pi)) + jnp.sum(log_std)

    total = policy_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy
    return total, (policy_loss, value_loss, entropy)


# ----- Rollout collection ------------------------------------------------------
def collect_rollout(env_step_fn, env_reset_fn, apply_fn, params, state, obs,
                    key, cfg: PPOConfig):
    """Roll out ``cfg.num_steps`` steps across ``cfg.num_envs`` parallel envs.

    ``env_step_fn(key, state, action)`` and ``env_reset_fn(key)`` must be
    pre-vmap'd and jit'd by caller. Auto-resets done envs.

    Returns ``(new_state, new_obs, key, rollout)`` where ``rollout`` is a
    ``Rollout`` pytree of shape ``(T, B, ...)``.
    """
    def body(carry, _):
        state, obs, key = carry
        key, k_action, k_step, k_reset = jax.random.split(key, 4)

        # Policy forward
        value, mean, log_std = apply_fn(params, obs)
        value = value.squeeze(-1)  # (B,)

        # Sample action — log_std is shared across batch, so don't vmap over it
        action_key = jax.random.split(k_action, cfg.num_envs)
        actions, log_probs = jax.vmap(sample_action, in_axes=(0, 0, None))(
            action_key, mean, log_std
        )

        # Env step (vmapped + jit'd by caller)
        step_keys = jax.random.split(k_step, cfg.num_envs)
        state, next_obs, reward, done, info = env_step_fn(state, step_keys, actions)

        # Auto-reset done envs
        reset_keys = jax.random.split(k_reset, cfg.num_envs)
        reset_state, reset_obs = env_reset_fn(reset_keys)
        # Where done, replace state/obs with reset
        state = jax.tree_util.tree_map(
            lambda new, reset: jnp.where(done.reshape(-1, *([1] * (new.ndim - 1))),
                                         reset, new),
            state, reset_state
        )
        next_obs = jax.tree_util.tree_map(
            lambda new, reset: jnp.where(done.reshape(-1, *([1] * (new.ndim - 1))),
                                         reset, new),
            next_obs, reset_obs
        )

        per_step = (obs, actions, log_probs, value, reward, done)
        return (state, next_obs, key), per_step

    (final_state, final_obs, key), per_steps = jax.lax.scan(
        body, (state, obs, key), None, length=cfg.num_steps
    )
    obs_T, actions_T, log_probs_T, values_T, rewards_T, dones_T = per_steps
    rollout = Rollout(obs=obs_T, actions=actions_T, log_probs=log_probs_T,
                      values=values_T, rewards=rewards_T, dones=dones_T)
    return final_state, final_obs, key, rollout


# ----- Train step --------------------------------------------------------------
def update_minibatch(opt_state, params, apply_fn, optimizer, batch, cfg,
                     mb_key=None,
                     axis_name: Optional[str] = None,
                     aux_loss_fn=None):
    """One gradient step on a minibatch.

    If ``axis_name`` is set (data-parallel pmap), the per-device gradients are
    all-reduced via ``jax.lax.pmean`` before the optimizer step, so every
    replica applies the global mean gradient and stays bit-identical.

    ``aux_loss_fn(params, obs, key) -> scalar`` is an optional additional
    loss term (KL distillation, diversity, etc.) folded into the PPO loss
    via a single value_and_grad so the joint gradient is correct. The
    per-minibatch key ``mb_key`` lets the closure draw fresh random samples
    (e.g. distractor preferences for the D³PO diversity term).
    """
    obs, action, old_log_prob, advantage, ret, value_old = batch

    def _total_loss(p):
        l, aux = ppo_loss(p, apply_fn, obs, action, old_log_prob, advantage, ret, value_old, cfg)
        if aux_loss_fn is not None:
            l = l + aux_loss_fn(p, obs, mb_key)
        return l, aux

    (loss, aux), grads = jax.value_and_grad(_total_loss, has_aux=True)(params)
    if axis_name is not None:
        grads = jax.lax.pmean(grads, axis_name=axis_name)
        loss = jax.lax.pmean(loss, axis_name=axis_name)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss, aux


def ppo_update(params, opt_state, apply_fn, optimizer, rollout, last_value, cfg, key,
               axis_name: Optional[str] = None,
               aux_loss_fn=None):
    """One PPO update phase: compute GAE then ppo_epoch × num_mini_batch grad steps.

    ``key`` seeds the per-epoch minibatch shuffle. Caller MUST advance the key
    each PPO update (was previously hard-coded ``PRNGKey(0)``).

    If ``axis_name`` is set, advantages are normalized using the cross-device
    mean/var (via pmean) so all replicas use the same normalization, and
    gradients are all-reduced inside ``update_minibatch``.
    """
    advantages, returns = compute_gae(
        rollout.rewards, rollout.values, rollout.dones, last_value, cfg
    )
    # Normalize advantages across all (T, B) — and across devices when pmap'd
    if axis_name is not None:
        adv_mean = jax.lax.pmean(advantages.mean(), axis_name)
        adv_sqmean = jax.lax.pmean((advantages ** 2).mean(), axis_name)
        adv_std = jnp.sqrt(jnp.maximum(adv_sqmean - adv_mean ** 2, 0.0))
        advantages = (advantages - adv_mean) / (adv_std + 1e-5)
    else:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

    T, B = rollout.rewards.shape
    N = T * B

    # Flatten (T, B, ...) → (T*B, ...)
    def flat(x):
        return x.reshape(N, *x.shape[2:])

    obs_flat = jax.tree_util.tree_map(flat, rollout.obs)
    actions_flat = flat(rollout.actions)
    log_probs_flat = flat(rollout.log_probs)
    values_flat = flat(rollout.values)
    advantages_flat = flat(advantages)
    returns_flat = flat(returns)

    mb_size = N // cfg.num_mini_batch

    def epoch_body(carry, _):
        params, opt_state, key = carry
        key, kshuf, kdiv = jax.random.split(key, 3)
        perm = jax.random.permutation(kshuf, N)
        # Make mini-batches
        def mb_body(carry, mb_idx):
            params, opt_state = carry
            idx = jax.lax.dynamic_slice(perm, (mb_idx * mb_size,), (mb_size,))
            batch = (
                jax.tree_util.tree_map(lambda x: x[idx], obs_flat),
                actions_flat[idx],
                log_probs_flat[idx],
                advantages_flat[idx],
                returns_flat[idx],
                values_flat[idx],
            )
            mb_key = jax.random.fold_in(kdiv, mb_idx)
            params, opt_state, loss, aux = update_minibatch(
                opt_state, params, apply_fn, optimizer, batch, cfg,
                mb_key=mb_key, axis_name=axis_name,
                aux_loss_fn=aux_loss_fn,
            )
            return (params, opt_state), (loss, aux)
        (params, opt_state), out = jax.lax.scan(
            mb_body, (params, opt_state), jnp.arange(cfg.num_mini_batch)
        )
        return (params, opt_state, key), out

    (params, opt_state, _), epoch_out = jax.lax.scan(
        epoch_body, (params, opt_state, key), None, length=cfg.ppo_epoch
    )
    losses, aux = epoch_out
    return params, opt_state, losses.mean(), aux


def make_train(env_reset, env_step, apply_fn, cfg: PPOConfig,
               axis_name: Optional[str] = None,
               guiding_params=None, kl_weight: float = 0.0,
               diversity_weight: float = 0.0,
               diversity_alpha: float = 0.2,
               diversity_sigma: float = 0.5):
    """Build the full jitted train function.

    ``env_reset(keys)`` and ``env_step(state, keys, actions)`` should already
    be vmapped + jitted by caller (over the batch of cfg.num_envs *per device*).

    If ``axis_name`` is set, the returned train function is meant to be wrapped
    in ``jax.pmap(train, axis_name=axis_name)`` for data-parallel training over
    multiple devices: per-replica gradients are all-reduced inside
    ``update_minibatch``, advantages are normalized with cross-device stats,
    and the per-update (mean_reward, mean_loss) scalars are pmean'd so the
    history returned by all replicas is identical.

    Returns a function ``train(init_params, init_state, init_obs, key, n_updates)``
    that runs n_updates rollout+update cycles and returns the final params +
    a list of (mean_reward, loss).
    """
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.lr, eps=1e-5),
    )

    # Combined aux loss closure (KL distillation + D³PO diversity).
    use_kl = guiding_params is not None and kl_weight > 0.0
    use_div = diversity_weight > 0.0

    if use_kl or use_div:
        def _aux_loss_fn(params, obs, key):
            total = jnp.float32(0.0)
            if use_kl:
                # Grouped KL distillation (paper faithful): guiding_params is a
                # tree-stacked pytree of the 5 discrete-preference guiding nets
                # (leading axis 5). Each sample is distilled against the guiding
                # net matching its OWN discrete preference. Mirrors original
                # ppo_meta_guided.py grouped-KL (per-preference masked KL).
                _, mu_m, log_std_m = apply_fn(params, obs)

                def _one_guiding(gp):
                    _, mu_g, ls_g = apply_fn(gp, obs)
                    return mu_g, ls_g
                mu_g_all, ls_g_all = jax.vmap(_one_guiding)(guiding_params)  # (5,B,A)
                B = mu_m.shape[0]
                # following_preference ∈ {-2..2} → guiding index {0..4}.
                pref = obs['following_preference'].reshape(B)
                gidx = jnp.clip(jnp.round(pref + 2.0), 0, 4).astype(jnp.int32)
                rows = jnp.arange(B)
                mu_g = mu_g_all[gidx, rows]    # (B,A) — per-sample matched guiding mean
                # log_std is a FIXED constant (shape (A,), constant_std=True) and
                # identical across all nets, so use it directly (no per-sample
                # gather — ls_g_all is (5,A), not (5,B,A)).
                log_std_g = ls_g_all[0]        # (A,)
                total = total + kl_weight * gaussian_kl(
                    mu_m, log_std_m, mu_g, log_std_g).mean()
            if use_div:
                # V14: preference mode-collapse fix per D³PO (arXiv 2602.07764).
                # Forces policy's action-distribution distance between two prefs
                # to be proportional to L1 preference distance — prevents the
                # collapse where 5 prefs map to the same action.
                total = total + diversity_weight * diversity_loss(
                    apply_fn, params, obs, key,
                    sigma_pref=diversity_sigma, alpha=diversity_alpha)
            return total
    else:
        _aux_loss_fn = None

    def train_one_update(carry, _):
        params, opt_state, state, obs, key = carry
        # 1) Collect rollout
        state, obs, key, rollout = collect_rollout(
            env_step, env_reset, apply_fn, params, state, obs, key, cfg
        )
        # 2) Bootstrap value from final obs for GAE
        value_last, _, _ = apply_fn(params, obs)
        last_value = value_last.squeeze(-1)
        # 3) PPO update — advance key so each update gets fresh minibatch shuffles
        key, k_upd = jax.random.split(key)
        params, opt_state, mean_loss, _aux = ppo_update(
            params, opt_state, apply_fn, optimizer, rollout, last_value, cfg, k_upd,
            axis_name=axis_name,
            aux_loss_fn=_aux_loss_fn,
        )
        mean_reward = rollout.rewards.mean()
        if axis_name is not None:
            mean_reward = jax.lax.pmean(mean_reward, axis_name)
            mean_loss = jax.lax.pmean(mean_loss, axis_name)
        return (params, opt_state, state, obs, key), (mean_reward, mean_loss)

    def train(init_params, init_opt_state, init_state, init_obs, key, n_updates):
        # The entire (params, opt_state, state, obs, key) carry is now returned
        # so the host can thread it through chunked calls. Previously only
        # final params were returned, which meant (a) opt_state was re-init'd
        # every chunk and (b) state/obs were reset to the initial env_reset on
        # every chunk — i.e. the agent only ever saw the first num_steps of
        # each episode regardless of how many updates ran in total.
        carry = (init_params, init_opt_state, init_state, init_obs, key)
        carry, hist = jax.lax.scan(train_one_update, carry, None, length=n_updates)
        params, opt_state, state, obs, key = carry
        return params, opt_state, state, obs, key, hist

    return train, optimizer
