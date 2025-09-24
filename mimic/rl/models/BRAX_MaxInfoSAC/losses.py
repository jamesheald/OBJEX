# Copyright 2025 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Soft Actor-Critic losses.

See: https://arxiv.org/pdf/1812.05905.pdf
"""

from typing import Any

from brax.training import types
# from brax.training.agents.sac import networks as sac_networks
from mimic.rl.models.BRAX_MaxInfoSAC import sac_networks as sac_networks
from brax.training.types import Params
from brax.training.types import PRNGKey
import jax
import jax.numpy as jnp

import functools

Transition = types.Transition

from maxinforl_jax.models.ensemble_model import EnsembleState, DeterministicEnsemble

from flax import linen as nn

def make_losses(
    sac_network: sac_networks.SACNetworks,
    reward_scaling: float,
    discounting: float,
    action_size: int,
    obs_dim: int,
    z_dim: int,
):
  """Creates the SAC losses."""

  target_entropy = -0.5 * action_size
  policy_network = sac_network.policy_network
  q_network = sac_network.q_network
  parametric_action_distribution = sac_network.parametric_action_distribution
  precoder_network = sac_network.precoder_network

  def alpha_loss(
      log_alpha: jnp.ndarray,
      policy_params: Params,
      normalizer_params: Any,
      transitions: Transition,
      key: PRNGKey,
  ) -> jnp.ndarray:
    """Eq 18 from https://arxiv.org/pdf/1812.05905.pdf."""
    dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.observation
    )
    action = parametric_action_distribution.sample_no_postprocessing(
        dist_params, key
    )
    log_prob = parametric_action_distribution.log_prob(dist_params, action)
    alpha = jnp.exp(log_alpha)
    alpha_loss = alpha * jax.lax.stop_gradient(-log_prob - target_entropy)
    return jnp.mean(alpha_loss)
  
  def dyn_alpha_loss(
      log_dyn_alpha: jnp.ndarray,
      value: float,
      target: float,
  ) -> jnp.ndarray:
    alpha = jnp.exp(log_dyn_alpha)
    alpha_loss = alpha * jax.lax.stop_gradient(value - target)
    return jnp.mean(alpha_loss)

  # @functools.partial(jax.jit, static_argnames=('obs_dim',))
  def critic_loss(
      q_params: Params,
      policy_params: Params,
      normalizer_params: Any,
      target_q_params: Params,
      alpha: jnp.ndarray,
      transitions: Transition,
      key: PRNGKey,
      dyn_entropy_temp: jnp.ndarray,
      ens: DeterministicEnsemble,
      ens_state: EnsembleState,
      # obs_dim: jnp.ndarray,
  ) -> jnp.ndarray:
    q_old_action = q_network.apply(
        normalizer_params, q_params, transitions.observation, transitions.action
    )
    next_dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.next_observation
    )
    next_action = parametric_action_distribution.sample_no_postprocessing(
        next_dist_params, key
    )
    next_log_prob = parametric_action_distribution.log_prob(
        next_dist_params, next_action
    )
    next_action = parametric_action_distribution.postprocess(next_action)
    next_q = q_network.apply(
        normalizer_params,
        target_q_params,
        transitions.next_observation,
        next_action,
    )

    ######### get info gain
    info_gain, new_ens_state = ens.get_info_gain(
        input=jnp.concatenate([transitions.next_observation[..., :obs_dim], next_action], axis=-1),
        state=ens_state, update_normalizer=False)
    ######### get info gain

    next_v = jnp.min(next_q, axis=-1) + dyn_entropy_temp * info_gain - alpha * next_log_prob
    target_q = jax.lax.stop_gradient(
        transitions.reward * reward_scaling
        + transitions.discount * discounting * next_v
    )

    q_error = q_old_action - jnp.expand_dims(target_q, -1)

    # Better bootstrapping for truncated episodes.
    truncation = transitions.extras['state_extras']['truncation']
    q_error *= jnp.expand_dims(1 - truncation, -1)

    q_loss = 0.5 * jnp.mean(jnp.square(q_error))
    return q_loss, new_ens_state

  # @functools.partial(jax.jit, static_argnames=('obs_dim',))
  def actor_loss(
      policy_params: Params,
      normalizer_params: Any,
      q_params: Params,
      alpha: jnp.ndarray,
      transitions: Transition,
      key: PRNGKey,
      target_policy_params: Params,
      dyn_entropy_temp: jnp.ndarray,
      ens: DeterministicEnsemble,
      ens_state: EnsembleState,
    #   obs_dim: jnp.ndarray,
  ) -> jnp.ndarray:
    action_key, target_action_key = jax.random.split(key)
    dist_params = policy_network.apply(
        normalizer_params, policy_params, transitions.observation
    )
    action = parametric_action_distribution.sample_no_postprocessing(
        dist_params, action_key
    )
    log_prob = parametric_action_distribution.log_prob(dist_params, action)
    action = parametric_action_distribution.postprocess(action)
    q_action = q_network.apply(
        normalizer_params, q_params, transitions.observation, action
    )
    min_q = jnp.min(q_action, axis=-1)

    # actor_loss = alpha * log_prob - min_q

    ########### getting info gain objective

    target_dist_params = policy_network.apply(
        normalizer_params, target_policy_params, transitions.observation
    )
    target_action = parametric_action_distribution.sample_no_postprocessing(
        target_dist_params, target_action_key
    )
    target_action = parametric_action_distribution.postprocess(target_action)

    target_inp = jnp.concatenate([transitions.observation[..., :obs_dim], target_action], axis=-1)
    inp = jnp.concatenate([transitions.observation[..., :obs_dim], action], axis=-1)
    total_inp = jnp.concatenate([inp, target_inp], axis=0)
    info_gain, new_ens_state = ens.get_info_gain(input=total_inp,
                                                 state=ens_state,
                                                 update_normalizer=True)
    info_gain, target_info_gain = info_gain[:action.shape[0]], info_gain[action.shape[0]:]

    total_entropy = dyn_entropy_temp * info_gain - alpha * log_prob
    actor_loss = -(total_entropy + min_q).mean()
    
    return jnp.mean(actor_loss), (new_ens_state, {
            'entropy': -log_prob.mean(),
            'info_gain': info_gain.mean(),
            'target_info_gain': target_info_gain.mean(),
        })
  
  def precoder_loss(
      precoder_params: Params,
      normalizer_params: Any,
      transitions: Transition,
      key: PRNGKey,
      ens: DeterministicEnsemble,
      ens_state: EnsembleState,
      z_std: float = 1.0,
  ) -> jnp.ndarray:
  
    def info_nce_loss_scalar(delta_y_mean, delta_y_std, delta_y, tau=1.):
      
      # log prob communication channel as similarity function
      diff = delta_y[None, :] - delta_y_mean[:, None]
      var_i = delta_y_std[:, None]**2
      sim = -jnp.log(delta_y_std[:, None]) - (diff**2) / (2 * var_i)
      sim = sim / tau
      
      # dot product as similarity function
  #     sim = (z[:, None] * y[None, :]) / tau  # (batch, batch)
      
      sim = sim.T # transpose so summing over zs
      logits = sim - jnp.max(sim, axis=1, keepdims=True)
      batch_size = delta_y.shape[0]
      labels = jnp.eye(batch_size)
      log_prob = nn.log_softmax(logits, axis=1)
      loss = -jnp.sum(labels * log_prob) / batch_size
      loss = jnp.where(jnp.isnan(loss), jnp.inf, loss)

      return loss

    z_key, dyn_key, y_key, key = jax.random.split(key, 4)

    z = jax.random.normal(z_key, (transitions.observation.shape[:-1] + (z_dim,))) * z_std

    actions = precoder_network.apply(
        normalizer_params, precoder_params, z, transitions.observation
    )

    # ensemble.sample
    delta_y_mean, delta_y_std, idx = ens.sample(
        input=jnp.concatenate([transitions.observation[..., :obs_dim], actions], axis=-1),
        key=dyn_key,
        state=ens_state,
    )
    
    # sample delta_y from the ensemble (first sample a model from the ensemble)
    noise = jax.random.normal(y_key, delta_y_mean[idx].shape)
    delta_y = delta_y_mean[idx] + noise * delta_y_std[idx]

    # vmap over dimension of y as covariance is diagonal so dimensions are independent
    info_nce_loss = jax.vmap(info_nce_loss_scalar, in_axes=(1,1,1))

    # vmap over ensemble
    info_nce_loss_ensemble = jax.vmap(info_nce_loss, in_axes=(0,0,None))

    losses = info_nce_loss_ensemble(delta_y_mean, delta_y_std, delta_y)
    loss = jnp.mean(losses)  # Average loss across dimensions

    return loss

  return alpha_loss, dyn_alpha_loss, critic_loss, actor_loss, precoder_loss