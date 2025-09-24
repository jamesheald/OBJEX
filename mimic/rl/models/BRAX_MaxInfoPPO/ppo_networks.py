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

"""PPO networks."""

from typing import Any, Literal, Mapping, Sequence, Tuple, List, Optional

# from brax.training import distribution
from mimic.rl.models.BRAX_MaxInfoPPO import distribution
# from brax.training import networks
from mimic.rl.models.BRAX_MaxInfoPPO import networks
from mimic.rl.models.BRAX_MaxInfoPPO.networks  import _get_obs_state_size
from brax.training import types
from brax.training.types import PRNGKey
import flax
from flax import linen
import jax
from jax import numpy as jnp

@flax.struct.dataclass
class PPONetworks:
  policy_network: networks.FeedForwardNetwork
  value_network: networks.FeedForwardNetwork
  dynamics_networks: networks.FeedForwardNetwork
  precoder_network: networks.FeedForwardNetwork
  parametric_action_distribution: distribution.ParametricDistribution


def make_inference_fn(ppo_networks: PPONetworks, dropout_rate: float, mc_for_info_gain: bool, mc_info_gain_samples: int, num_dropout_samples: int, precoder_apply=None, get_precoder=None):
  """Creates params and inference function for the PPO agent."""

  def make_policy(
      params: types.Params,
      deterministic: bool = False
  ) -> types.Policy:
    policy_network = ppo_networks.policy_network
    parametric_action_distribution = ppo_networks.parametric_action_distribution
    batch_dynamics = jax.vmap(ppo_networks.dynamics_networks.apply, in_axes=(None,None,None,None,None,0,None))

    def policy(
        observations: types.Observation, key_sample: PRNGKey
    ) -> Tuple[types.Action, types.Extra]:
      key_mc, key_sample, key_dropout = jax.random.split(key_sample, 3)
      param_subset = (params[0], params[1])  # normalizer and policy params
      logits = policy_network.apply(*param_subset, observations)
      if get_precoder is not None:
          precoder = jax.vmap(get_precoder)(observations)
      if deterministic and precoder_apply is None:
        return ppo_networks.parametric_action_distribution.mode(logits), {}
      elif deterministic and precoder_apply is not None:
        if get_precoder is not None:
          ppo_networks.parametric_action_distribution.precoder_mode(logits, precoder, observations), {}
        else:
          ppo_networks.parametric_action_distribution.precoder_mode(logits, precoder_apply, observations), {}
      if precoder_apply is None:
        raw_actions = parametric_action_distribution.sample_no_postprocessing(
            logits, key_sample
        )
        log_prob = parametric_action_distribution.log_prob(logits, raw_actions)
        postprocessed_actions = parametric_action_distribution.postprocess(
            raw_actions
        )
      else:
        if get_precoder is not None:
          raw_actions, postprocessed_actions, log_prob = parametric_action_distribution.precoder_sample_log_prob(logits, key_sample, precoder, observations)
        else:
          raw_actions, postprocessed_actions, log_prob = parametric_action_distribution.precoder_sample_log_prob(logits, key_sample, precoder_apply, observations)

      if precoder_apply is None:

        ########### getting info gain

        if dropout_rate is not None:

          keys_dropout = jax.random.split(key_dropout, num_dropout_samples)

          delta_y_mean = batch_dynamics(
            params[3], # dynamics_params,
            params[0], # obs_normalizer_params,
            params[4], # action_normalizer_params,
            observations,
            postprocessed_actions,
            keys_dropout,
            True)
          
        else:

          dynamics_out = ppo_networks.dynamics_networks.apply(
            params[3], # dynamics_params,
            params[0], # obs_normalizer_params,
            params[4], # action_normalizer_params,
            observations,
            postprocessed_actions,
            key_dropout,
            False
          )

          delta_y_mean, delta_y_std = jnp.split(dynamics_out, 2, axis=-1)
          delta_y_std = linen.softplus(delta_y_std)
          delta_y_std = jnp.clip(delta_y_std, min=1e-3, max=1e2)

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
          log_prob = linen.log_softmax(logits, axis=1)
          loss = -jnp.sum(labels * log_prob) / batch_size
          loss = jnp.where(jnp.isnan(loss), jnp.inf, loss)

          return loss

        if mc_for_info_gain:
          
          # mc estimate
          def one_sample_mc_estimate(key, delta_y_mean, delta_y_std):
            noise = jax.random.normal(key, delta_y_mean.shape)
            delta_y = delta_y_mean + noise * delta_y_std
            info_nce_loss = jax.vmap(jax.vmap(info_nce_loss_scalar, in_axes=(1,1,1)), in_axes=(1,1,1))
            info_gain = info_nce_loss(delta_y_mean, delta_y_std, delta_y).mean(axis=-1)
            return info_gain
          
          batch_sample_mc_estimate = jax.vmap(one_sample_mc_estimate, in_axes=(0,None,None))

          keys_mc = jax.random.split(key_mc, mc_info_gain_samples)
          info_gain = batch_sample_mc_estimate(keys_mc, delta_y_mean, delta_y_std).mean(axis=0)

        else:
          
          # upper bound on information gain
          if dropout_rate is not None:
            al_std = jnp.clip(jnp.sqrt(jnp.square(jnp.ones_like(delta_y_mean) * 1e-3).mean(0)), min=1e-3)
            ep_std = delta_y_mean.std(axis=0)
          else:
            al_std = jnp.clip(jnp.sqrt(jnp.square(delta_y_std).mean(0)), min=1e-3)
            ep_std = delta_y_mean.std(axis=0)
          ratio = jnp.square(ep_std / al_std)
          info_gain = jnp.log(1 + ratio).mean(axis=-1).reshape(-1, 1)

      else:

        info_gain = log_prob * 0. # dummy value

        ########### getting info gain

      return postprocessed_actions, {
          'log_prob': log_prob,
          'raw_action': raw_actions,
          'distribution_params': logits,
          'info_gain': info_gain
      }

    return policy

  return make_policy


def make_ppo_networks(
    observation_size: types.ObservationSize,
    action_size: int,
    # dyn_obs_idx: List,
    num_controlled_variables: int,
    dynamics_obs_key: str,
    state_dependent_precoder: bool = False,
    learn_std: bool = True,
    dynamics_hidden_layer_sizes: Sequence[int] = (256,) * 2,
    h_dims_conditioner: int = 256,
    num_bijector_params: int = 2,
    num_coupling_layers: int = 4,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    policy_hidden_layer_sizes: Sequence[int] = (32,) * 4,
    value_hidden_layer_sizes: Sequence[int] = (256,) * 5,
    dropout_rate: Optional[float] = None,
    activation: networks.ActivationFn = linen.swish,
    policy_obs_key: str = 'state',
    value_obs_key: str = 'state',
    distribution_type: Literal['normal', 'tanh_normal'] = 'tanh_normal',
    noise_std_type: Literal['scalar', 'log'] = 'scalar',
    init_noise_std: float = 1.0,
    state_dependent_std: bool = False,
    policy_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    policy_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    value_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    value_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    num_muscles: int = 39,
    linearization_point: float = 0.
) -> PPONetworks:
  """Make PPO networks with preprocessor."""
  policy_kernel_init_kwargs = policy_network_kernel_init_kwargs or {}
  value_kernel_init_kwargs = value_network_kernel_init_kwargs or {}

  parametric_action_distribution: distribution.ParametricDistribution
  if distribution_type == 'normal':
    parametric_action_distribution = distribution.NormalDistribution(
        event_size=action_size
    )
  # elif distribution_type == 'tanh_normal':
  #   parametric_action_distribution = distribution.NormalTanhDistribution(
  #       event_size=action_size
  #   )
  # elif distribution_type == 'sigmoid_normal':
  # i hardcode precoder distribution type to sigmoid below, hence comment out above code
  elif distribution_type == 'sigmoid_normal':
    parametric_action_distribution = distribution.NormalSigmoidDistribution(
        event_size=action_size
    )
  elif distribution_type == 'precoder_normal':
    parametric_action_distribution = distribution.NormalPrecoderSigmoidDistribution(
        event_size=6 + num_controlled_variables
    )
  elif distribution_type == 'jacobian_normal':
    parametric_action_distribution = distribution.NormalJacobianSigmoidDistribution(
        event_size=6 + num_controlled_variables,
        linearization_point=linearization_point
    )
  else:
    raise ValueError(
        f'Unsupported distribution type: {distribution_type}. Must be one'
        ' of "sigmoid_normal" or "precoder_normal".'
    )
  policy_network = networks.make_policy_network(
      parametric_action_distribution.param_size,
      observation_size,
      preprocess_observations_fn=preprocess_observations_fn,
      hidden_layer_sizes=policy_hidden_layer_sizes,
      activation=activation,
      obs_key=policy_obs_key,
      distribution_type=distribution_type,
      noise_std_type=noise_std_type,
      init_noise_std=init_noise_std,
      state_dependent_std=state_dependent_std,
      kernel_init=policy_network_kernel_init_fn(**policy_kernel_init_kwargs),
  )
  value_network = networks.make_value_network(
      observation_size,
      preprocess_observations_fn=preprocess_observations_fn,
      hidden_layer_sizes=value_hidden_layer_sizes,
      activation=activation,
      obs_key=value_obs_key,
      kernel_init=value_network_kernel_init_fn(**value_kernel_init_kwargs),
  )

  dynamics_networks = networks.make_dynamics_networks(
    observation_size,
    action_size=action_size,
    # dyn_obs_idx=dyn_obs_idx,
    obs_key=dynamics_obs_key,
    learn_std=learn_std,
    hidden_layer_sizes=dynamics_hidden_layer_sizes,
    preprocess_actions_fn=preprocess_observations_fn,
    state_dependent_precoder=state_dependent_precoder,
    num_controlled_variables=num_controlled_variables,
    dropout_rate=dropout_rate,
  )

  precoder_network = networks.make_precoder_network(
    observation_size,
    action_size,
    # dyn_obs_idx,
    obs_key=dynamics_obs_key,
    preprocess_observations_fn=preprocess_observations_fn,
    activation=activation,
    # distribution_type=distribution_type,
    # distribution_type='sigmoid_normal',
    distribution_type='normal',
    h_dims_conditioner=h_dims_conditioner,
    num_bijector_params=num_bijector_params,
    num_coupling_layers=num_coupling_layers,
    state_dependent_precoder=state_dependent_precoder,
    num_controlled_variables=num_controlled_variables,
    num_muscles=num_muscles,
  )

  return PPONetworks(
      policy_network=policy_network,
      value_network=value_network,
      parametric_action_distribution=parametric_action_distribution,
      dynamics_networks=dynamics_networks,
      precoder_network=precoder_network,
  )