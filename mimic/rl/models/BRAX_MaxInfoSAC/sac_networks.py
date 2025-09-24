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

"""SAC networks."""

from typing import Any, Literal, Mapping, Sequence, Tuple, Union

# from brax.training import distribution
from mimic.rl.models.BRAX_MaxInfoSAC import distribution
# from brax.training import networks
from mimic.rl.models.BRAX_MaxInfoSAC import networks
from brax.training import types
from brax.training.types import PRNGKey
from brax import envs
import flax
from flax import linen
import jax

from jax import numpy as jnp
import optax
# from maxinforl_jax.models.ensemble_model import EnsembleState, DeterministicEnsemble, ProbabilisticEnsemble
from mimic.rl.models.BRAX_MaxInfoSAC.ensemble_model import EnsembleState, DeterministicEnsemble, ProbabilisticEnsemble

@flax.struct.dataclass
class SACNetworks:
  policy_network: networks.FeedForwardNetwork
  q_network: networks.FeedForwardNetwork
  parametric_action_distribution: distribution.ParametricDistribution
  ens: Union[DeterministicEnsemble, ProbabilisticEnsemble]
  ens_state: EnsembleState
  precoder_network: networks.FeedForwardNetwork


def make_inference_fn(sac_networks: SACNetworks):
  """Creates params and inference function for the SAC agent."""

  def make_policy(
      params: types.PolicyParams, deterministic: bool = False
  ) -> types.Policy:

    def policy(
        observations: types.Observation, key_sample: PRNGKey
    ) -> Tuple[types.Action, types.Extra]:
      logits = sac_networks.policy_network.apply(*params, observations)
      if deterministic:
        return sac_networks.parametric_action_distribution.mode(logits), {}
      return (
          sac_networks.parametric_action_distribution.sample(
              logits, key_sample
          ),
          {},
      )

    return policy

  return make_policy


def make_sac_networks(
    observation_size: int,
    action_size: int,
    environment: envs.Env,
    model_key: PRNGKey,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: networks.ActivationFn = linen.relu,
    policy_network_layer_norm: bool = False,
    q_network_layer_norm: bool = False,
    distribution_type: Literal['normal', 'tanh_normal', 'sigmoid_normal'] = 'tanh_normal',
    noise_std_type: Literal['scalar', 'log'] = 'scalar',
    init_noise_std: float = 1.0,
    state_dependent_std: bool = False,
    policy_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    policy_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    q_network_kernel_init_fn: networks.Initializer = jax.nn.initializers.lecun_uniform,
    q_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    learn_std = False,
    model_hidden_dims: Sequence[int] = (256, 256),
    num_heads: int = 5,
    model_learning_rate: float = 3e-4,
    h_dims_conditioner: int = 256,
    num_bijector_params: int = 2,
    num_coupling_layers: int = 4,
) -> SACNetworks:
  """Make SAC networks."""
  policy_kernel_init_kwargs = policy_network_kernel_init_kwargs or {}
  q_kernel_init_kwargs = q_network_kernel_init_kwargs or {}

  parametric_action_distribution: distribution.ParametricDistribution
  if distribution_type == 'normal':
    parametric_action_distribution = distribution.NormalDistribution(
        event_size=action_size
    )
  elif distribution_type == 'tanh_normal':
    parametric_action_distribution = distribution.NormalTanhDistribution(
        event_size=action_size
    )
  elif distribution_type == 'sigmoid_normal':
    parametric_action_distribution = distribution.NormalSigmoidDistribution(
        event_size=action_size
    )
  else:
    raise ValueError(
        f'Unsupported distribution type: {distribution_type}. Must be one'
        ' of "normal" or "tanh_normal".'
    )
  policy_network = networks.make_policy_network(
      parametric_action_distribution.param_size,
      observation_size,
      preprocess_observations_fn=preprocess_observations_fn,
      hidden_layer_sizes=hidden_layer_sizes,
      activation=activation,
      layer_norm=policy_network_layer_norm,
      distribution_type=distribution_type,
      noise_std_type=noise_std_type,
      init_noise_std=init_noise_std,
      state_dependent_std=state_dependent_std,
      kernel_init=policy_network_kernel_init_fn(policy_kernel_init_kwargs),
  )
  q_network = networks.make_q_network(
      observation_size,
      action_size,
      preprocess_observations_fn=preprocess_observations_fn,
      hidden_layer_sizes=hidden_layer_sizes,
      activation=activation,
      layer_norm=q_network_layer_norm,
      # kernel_init=q_network_kernel_init_fn(**q_kernel_init_kwargs),
  )

  model_optimizer = optax.adam(learning_rate=model_learning_rate)

  output_dim = len(environment._cvs_idx)
  if learn_std:
    model_type = ProbabilisticEnsemble
  else:
    model_type = DeterministicEnsemble
  ensemble = model_type(
    model_kwargs={'hidden_dims': model_hidden_dims + (output_dim,)},
    optimizer=model_optimizer,
    num_heads=num_heads,
    normalize_data=True,
    normalize_info_gain=True)
  dummy_obs = jnp.zeros(environment._cvs_idx[0])
  dummy_act = jnp.zeros(action_size)
  ens_state = ensemble.init(key=model_key, input=jnp.concatenate([dummy_obs, dummy_act], axis=-1))

  precoder_network = networks.make_precoder_network(
      observation_size,
      action_size,
      len(environment._cvs_idx),
      preprocess_observations_fn=preprocess_observations_fn,
      h_dims_conditioner=h_dims_conditioner,
      activation=activation,
      num_bijector_params=num_bijector_params,
      num_coupling_layers=num_coupling_layers,
      distribution_type=distribution_type,
  )

  return SACNetworks(
      policy_network=policy_network,
      q_network=q_network,
      parametric_action_distribution=parametric_action_distribution,
      ens=ensemble,
      ens_state=ens_state,
      precoder_network=precoder_network,
  )