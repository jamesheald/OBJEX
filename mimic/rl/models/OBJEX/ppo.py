import warnings
from typing import Any, Dict, Optional, Type, Union, List

import numpy as np
import torch as th
from gym import spaces
from torch.nn import functional as F

from mimic.rl.models.OBJEX.on_policy_algorithm import OnPolicyAlgorithm
from mimic.rl.models.OBJEX.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import explained_variance, get_schedule_fn

from mimic.rl.models.OBJEX.dynamics import Dynamics
from mimic.rl.models.OBJEX.GRU_dynamics import GRUDynamics
from mimic.rl.models.OBJEX.linearization_network import Linearize
from types import SimpleNamespace
from torch import nn
from torch.distributions import Normal, Independent

class PPO(OnPolicyAlgorithm):
    """
    Proximal Policy Optimization algorithm (PPO) (clip version)

    Paper: https://arxiv.org/abs/1707.06347
    Code: This implementation borrows code from OpenAI Spinning Up (https://github.com/openai/spinningup/)
    https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail and
    and Stable Baselines (PPO2 from https://github.com/hill-a/stable-baselines)

    Introduction to PPO: https://spinningup.openai.com/en/latest/algorithms/ppo.html

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: The learning rate, it can be a function
        of the current progress remaining (from 1 to 0)
    :param n_steps: The number of steps to run for each environment per update
        (i.e. rollout buffer size is n_steps * n_envs where n_envs is number of environment copies running in parallel)
        NOTE: n_steps * n_envs must be greater than 1 (because of the advantage normalization)
        See https://github.com/pytorch/pytorch/issues/29372
    :param batch_size: Minibatch size
    :param n_epochs: Number of epoch when optimizing the surrogate loss
    :param gamma: Discount factor
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator
    :param clip_range: Clipping parameter, it can be a function of the current progress
        remaining (from 1 to 0).
    :param clip_range_vf: Clipping parameter for the value function,
        it can be a function of the current progress remaining (from 1 to 0).
        This is a parameter specific to the OpenAI implementation. If None is passed (default),
        no clipping will be done on the value function.
        IMPORTANT: this clipping depends on the reward scaling.
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param max_grad_norm: The maximum value for the gradient clipping
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param target_kl: Limit the KL divergence between updates,
        because the clipping is not enough to prevent large update
        see issue #213 (cf https://github.com/hill-a/stable-baselines/issues/213)
        By default, there is no limit on the kl div.
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param create_eval_env: Whether to create a second environment that will be
        used for evaluating the agent periodically. (Only available when passing string for the environment)
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: the verbosity level: 0 no output, 1 info, 2 debug
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        dynamics_learning_rate: float = 1e-5,
        net_arch_dyn: List = [],
        pi_and_Q_observations: List = [],
        controlled_variables: List = [],
        dynamics_dropout: List = [],
        dynamics_n_epochs: int = 40,
        learn_linearization: bool = False,
        only_learn_linearization: bool = False,
        linearize_dropout: List = [],
        net_arch_lin: List = [],
        linearize_learning_rate: float = 1e-5,
        subspace_basis_method: str = 'UVT',
        use_tanh_bijector: bool = False,
        bottleneck_actions: bool = False,
        mse_dynamics_loss: bool = False,
        dynamics_update: str = 'after',
        target_entropy: float = -45,
        full_mean: str = None,
        learn_ent_coef: bool = False,
        ent_coef_lr: float = 1e-5,
        tensorboard_log: Optional[str] = None,
        create_eval_env: bool = False,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
    ):

        super(PPO, self).__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            create_eval_env=create_eval_env,
            seed=seed,
            _init_setup_model=False,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )

        # Sanity check, otherwise it will lead to noisy gradient and NaN
        # because of the advantage normalization
        assert (
            batch_size > 1
        ), "`batch_size` must be greater than 1. See https://github.com/DLR-RM/stable-baselines3/issues/440"

        if self.env is not None:
            # Check that `n_steps * n_envs > 1` to avoid NaN
            # when doing advantage normalization
            buffer_size = self.env.num_envs * self.n_steps
            assert (
                buffer_size > 1
            ), f"`n_steps * n_envs` must be greater than 1. Currently n_steps={self.n_steps} and n_envs={self.env.num_envs}"
            # Check that the rollout buffer size is a multiple of the mini-batch size
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"You have specified a mini-batch size of {batch_size},"
                    f" but because the `RolloutBuffer` is of size `n_steps * n_envs = {buffer_size}`,"
                    f" after every {untruncated_batches} untruncated mini-batches,"
                    f" there will be a truncated mini-batch of size {buffer_size % batch_size}\n"
                    f"We recommend using a `batch_size` that is a factor of `n_steps * n_envs`.\n"
                    f"Info: (n_steps={self.n_steps} and n_envs={self.env.num_envs})"
                )
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.target_kl = target_kl

        self.dynamics_learning_rate = dynamics_learning_rate
        self.net_arch_dyn = net_arch_dyn
        self.dynamics_dropout = dynamics_dropout
        self.dynamics_n_epochs = dynamics_n_epochs
        self.pi_and_Q_observations = pi_and_Q_observations
        self.controlled_variables = controlled_variables
        self.subspace_basis_method = subspace_basis_method
        self.bottleneck_actions = bottleneck_actions
        self.mse_dynamics_loss = mse_dynamics_loss
        self.target_entropy = target_entropy
        self.learn_ent_coef = learn_ent_coef
        self.ent_coef_lr = ent_coef_lr
        self.learn_linearization = learn_linearization
        self.linearize_dropout = linearize_dropout
        self.net_arch_lin = net_arch_lin
        self.linearize_learning_rate = linearize_learning_rate
        self.use_tanh_bijector = use_tanh_bijector
        self.full_mean = full_mean
        self.dynamics_update = dynamics_update
        self.only_learn_linearization = only_learn_linearization

        self.action_dim = self.env.action_space.shape[0]

        if hasattr(env.get_attr('env')[0], 'num_contact_obs'):
            self.num_contact_obs = env.get_attr('num_contact_obs')[0]
        else:
            self.num_contact_obs = 0  # or some fallback

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        super(PPO, self)._setup_model()

        # Initialize schedules for policy/value clipping
        self.clip_range = get_schedule_fn(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, "`clip_range_vf` must be positive, " "pass `None` to deactivate vf clipping"

            self.clip_range_vf = get_schedule_fn(self.clip_range_vf)

        self.policy.dynamics = SimpleNamespace()
        # self.policy.dynamics.model = GRUDynamics(action_dim=self.action_dim,
        #                                         net_arch_dyn=self.net_arch_dyn,
        #                                         dynamics_observations=self.pi_and_Q_observations,
        #                                         controlled_variables=self.controlled_variables,
        #                                         drop_out_rates=self.dynamics_dropout,
        #                                         bottleneck_actions=self.bottleneck_actions,
        #                                         mse_loss=self.mse_dynamics_loss,
        #                                         num_contact_obs=self.num_contact_obs).to("cuda")
        self.policy.dynamics.model = Dynamics(action_dim=self.action_dim,
                                                net_arch_dyn=self.net_arch_dyn,
                                                dynamics_observations=self.pi_and_Q_observations,
                                                controlled_variables=self.controlled_variables,
                                                drop_out_rates=self.dynamics_dropout,
                                                bottleneck_actions=self.bottleneck_actions,
                                                mse_loss=self.mse_dynamics_loss,
                                                num_contact_obs=self.num_contact_obs).to("cuda")
        self.policy.dynamics.optimizer = th.optim.Adam(self.policy.dynamics.model.parameters(),
                                                       lr=self.dynamics_learning_rate,
        )

        if self.learn_linearization:

            self.policy.linearize = SimpleNamespace()
            self.policy.linearize.model = Linearize(action_dim=self.action_dim,
                                                    net_arch_lin=self.net_arch_lin,
                                                    policy_observations=self.pi_and_Q_observations,
                                                    drop_out_rates=self.linearize_dropout,
                                                    use_tanh_bijector=self.use_tanh_bijector).to("cuda")
            self.policy.linearize.optimizer = th.optim.Adam(self.policy.linearize.model.parameters(),
                                                        lr=self.linearize_learning_rate,
            )

        self.policy.log_ent_coef = SimpleNamespace()
        self.policy.log_ent_coef.param = nn.Parameter(th.ones(1, device='cuda') * np.log(self.ent_coef), requires_grad=True).to("cuda")
        self.policy.log_ent_coef.optimizer = th.optim.Adam([self.policy.log_ent_coef.param],
                                                            lr=self.ent_coef_lr,
        )

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """

        def process_minibatch_for_sequences(rollout_data, n_steps: int):
            """
            Extracts all valid n-step sequences from a minibatch of data, pads them,
            and returns them with a mask.

            A valid sequence is a starting state, followed by n consecutive actions,
            and the final state after those actions, all within a single episode.

            Args:
                rollout_data (RolloutBufferSamples): A minibatch of data from the
                                                        rollout buffer.
                n_steps (int): The number of actions in the sequence.

            Returns:
                A tuple containing:
                - padded_obs_start (torch.Tensor): Padded tensor of starting observations.
                                                Shape: (num_sequences, obs_dim)
                - padded_actions (torch.Tensor): Padded tensor of action sequences.
                                                Shape: (num_sequences, n_steps, action_dim)
                - padded_obs_end (torch.Tensor): Padded tensor of ending observations.
                                                Shape: (num_sequences, obs_dim)
                - sequence_mask (torch.Tensor): A boolean mask indicating which elements
                                            of the action sequence are valid.
                                            Shape: (num_sequences, n_steps)
            """
            minibatch_size = rollout_data.observations.shape[0]

            # Calculate the maximum possible number of sequences
            max_sequences = max(0, minibatch_size - n_steps)

            # Get the dimensions for pre-allocation
            obs_dim = rollout_data.observations.shape[1:]
            action_dim = rollout_data.actions.shape[1:]

            # Initialize padded tensors to their maximum possible size
            padded_obs_start = th.zeros((max_sequences,) + obs_dim, dtype=rollout_data.observations.dtype)
            padded_actions = th.zeros((max_sequences, n_steps) + action_dim, dtype=rollout_data.actions.dtype)
            padded_obs_end = th.zeros((max_sequences,) + obs_dim, dtype=rollout_data.next_observations.dtype)
            # sequence_mask = th.ones((max_sequences, n_steps), dtype=th.bool)

            sequence_idx = 0
            for i in range(minibatch_size - n_steps):
                # A sequence is valid if no episode reset occurs in its duration.
                # We check the dones from index i up to i + n_steps - 1
                is_valid_sequence = (not th.any(rollout_data.dones[i:i + n_steps])) and (th.all(rollout_data.good_transitions[i:i + n_steps]))
                
                if is_valid_sequence:
                    # Fill the pre-allocated tensors directly
                    padded_obs_start[sequence_idx] = rollout_data.observations[i]
                    padded_actions[sequence_idx] = rollout_data.actions[i : i + n_steps]
                    padded_obs_end[sequence_idx] = rollout_data.next_observations[i + n_steps - 1]
                    sequence_idx += 1

            # Trim the tensors to the actual number of sequences found
            return (padded_obs_start[:sequence_idx].to('cuda'),
                    padded_actions[:sequence_idx].to('cuda'),
                    padded_obs_end[:sequence_idx].to('cuda'),
                    # sequence_mask[:sequence_idx]
                    )

        # if self.full_mean == 'highD' or self.full_mean == 'mixture' or self.full_mean == 'lowD':

        if self.dynamics_update == 'before':

            dynamics_losses = []

            for epoch in range(self.dynamics_n_epochs):
                for rollout_data in self.rollout_buffer.get(self.batch_size):

                    actions = rollout_data.actions
                    if isinstance(self.action_space, spaces.Discrete):
                        # Convert discrete action from float to long
                        actions = rollout_data.actions.long().flatten()  

                    dropout_mask = []
                    for dropout_rate, dyn_dim in zip(self.dynamics_dropout, self.net_arch_dyn):
                        if dropout_rate > 0:
                            keep_prob = 1 - dropout_rate
                            dropout_mask.append((th.rand((self.batch_size, dyn_dim), device='cuda') < keep_prob).to(th.float32) / keep_prob)
                        else:
                            dropout_mask.append(th.ones((self.batch_size, dyn_dim), device='cuda', dtype=th.float32))
                            # dropout_mask.append([])

                    s_prime_mean, s_prime_log_var = self.policy.dynamics.model(rollout_data.observations, th.clamp(actions, -1., 1.), dropout_mask[0])
                    
                    delta_obs = rollout_data.next_observations-rollout_data.observations

                    # log likelihood loss
                    dist = Independent(Normal(loc=s_prime_mean, scale=(0.5*s_prime_log_var).exp()), 1)
                    log_probs = dist.log_prob(delta_obs[:,self.controlled_variables]) # shape: [batch_size]
                    # dynamics_loss = -log_probs.mean()
                    mask = rollout_data.good_transitions.squeeze()
                    dynamics_loss = (-log_probs * mask).sum() / mask.sum()

                    # mse loss
                    # dynamics_loss = F.mse_loss(s_prime_mean[touching_object], delta_obs[touching_object][:,self.controlled_variables])

                    # Optimization step
                    self.policy.dynamics.optimizer.zero_grad()
                    dynamics_loss.backward()
                    # Clip grad norm
                    th.nn.utils.clip_grad_norm_(self.policy.dynamics.model.parameters(), self.max_grad_norm)
                    self.policy.dynamics.optimizer.step()

                    dynamics_losses.append(dynamics_loss.item())

        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True

        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            diagonal_stds = []
            low_rank_stds = []
            mixture_weights = []
            empowerments = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                # Re-sample the noise matrix because the log_std has changed
                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                values, log_prob, entropy, diagonal_std, low_rank_std, mixture_weight, empowerment = self.policy.evaluate_actions(rollout_data.observations, actions, rollout_data.dropout_mask)

                with th.no_grad():
                    diagonal_stds.append(diagonal_std.mean().cpu().numpy())
                    low_rank_stds.append(low_rank_std.mean().cpu().numpy())
                    mixture_weights.append(mixture_weight.mean().cpu().numpy())
                    empowerments.append(empowerment.mean().cpu().numpy())

                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the different between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                if self.learn_ent_coef:
                    ent_coef = self.policy.log_ent_coef.param.exp().detach()
                else:
                    ent_coef = self.ent_coef

                loss = policy_loss + ent_coef * entropy_loss + self.vf_coef * value_loss # - empowerment.mean()
                empowerment_loss = -th.mean(empowerment)

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                if self.learn_linearization:

                    if self.only_learn_linearization:

                        # Optimization step
                        self.policy.linearize.optimizer.zero_grad()
                        empowerment_loss.backward(retain_graph=False)
                        # Clip grad norm
                        th.nn.utils.clip_grad_norm_(self.policy.linearize.model.parameters(), self.max_grad_norm)
                        self.policy.linearize.optimizer.step()

                    else:
                
                        # Optimization step
                        self.policy.optimizer.zero_grad()
                        self.policy.linearize.optimizer.zero_grad()
                        loss.backward(retain_graph=True)
                        empowerment_loss.backward(retain_graph=False)
                        # Clip grad norm
                        th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        self.policy.optimizer.step()
                        th.nn.utils.clip_grad_norm_(self.policy.linearize.model.parameters(), self.max_grad_norm)
                        self.policy.linearize.optimizer.step()

                else:

                    # Optimization step
                    self.policy.optimizer.zero_grad()
                    loss.backward(retain_graph=True)
                    # Clip grad norm
                    th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy.optimizer.step()

                if self.learn_ent_coef:

                    entropy = -entropy_loss
                    ent_coef_loss = self.policy.log_ent_coef.param * (entropy.detach() - self.target_entropy).mean()
                    self.policy.log_ent_coef.optimizer.zero_grad()
                    ent_coef_loss.backward()
                    # Clip grad norm
                    # if self.clip_grad_ent_coef:
                        # th.nn.utils.clip_grad_norm_(self.policy.log_ent_coef.param, self.max_grad_norm)
                    self.policy.log_ent_coef.optimizer.step()
                    
            if not continue_training:
                break

        # if self.full_mean == 'lowDproper':

        if self.dynamics_update == 'after':
            
            dynamics_losses = []

            for epoch in range(self.dynamics_n_epochs):
                for rollout_data in self.rollout_buffer.get(self.batch_size):

                    actions = rollout_data.actions
                    if isinstance(self.action_space, spaces.Discrete):
                        # Convert discrete action from float to long
                        actions = rollout_data.actions.long().flatten()      

                    dropout_mask = []
                    for dropout_rate, dyn_dim in zip(self.dynamics_dropout, self.net_arch_dyn):
                        if dropout_rate > 0:
                            keep_prob = 1 - dropout_rate
                            dropout_mask.append((th.rand((self.batch_size, dyn_dim), device='cuda') < keep_prob).to(th.float32) / keep_prob)
                        else:
                            dropout_mask.append(th.ones((self.batch_size, dyn_dim), device='cuda', dtype=th.float32))        
                            # dropout_mask.append([])

                    s_prime_mean, s_prime_log_var = self.policy.dynamics.model(rollout_data.observations, th.clamp(actions, -1., 1.), dropout_mask[0])
                    
                    delta_obs = rollout_data.next_observations-rollout_data.observations

                    # log likelihood loss
                    dist = Independent(Normal(loc=s_prime_mean, scale=(0.5*s_prime_log_var).exp()), 1)
                    log_probs = dist.log_prob(delta_obs[:,self.controlled_variables]) # shape: [batch_size]
                    # dynamics_loss = -log_probs.mean()
                    mask = rollout_data.good_transitions.squeeze()
                    dynamics_loss = (-log_probs * mask).sum() / mask.sum()

                    # mse loss
                    # dynamics_loss = F.mse_loss(s_prime_mean[touching_object], delta_obs[touching_object][:,self.controlled_variables])

                    # Optimization step
                    self.policy.dynamics.optimizer.zero_grad()
                    dynamics_loss.backward()
                    # Clip grad norm
                    th.nn.utils.clip_grad_norm_(self.policy.dynamics.model.parameters(), self.max_grad_norm)
                    self.policy.dynamics.optimizer.step()

                    dynamics_losses.append(dynamics_loss.item())

            # dynamics_losses = []

            # for epoch in range(self.dynamics_n_epochs):
            #     for rollout_data in self.rollout_buffer.get(self.batch_size):

            #         (obs_start, actions, obs_end) = process_minibatch_for_sequences(rollout_data, n_steps=3)

            #         dropout_mask = []
            #         for dropout_rate, dyn_dim in zip(self.dynamics_dropout, self.net_arch_dyn):
            #             if dropout_rate > 0:
            #                 keep_prob = 1 - dropout_rate
            #                 dropout_mask.append((th.rand((self.batch_size, dyn_dim), device='cuda') < keep_prob).to(th.float32) / keep_prob)
            #             else:
            #                 dropout_mask.append(th.ones((self.batch_size, dyn_dim), device='cuda', dtype=th.float32))        
            #                 # dropout_mask.append([])

            #         s_prime_mean, s_prime_log_var = self.policy.dynamics.model(obs_start, th.clamp(actions, -1., 1.))
                    
            #         delta_obs = obs_end-obs_start

            #         # log likelihood loss
            #         dist = Independent(Normal(loc=s_prime_mean[:,-1,:], scale=(0.5*s_prime_log_var[:,-1,:]).exp()), 1)
            #         log_probs = dist.log_prob(delta_obs[:,self.controlled_variables]) # shape: [batch_size]
            #         # dynamics_loss = -log_probs.mean()
            #         # mask = rollout_data.good_transitions.squeeze()
            #         # dynamics_loss = (-log_probs * mask).sum() / mask.sum()
            #         dynamics_loss = -log_probs.mean()

            #         # mse loss
            #         # dynamics_loss = F.mse_loss(s_prime_mean[touching_object], delta_obs[touching_object][:,self.controlled_variables])

            #         # Optimization step
            #         self.policy.dynamics.optimizer.zero_grad()
            #         dynamics_loss.backward()
            #         # Clip grad norm
            #         th.nn.utils.clip_grad_norm_(self.policy.dynamics.model.parameters(), self.max_grad_norm)
            #         self.policy.dynamics.optimizer.step()

            #         dynamics_losses.append(dynamics_loss.item())


        self._n_updates += self.n_epochs
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/empowerment", np.mean(empowerments))
        if self.learn_ent_coef:
            self.logger.record("train/ent_coeff", self.policy.log_ent_coef.param.exp().item())
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/mixture_weight_diag", np.mean(mixture_weights))
        if self.dynamics_update:
            self.logger.record("train/dynamics_loss", np.mean(dynamics_losses))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std_diag", np.mean(diagonal_stds))
            self.logger.record("train/std_low_rank", np.mean(low_rank_stds))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "PPO",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
    ) -> "PPO":

        return super(PPO, self).learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            tb_log_name=tb_log_name,
            eval_log_path=eval_log_path,
            reset_num_timesteps=reset_num_timesteps,
        )