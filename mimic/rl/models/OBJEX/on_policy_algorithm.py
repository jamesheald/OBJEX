import time
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import gym
import numpy as np
import torch as th

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.buffers import DictRolloutBuffer
from mimic.rl.models.OBJEX.common_buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import BasePolicy
from mimic.rl.models.OBJEX.common_policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import obs_as_tensor, safe_mean
from stable_baselines3.common.vec_env import VecEnv

from copy import deepcopy
import torch.nn as nn
from torch.func import vmap, jacrev

class Precoder(nn.Module):
    def __init__(self, subspace_basis_method, use_tanh_bijector, learn_linearization):
        super().__init__()
        self.subspace_basis_method = subspace_basis_method
        self.use_tanh_bijector = use_tanh_bijector
        self.learn_linearization = learn_linearization

    def water_filling(self, singular_values, power_budget, n_bisections=10, epsilon=1e-8):
        """
        Solve the water-filling problem using bisection search in PyTorch.
        
        Args:
            singular_values (Tensor): 1D tensor of singular values.
            power_budget (float): Total power constraint.
            n_bisections (int): Number of bisection steps.
            epsilon (float): Stability term to avoid division by zero.

        Returns:
            Tensor: Power allocation per singular value.
        """

        # inverse SNR
        inv_snr = 1 / (singular_values ** 2 + epsilon)

        lambda_low = th.min(inv_snr)
        lambda_high = lambda_low + power_budget

        for _ in range(n_bisections):
            lambda_mid = (lambda_high + lambda_low) / 2
            power_alloc = th.clamp(lambda_mid - inv_snr, min=0)
            power_sum = th.sum(power_alloc)

            lambda_low = th.where(power_sum > power_budget, lambda_low, lambda_mid)
            lambda_high = th.where(power_sum > power_budget, lambda_mid, lambda_high)

        lambda_opt = (lambda_high + lambda_low) / 2
        p_alloc = th.clamp(lambda_opt - inv_snr, min=0)

        return p_alloc

    # def water_filling(self, singular_values):
    #         """Solve the water-filling problem using bisection search."""
            
    #         # inverse SNR terms
    #         epsilon = 1e-8 # for numerical stability
    #         inv_snr = 1 / (singular_values**2 + epsilon)
            
    #         # initial lower and upper bounds for lambda
    #         lambda_low = jnp.min(inv_snr)  # At least as large as the worst SNR
    #         lambda_high = lambda_low + self.power_budget # Initial upper bound

    #         # bisection search for lambda
    #         # while lambda_high - lambda_low > tol:
    #         def bisection_fn(lambda_bounds, _):
    #             lambda_low, lambda_high, inv_snr = lambda_bounds
    #             lambda_mid = (lambda_high + lambda_low) / 2
    #             power_alloc = jnp.maximum(lambda_mid - inv_snr, 0)
    #             power_sum = jnp.sum(power_alloc)
    #             lambda_low_new = jnp.where(power_sum > self.power_budget, lambda_low, lambda_mid)
    #             lambda_high_new = jnp.where(power_sum > self.power_budget, lambda_mid, lambda_high)
    #             return (lambda_low_new, lambda_high_new, inv_snr), None

    #         lambda_bounds = (lambda_low, lambda_high, inv_snr)
    #         (lambda_low, lambda_high, _), _ = jax.lax.scan(bisection_fn, lambda_bounds, length=self.n_bisections)
            
    #         # Compute final power allocation
    #         lambda_opt = (lambda_high + lambda_low) / 2
    #         p_alloc = jnp.maximum(lambda_opt - inv_snr, 0)
            
    #         return p_alloc

    def modified_gram_schmidt(self, vectors: th.Tensor, eps=1e-8) -> th.Tensor:
        """
        adapted from https://github.com/tensorflow/probability/blob/main/tensorflow_probability/python/math/gram_schmidt.py
        fundamental change: while_loop replaced with scan
        Args:
        vectors: A Tensor of shape `[d, n]` of `d`-dim column vectors to
            orthonormalize.

        Returns:
        A Tensor of shape `[d, n]` corresponding to the orthonormalization.
        """
        vectors = vectors.clone()
        num_vectors = vectors.shape[1]
        for i in range(num_vectors - 1):
            v_i = vectors[:, i]
            norm = th.norm(v_i)
            u = th.nan_to_num(v_i / (norm + eps))
            weights = th.matmul(u, vectors)  # shape: [n]
            mask = th.arange(num_vectors, device=vectors.device) > i
            masked_weights = th.where(mask, weights, th.zeros_like(weights))
            vectors = vectors - th.ger(u, masked_weights)
        vec_norm = th.norm(vectors, dim=0, keepdim=True)
        return th.nan_to_num(vectors / (vec_norm + eps))
    
    def dynamics_forward_pass(self, linearization_point, obs, dropout_mask, dynamics):
        obs = obs.unsqueeze(0)
        if self.use_tanh_bijector:
            action = th.tanh(linearization_point.unsqueeze(0))
        else:
            action = linearization_point.unsqueeze(0)
        y_prime_mean, y_prime_log_var = dynamics(obs, action, dropout_mask)
        return (y_prime_mean.squeeze(0), y_prime_log_var.exp().squeeze(0))
        # zeros_tensor = th.zeros(1, 2, 63, device=action.device, dtype=action.dtype)
        # mock_u_seq = th.cat([action.unsqueeze(1), zeros_tensor], dim=1)
        # y_prime_mean, y_prime_log_var = dynamics(obs, mock_u_seq, dropout_mask)
        # return (y_prime_mean.squeeze(0)[-1,:], y_prime_log_var.exp().squeeze(0)[-1,:])

    def get_precoder(self, linearization_point, obs, dropout_mask, dynamics, low_rank_log_std_init):

        (F, y_prime_var) = jacrev(self.dynamics_forward_pass, has_aux=True)(linearization_point, obs, dropout_mask, dynamics) # [state_dim, action_dim]

        if self.subspace_basis_method == 'GS':
            precoder = self.modified_gram_schmidt(F.T)
        elif self.subspace_basis_method == 'normalize':
            precoder = F / (F.norm(dim=-1, keepdim=True) + 1e-8)
            precoder = precoder.T
        elif self.subspace_basis_method == 'UVT':
            U, S, Vh = th.linalg.svd(F, full_matrices=False)
            precoder = (U @ Vh).T
        elif self.subspace_basis_method == 'Ray':
            U, S, Vh = th.linalg.svd(F, full_matrices=False)  
            # Fix signs on U only
            u_abs = U.abs()
            u_max_idx = u_abs.argmax(dim=0, keepdim=True)  # (1, r)
            u_signs = th.sign(U[u_max_idx, th.arange(U.shape[1])])  # (1, r)
            U = U * u_signs
            # Apply the same sign flips to corresponding Vh rows to keep pairing
            Vh = Vh * u_signs.T  # broadcast sign flips along Vh rows
            # F: (m x d)
            # U: (m x r)       - left singular vectors
            # S: (r,)          - singular values (r = min(m, d))
            # Vt: (r x d)      - right singular vectors transposed
            P1 = th.zeros((6,6), device=F.device)  
            # P1: (m x m), here 6 x 6 as per your example
            P1[:3,:3] = th.eye(3, device=F.device)  
            # P1 now projects onto first 3 outputs (group 1)
            # Compute matrix C in the r-dimensional singular subspace:
            # U_r.T: (r x m), P1: (m x m), U_r: (m x r)
            # So P1 @ U_r is (m x r)
            # U_r.T @ (P1 @ U_r) is (r x r)
            # Inv(Sigma_r) is (r x r)
            # S shape: (r,) -- singular values
            d = 1.0 / S  # shape: (r,)
            M = U.T @ (P1 @ U)  # shape: (r, r)
            # scale rows by d[:, None], columns by d[None, :]
            C = d[:, None] * M * d[None, :] # C = Sigma_r_inv @ (U_r.T @ (P1 @ U_r)) @ Sigma_r_inv
            # C: (r x r) symmetric matrix for generalized eigenproblem

            w, Z = th.linalg.eigh(C)  
            # w: (r,) eigenvalues, sorted ascending by default
            # Z: (r x r) eigenvectors as columns

            w, idx = w.flip(0), th.argsort(w, descending=True)  
            # Reverse eigenvalues order to descending, idx orders eigenvectors accordingly
            Z = Z[:, idx]  
            # Reorder eigenvectors accordingly

            R = Z # R is a rotation matrix within the singular subspace, obtained from your generalized eigenproblem to “demix” output groups.
            # (r x r) rotation matrix in singular vector subspace

            precoder = Vh.T @ R  # V_new
            # V_r: (d x r), R: (r x r) -> V_new: (d x r)
            # New right singular vectors rotated to "demix" output groups
            # Now fix signs of precoder independently if you want, since rotation breaks pairing
            precoder_abs = precoder.abs()
            precoder_max_idx = precoder_abs.argmax(dim=0, keepdim=True)
            precoder_signs = th.sign(precoder[precoder_max_idx, th.arange(precoder.shape[1])])
            precoder = precoder * precoder_signs

        if self.learn_linearization:
            # F_tilde = (1. / th.sqrt(y_prime_var)[:, None] * F)
            # eigvals = th.linalg.eigvalsh(F_tilde @ F_tilde.T)
            # svdvals = th.sqrt(th.clamp(eigvals, min=0))  # for numerical stability
            # power_budget = F.shape[0] * th.tensor(low_rank_log_std_init).exp()**2
            # power_alloc = self.water_filling(svdvals, power_budget)

            # # Construct Sigma matrix
            # R = th.diag(y_prime_var)
            # if self.subspace_basis_method == 'UVT' or self.subspace_basis_method == 'Ray':
            #     Sigma = F @ Vh.T @ th.diag(power_alloc) @ Vh @ F.T + R
            # else:
            #     eigvals_FFT, U = th.linalg.eigh(F @ F.T)
            #     svdvals_F = th.sqrt(th.clamp(eigvals_FFT, min=0))
            #     Sigma = U @ th.diag(svdvals_F) @ th.diag(power_alloc) @ th.diag(svdvals_F) @ U.T + R

            # # Compute Cholesky and empowerment
            # L = th.linalg.cholesky(Sigma + 1e-4 * th.eye(Sigma.shape[-1], device=Sigma.device))
            # half_log_det_Sigma = th.log(th.diagonal(L)).sum()

            # empowerment = half_log_det_Sigma - 0.5 * th.log(y_prime_var).sum()

            empowerment = 2. * th.log(S).sum() # high SNR regime assumption
            # empowerment = th.tensor(0.)
        else:
            empowerment = th.ones(1)

        return precoder, empowerment

    def forward(self, linearization_point, obs, dynamics, low_rank_log_std_init, dropout_mask=None):
        if dropout_mask is None:
            precoder = vmap(self.get_precoder, in_dims=(0,0,None,None,None), randomness='different')(linearization_point, obs, dropout_mask, dynamics, low_rank_log_std_init)
        else:
            precoder = vmap(self.get_precoder, in_dims=(0,0,0,None,None), randomness='different')(linearization_point, obs, dropout_mask, dynamics, low_rank_log_std_init)
        return precoder # [batch_size, action_dim, z_dim]

class OnPolicyAlgorithm(BaseAlgorithm):
    """
    The base for On-Policy algorithms (ex: A2C/PPO).

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, ...)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param learning_rate: The learning rate, it can be a function
        of the current progress remaining (from 1 to 0)
    :param n_steps: The number of steps to run for each environment per update
        (i.e. batch size is n_steps * n_env where n_env is number of environment copies running in parallel)
    :param gamma: Discount factor
    :param gae_lambda: Factor for trade-off of bias vs variance for Generalized Advantage Estimator.
        Equivalent to classic advantage when set to 1.
    :param ent_coef: Entropy coefficient for the loss calculation
    :param vf_coef: Value function coefficient for the loss calculation
    :param max_grad_norm: The maximum value for the gradient clipping
    :param use_sde: Whether to use generalized State Dependent Exploration (gSDE)
        instead of action noise exploration (default: False)
    :param sde_sample_freq: Sample a new noise matrix every n steps when using gSDE
        Default: -1 (only sample at the beginning of the rollout)
    :param policy_base: The base policy used by this method
    :param tensorboard_log: the log location for tensorboard (if None, no logging)
    :param create_eval_env: Whether to create a second environment that will be
        used for evaluating the agent periodically. (Only available when passing string for the environment)
    :param monitor_wrapper: When creating an environment, whether to wrap it
        or not in a Monitor wrapper.
    :param policy_kwargs: additional arguments to be passed to the policy on creation
    :param verbose: the verbosity level: 0 no output, 1 info, 2 debug
    :param seed: Seed for the pseudo random generators
    :param device: Device (cpu, cuda, ...) on which the code should be run.
        Setting it to auto, the code will be run on the GPU if possible.
    :param _init_setup_model: Whether or not to build the network at the creation of the instance
    :param supported_action_spaces: The action spaces supported by the algorithm.
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule],
        n_steps: int,
        gamma: float,
        gae_lambda: float,
        ent_coef: float,
        vf_coef: float,
        max_grad_norm: float,
        use_sde: bool,
        sde_sample_freq: int,
        policy_base: Type[BasePolicy] = ActorCriticPolicy,
        tensorboard_log: Optional[str] = None,
        create_eval_env: bool = False,
        monitor_wrapper: bool = True,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        supported_action_spaces: Optional[Tuple[gym.spaces.Space, ...]] = None,
    ):

        super(OnPolicyAlgorithm, self).__init__(
            policy=policy,
            env=env,
            policy_base=policy_base,
            learning_rate=learning_rate,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            create_eval_env=create_eval_env,
            support_multi_env=True,
            seed=seed,
            tensorboard_log=tensorboard_log,
            supported_action_spaces=supported_action_spaces,
        )

        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.rollout_buffer = None

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)

        buffer_cls = DictRolloutBuffer if isinstance(self.observation_space, gym.spaces.Dict) else RolloutBuffer

        self.rollout_buffer = buffer_cls(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
        )
        self.policy = self.policy_class(  # pytype:disable=not-instantiable
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            use_sde=self.use_sde,
            **self.policy_kwargs  # pytype:disable=not-instantiable
        )
        self.policy = self.policy.to(self.device)

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():

                dropout_mask = []
                for dropout_rate, dyn_dim in zip(self.dynamics_dropout, self.net_arch_dyn):
                    if dropout_rate > 0:
                        keep_prob = 1 - dropout_rate
                        dropout_mask.append((th.rand((env.num_envs, dyn_dim), device='cpu') < keep_prob).to(th.float32) / keep_prob)
                    else:
                        dropout_mask.append(th.ones((env.num_envs, dyn_dim), device='cpu', dtype=th.float32))
                        
                
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy.forward(obs_tensor, dropout_mask[0])
            actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions
            # Clip the actions to avoid out of bound error
            if isinstance(self.action_space, gym.spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            # skip_outer = False
            # for info in infos:
            #     if info.get('bad_transition', False):
            #         skip_outer = True
            #         break

            # self._last_obs = new_obs
            # self._last_episode_starts = dones

            # if skip_outer:
            #     continue 

            next_obs = deepcopy(new_obs)
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                ):
                    next_obs[idx] = infos[idx]["terminal_observation"].copy()

            self.num_timesteps += env.num_envs

            # Give access to local variables
            callback.update_locals(locals())
            if callback.on_step() is False:
                return False

            self._update_info_buffer(infos)
            n_steps += 1

            if isinstance(self.action_space, gym.spaces.Discrete):
                # Reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # Handle timeout by bootstraping with value function
            # see GitHub issue #633
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value

            good_transitions = np.array([not info.get('bad_transition', False) for info in infos], dtype=bool)

            rollout_buffer.add(self._last_obs, actions, next_obs, good_transitions, dropout_mask[0], rewards, self._last_episode_starts, values, log_probs, dones)
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.on_rollout_end()

        return True

    def train(self) -> None:
        """
        Consume current rollout data and update policy parameters.
        Implemented by individual algorithms.
        """
        raise NotImplementedError

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "OnPolicyAlgorithm",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
    ) -> "OnPolicyAlgorithm":
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps, eval_env, callback, eval_freq, n_eval_episodes, eval_log_path, reset_num_timesteps, tb_log_name
        )

        callback.on_training_start(locals(), globals())

        self.policy.get_precoder = Precoder(self.subspace_basis_method, self.policy.use_tanh_bijector, self.policy.learn_linearization).forward

        while self.num_timesteps < total_timesteps:

            continue_training = self.collect_rollouts(self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps)

            if continue_training is False:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training infos
            if log_interval is not None and iteration % log_interval == 0:
                fps = int((self.num_timesteps - self._num_timesteps_at_start) / (time.time() - self.start_time))
                self.logger.record("time/iterations", iteration, exclude="tensorboard")
                if len(self.ep_info_buffer) > 0 and len(self.ep_info_buffer[0]) > 0:
                    self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                    self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
                self.logger.record("time/fps", fps)
                self.logger.record("time/time_elapsed", int(time.time() - self.start_time), exclude="tensorboard")
                self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
                self.logger.dump(step=self.num_timesteps)

            self.train()

        callback.on_training_end()

        return self

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "policy.optimizer"]

        return state_dicts, []