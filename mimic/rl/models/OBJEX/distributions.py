"""Probability distributions."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import gym
import torch as th
from gym import spaces
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal, MultivariateNormal, Categorical, MixtureSameFamily, Independent

from stable_baselines3.common.preprocessing import get_action_dim

import numpy as np
from scipy.optimize import fsolve
import sys

class Distribution(ABC):
    """Abstract base class for distributions."""

    def __init__(self):
        super(Distribution, self).__init__()
        self.distribution = None

    @abstractmethod
    def proba_distribution_net(self, *args, **kwargs) -> Union[nn.Module, Tuple[nn.Module, nn.Parameter]]:
        """Create the layers and parameters that represent the distribution.

        Subclasses must define this, but the arguments and return type vary between
        concrete classes."""

    @abstractmethod
    def proba_distribution(self, *args, **kwargs) -> "Distribution":
        """Set parameters of the distribution.

        :return: self
        """

    @abstractmethod
    def log_prob(self, x: th.Tensor) -> th.Tensor:
        """
        Returns the log likelihood

        :param x: the taken action
        :return: The log likelihood of the distribution
        """

    @abstractmethod
    def entropy(self) -> Optional[th.Tensor]:
        """
        Returns Shannon's entropy of the probability

        :return: the entropy, or None if no analytical form is known
        """

    @abstractmethod
    def sample(self) -> th.Tensor:
        """
        Returns a sample from the probability distribution

        :return: the stochastic action
        """

    @abstractmethod
    def mode(self) -> th.Tensor:
        """
        Returns the most likely action (deterministic output)
        from the probability distribution

        :return: the stochastic action
        """

    def get_actions(self, deterministic: bool = False) -> th.Tensor:
        """
        Return actions according to the probability distribution.

        :param deterministic:
        :return:
        """
        if deterministic:
            return self.mode()
        return self.sample()

    @abstractmethod
    def actions_from_params(self, *args, **kwargs) -> th.Tensor:
        """
        Returns samples from the probability distribution
        given its parameters.

        :return: actions
        """

    @abstractmethod
    def log_prob_from_params(self, *args, **kwargs) -> Tuple[th.Tensor, th.Tensor]:
        """
        Returns samples and the associated log probabilities
        from the probability distribution given its parameters.

        :return: actions and log prob
        """


def sum_independent_dims(tensor: th.Tensor) -> th.Tensor:
    """
    Continuous actions are usually considered to be independent,
    so we can sum components of the ``log_prob`` or the entropy.

    :param tensor: shape: (n_batch, n_actions) or (n_batch,)
    :return: shape: (n_batch,)
    """
    if len(tensor.shape) > 1:
        tensor = tensor.sum(dim=1)
    else:
        tensor = tensor.sum()
    return tensor


class DiagGaussianDistribution(Distribution):
    """
    Gaussian distribution with diagonal covariance matrix, for continuous actions.

    :param action_dim:  Dimension of the action space.
    """

    def __init__(self, action_dim: int):
        super(DiagGaussianDistribution, self).__init__()
        self.action_dim = action_dim
        self.mean_actions = None
        self.log_std = None

    def proba_distribution_net(self, latent_dim: int, log_std_init: float = 0.0) -> Tuple[nn.Module, nn.Parameter]:
        """
        Create the layers and parameter that represent the distribution:
        one output will be the mean of the Gaussian, the other parameter will be the
        standard deviation (log std in fact to allow negative values)

        :param latent_dim: Dimension of the last layer of the policy (before the action layer)
        :param log_std_init: Initial value for the log standard deviation
        :return:
        """
        mean_actions = nn.Linear(latent_dim, self.action_dim)
        # TODO: allow action dependent std
        log_std = nn.Parameter(th.ones(self.action_dim) * log_std_init, requires_grad=True)
        return mean_actions, log_std

    def proba_distribution(self, mean_actions: th.Tensor, log_std: th.Tensor) -> "DiagGaussianDistribution":
        """
        Create the distribution given its parameters (mean, std)

        :param mean_actions:
        :param log_std:
        :return:
        """
        action_std = th.ones_like(mean_actions) * log_std.exp()
        self.distribution = Normal(mean_actions, action_std)
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        """
        Get the log probabilities of actions according to the distribution.
        Note that you must first call the ``proba_distribution()`` method.

        :param actions:
        :return:
        """
        log_prob = self.distribution.log_prob(actions)
        return sum_independent_dims(log_prob)

    def entropy(self) -> th.Tensor:
        return sum_independent_dims(self.distribution.entropy())

    def sample(self) -> th.Tensor:
        # Reparametrization trick to pass gradients
        return self.distribution.rsample()

    def mode(self) -> th.Tensor:
        return self.distribution.mean

    def actions_from_params(self, mean_actions: th.Tensor, log_std: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Update the proba distribution
        self.proba_distribution(mean_actions, log_std)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, mean_actions: th.Tensor, log_std: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Compute the log probability of taking an action
        given the distribution parameters.

        :param mean_actions:
        :param log_std:
        :return:
        """
        actions = self.actions_from_params(mean_actions, log_std)
        log_prob = self.log_prob(actions)
        return actions, log_prob


class SquashedDiagGaussianDistribution(DiagGaussianDistribution):
    """
    Gaussian distribution with diagonal covariance matrix, followed by a squashing function (tanh) to ensure bounds.

    :param action_dim: Dimension of the action space.
    :param epsilon: small value to avoid NaN due to numerical imprecision.
    """

    def __init__(self, action_dim: int, epsilon: float = 1e-6):
        super(SquashedDiagGaussianDistribution, self).__init__(action_dim)
        # Avoid NaN (prevents division by zero or log of zero)
        self.epsilon = epsilon
        self.gaussian_actions = None

    def proba_distribution(self, mean_actions: th.Tensor, log_std: th.Tensor) -> "SquashedDiagGaussianDistribution":
        super(SquashedDiagGaussianDistribution, self).proba_distribution(mean_actions, log_std)
        return self

    def log_prob(self, actions: th.Tensor, gaussian_actions: Optional[th.Tensor] = None) -> th.Tensor:
        # Inverse tanh
        # Naive implementation (not stable): 0.5 * torch.log((1 + x) / (1 - x))
        # We use numpy to avoid numerical instability
        if gaussian_actions is None:
            # It will be clipped to avoid NaN when inversing tanh
            gaussian_actions = TanhBijector.inverse(actions)

        # Log likelihood for a Gaussian distribution
        log_prob = super(SquashedDiagGaussianDistribution, self).log_prob(gaussian_actions)
        # Squash correction (from original SAC implementation)
        # this comes from the fact that tanh is bijective and differentiable
        log_prob -= th.sum(th.log(1 - actions ** 2 + self.epsilon), dim=1)
        return log_prob

    def entropy(self) -> Optional[th.Tensor]:
        # No analytical form,
        # entropy needs to be estimated using -log_prob.mean()
        return None

    def sample(self) -> th.Tensor:
        # Reparametrization trick to pass gradients
        self.gaussian_actions = super().sample()
        return th.tanh(self.gaussian_actions)

    def mode(self) -> th.Tensor:
        self.gaussian_actions = super().mode()
        # Squash the output
        return th.tanh(self.gaussian_actions)

    def log_prob_from_params(self, mean_actions: th.Tensor, log_std: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        action = self.actions_from_params(mean_actions, log_std)
        log_prob = self.log_prob(action, self.gaussian_actions)
        return action, log_prob


class CategoricalDistribution(Distribution):
    """
    Categorical distribution for discrete actions.

    :param action_dim: Number of discrete actions
    """

    def __init__(self, action_dim: int):
        super(CategoricalDistribution, self).__init__()
        self.action_dim = action_dim

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        """
        Create the layer that represents the distribution:
        it will be the logits of the Categorical distribution.
        You can then get probabilities using a softmax.

        :param latent_dim: Dimension of the last layer
            of the policy network (before the action layer)
        :return:
        """
        action_logits = nn.Linear(latent_dim, self.action_dim)
        return action_logits

    def proba_distribution(self, action_logits: th.Tensor) -> "CategoricalDistribution":
        self.distribution = Categorical(logits=action_logits)
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        return self.distribution.log_prob(actions)

    def entropy(self) -> th.Tensor:
        return self.distribution.entropy()

    def sample(self) -> th.Tensor:
        return self.distribution.sample()

    def mode(self) -> th.Tensor:
        return th.argmax(self.distribution.probs, dim=1)

    def actions_from_params(self, action_logits: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Update the proba distribution
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        actions = self.actions_from_params(action_logits)
        log_prob = self.log_prob(actions)
        return actions, log_prob


class MultiCategoricalDistribution(Distribution):
    """
    MultiCategorical distribution for multi discrete actions.

    :param action_dims: List of sizes of discrete action spaces
    """

    def __init__(self, action_dims: List[int]):
        super(MultiCategoricalDistribution, self).__init__()
        self.action_dims = action_dims

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        """
        Create the layer that represents the distribution:
        it will be the logits (flattened) of the MultiCategorical distribution.
        You can then get probabilities using a softmax on each sub-space.

        :param latent_dim: Dimension of the last layer
            of the policy network (before the action layer)
        :return:
        """

        action_logits = nn.Linear(latent_dim, sum(self.action_dims))
        return action_logits

    def proba_distribution(self, action_logits: th.Tensor) -> "MultiCategoricalDistribution":
        self.distribution = [Categorical(logits=split) for split in th.split(action_logits, tuple(self.action_dims), dim=1)]
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        # Extract each discrete action and compute log prob for their respective distributions
        return th.stack(
            [dist.log_prob(action) for dist, action in zip(self.distribution, th.unbind(actions, dim=1))], dim=1
        ).sum(dim=1)

    def entropy(self) -> th.Tensor:
        return th.stack([dist.entropy() for dist in self.distribution], dim=1).sum(dim=1)

    def sample(self) -> th.Tensor:
        return th.stack([dist.sample() for dist in self.distribution], dim=1)

    def mode(self) -> th.Tensor:
        return th.stack([th.argmax(dist.probs, dim=1) for dist in self.distribution], dim=1)

    def actions_from_params(self, action_logits: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Update the proba distribution
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        actions = self.actions_from_params(action_logits)
        log_prob = self.log_prob(actions)
        return actions, log_prob


class BernoulliDistribution(Distribution):
    """
    Bernoulli distribution for MultiBinary action spaces.

    :param action_dim: Number of binary actions
    """

    def __init__(self, action_dims: int):
        super(BernoulliDistribution, self).__init__()
        self.action_dims = action_dims

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        """
        Create the layer that represents the distribution:
        it will be the logits of the Bernoulli distribution.

        :param latent_dim: Dimension of the last layer
            of the policy network (before the action layer)
        :return:
        """
        action_logits = nn.Linear(latent_dim, self.action_dims)
        return action_logits

    def proba_distribution(self, action_logits: th.Tensor) -> "BernoulliDistribution":
        self.distribution = Bernoulli(logits=action_logits)
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        return self.distribution.log_prob(actions).sum(dim=1)

    def entropy(self) -> th.Tensor:
        return self.distribution.entropy().sum(dim=1)

    def sample(self) -> th.Tensor:
        return self.distribution.sample()

    def mode(self) -> th.Tensor:
        return th.round(self.distribution.probs)

    def actions_from_params(self, action_logits: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Update the proba distribution
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        actions = self.actions_from_params(action_logits)
        log_prob = self.log_prob(actions)
        return actions, log_prob


class StateDependentNoiseDistribution(Distribution):
    """
    Distribution class for using generalized State Dependent Exploration (gSDE).
    Paper: https://arxiv.org/abs/2005.05719

    It is used to create the noise exploration matrix and
    compute the log probability of an action with that noise.

    :param action_dim: Dimension of the action space.
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,)
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this ensures bounds are satisfied.
    :param learn_features: Whether to learn features for gSDE or not.
        This will enable gradients to be backpropagated through the features
        ``latent_sde`` in the code.
    :param epsilon: small value to avoid NaN due to numerical imprecision.
    """

    def __init__(
        self,
        action_dim: int,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        learn_features: bool = False,
        epsilon: float = 1e-6,
    ):
        super(StateDependentNoiseDistribution, self).__init__()
        self.action_dim = action_dim
        self.latent_sde_dim = None
        self.mean_actions = None
        self.log_std = None
        self.weights_dist = None
        self.exploration_mat = None
        self.exploration_matrices = None
        self._latent_sde = None
        self.use_expln = use_expln
        self.full_std = full_std
        self.epsilon = epsilon
        self.learn_features = learn_features
        if squash_output:
            self.bijector = TanhBijector(epsilon)
        else:
            self.bijector = None

    def get_std(self, log_std: th.Tensor) -> th.Tensor:
        """
        Get the standard deviation from the learned parameter
        (log of it by default). This ensures that the std is positive.

        :param log_std:
        :return:
        """
        if self.use_expln:
            # From gSDE paper, it allows to keep variance
            # above zero and prevent it from growing too fast
            below_threshold = th.exp(log_std) * (log_std <= 0)
            # Avoid NaN: zeros values that are below zero
            safe_log_std = log_std * (log_std > 0) + self.epsilon
            above_threshold = (th.log1p(safe_log_std) + 1.0) * (log_std > 0)
            std = below_threshold + above_threshold
        else:
            # Use normal exponential
            std = th.exp(log_std)

        if self.full_std:
            return std
        # Reduce the number of parameters:
        return th.ones(self.latent_sde_dim, self.action_dim).to(log_std.device) * std

    def sample_weights(self, log_std: th.Tensor, batch_size: int = 1) -> None:
        """
        Sample weights for the noise exploration matrix,
        using a centered Gaussian distribution.

        :param log_std:
        :param batch_size:
        """
        std = self.get_std(log_std)
        self.weights_dist = Normal(th.zeros_like(std), std)
        # Reparametrization trick to pass gradients
        self.exploration_mat = self.weights_dist.rsample()
        # Pre-compute matrices in case of parallel exploration
        self.exploration_matrices = self.weights_dist.rsample((batch_size,))

    def proba_distribution_net(
        self, latent_dim: int, log_std_init: float = -2.0, latent_sde_dim: Optional[int] = None
    ) -> Tuple[nn.Module, nn.Parameter]:
        """
        Create the layers and parameter that represent the distribution:
        one output will be the deterministic action, the other parameter will be the
        standard deviation of the distribution that control the weights of the noise matrix.

        :param latent_dim: Dimension of the last layer of the policy (before the action layer)
        :param log_std_init: Initial value for the log standard deviation
        :param latent_sde_dim: Dimension of the last layer of the features extractor
            for gSDE. By default, it is shared with the policy network.
        :return:
        """
        # Network for the deterministic action, it represents the mean of the distribution
        mean_actions_net = nn.Linear(latent_dim, self.action_dim)
        # When we learn features for the noise, the feature dimension
        # can be different between the policy and the noise network
        self.latent_sde_dim = latent_dim if latent_sde_dim is None else latent_sde_dim
        # Reduce the number of parameters if needed
        log_std = th.ones(self.latent_sde_dim, self.action_dim) if self.full_std else th.ones(self.latent_sde_dim, 1)
        # Transform it to a parameter so it can be optimized
        log_std = nn.Parameter(log_std * log_std_init, requires_grad=True)
        # Sample an exploration matrix
        self.sample_weights(log_std)
        return mean_actions_net, log_std

    def proba_distribution(
        self, mean_actions: th.Tensor, log_std: th.Tensor, latent_sde: th.Tensor
    ) -> "StateDependentNoiseDistribution":
        """
        Create the distribution given its parameters (mean, std)

        :param mean_actions:
        :param log_std:
        :param latent_sde:
        :return:
        """
        # Stop gradient if we don't want to influence the features
        self._latent_sde = latent_sde if self.learn_features else latent_sde.detach()
        variance = th.mm(self._latent_sde ** 2, self.get_std(log_std) ** 2)
        self.distribution = Normal(mean_actions, th.sqrt(variance + self.epsilon))
        return self

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        if self.bijector is not None:
            gaussian_actions = self.bijector.inverse(actions)
        else:
            gaussian_actions = actions
        # log likelihood for a gaussian
        log_prob = self.distribution.log_prob(gaussian_actions)
        # Sum along action dim
        log_prob = sum_independent_dims(log_prob)

        if self.bijector is not None:
            # Squash correction (from original SAC implementation)
            log_prob -= th.sum(self.bijector.log_prob_correction(gaussian_actions), dim=1)
        return log_prob

    def entropy(self) -> Optional[th.Tensor]:
        if self.bijector is not None:
            # No analytical form,
            # entropy needs to be estimated using -log_prob.mean()
            return None
        return sum_independent_dims(self.distribution.entropy())

    def sample(self) -> th.Tensor:
        noise = self.get_noise(self._latent_sde)
        actions = self.distribution.mean + noise
        if self.bijector is not None:
            return self.bijector.forward(actions)
        return actions

    def mode(self) -> th.Tensor:
        actions = self.distribution.mean
        if self.bijector is not None:
            return self.bijector.forward(actions)
        return actions

    def get_noise(self, latent_sde: th.Tensor) -> th.Tensor:
        latent_sde = latent_sde if self.learn_features else latent_sde.detach()
        # Default case: only one exploration matrix
        if len(latent_sde) == 1 or len(latent_sde) != len(self.exploration_matrices):
            return th.mm(latent_sde, self.exploration_mat)
        # Use batch matrix multiplication for efficient computation
        # (batch_size, n_features) -> (batch_size, 1, n_features)
        latent_sde = latent_sde.unsqueeze(1)
        # (batch_size, 1, n_actions)
        noise = th.bmm(latent_sde, self.exploration_matrices)
        return noise.squeeze(1)

    def actions_from_params(
        self, mean_actions: th.Tensor, log_std: th.Tensor, latent_sde: th.Tensor, deterministic: bool = False
    ) -> th.Tensor:
        # Update the proba distribution
        self.proba_distribution(mean_actions, log_std, latent_sde)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(
        self, mean_actions: th.Tensor, log_std: th.Tensor, latent_sde: th.Tensor
    ) -> Tuple[th.Tensor, th.Tensor]:
        actions = self.actions_from_params(mean_actions, log_std, latent_sde)
        log_prob = self.log_prob(actions)
        return actions, log_prob


class TanhBijector(object):
    """
    Bijective transformation of a probability distribution
    using a squashing function (tanh)
    TODO: use Pyro instead (https://pyro.ai/)

    :param epsilon: small value to avoid NaN due to numerical imprecision.
    """

    def __init__(self, epsilon: float = 1e-6):
        super(TanhBijector, self).__init__()
        self.epsilon = epsilon

    @staticmethod
    def forward(x: th.Tensor) -> th.Tensor:
        return th.tanh(x)

    @staticmethod
    def atanh(x: th.Tensor) -> th.Tensor:
        """
        Inverse of Tanh

        Taken from Pyro: https://github.com/pyro-ppl/pyro
        0.5 * torch.log((1 + x ) / (1 - x))
        """
        return 0.5 * (x.log1p() - (-x).log1p())

    @staticmethod
    def inverse(y: th.Tensor) -> th.Tensor:
        """
        Inverse tanh.

        :param y:
        :return:
        """
        eps = th.finfo(y.dtype).eps
        # Clip the action to avoid NaN
        return TanhBijector.atanh(y.clamp(min=-1.0 + eps, max=1.0 - eps))

    def log_prob_correction(self, x: th.Tensor) -> th.Tensor:
        # Squash correction (from original SAC implementation)
        return th.log(1.0 - th.tanh(x) ** 2 + self.epsilon)


def make_proba_distribution(
    action_space: gym.spaces.Space, use_sde: bool = False, dist_kwargs: Optional[Dict[str, Any]] = None
) -> Distribution:
    """
    Return an instance of Distribution for the correct type of action space

    :param action_space: the input action space
    :param use_sde: Force the use of StateDependentNoiseDistribution
        instead of DiagGaussianDistribution
    :param dist_kwargs: Keyword arguments to pass to the probability distribution
    :return: the appropriate Distribution object
    """
    if dist_kwargs is None:
        dist_kwargs = {}

    if isinstance(action_space, spaces.Box):
        assert len(action_space.shape) == 1, "Error: the action space must be a vector"
        cls = StateDependentNoiseDistribution if use_sde else FullGaussianDistribution
        return cls(get_action_dim(action_space), **dist_kwargs)
    elif isinstance(action_space, spaces.Discrete):
        return CategoricalDistribution(action_space.n, **dist_kwargs)
    elif isinstance(action_space, spaces.MultiDiscrete):
        return MultiCategoricalDistribution(action_space.nvec, **dist_kwargs)
    elif isinstance(action_space, spaces.MultiBinary):
        return BernoulliDistribution(action_space.n, **dist_kwargs)
    else:
        raise NotImplementedError(
            "Error: probability distribution, not implemented for action space"
            f"of type {type(action_space)}."
            " Must be of type Gym Spaces: Box, Discrete, MultiDiscrete or MultiBinary."
        )


def kl_divergence(dist_true: Distribution, dist_pred: Distribution) -> th.Tensor:
    """
    Wrapper for the PyTorch implementation of the full form KL Divergence

    :param dist_true: the p distribution
    :param dist_pred: the q distribution
    :return: KL(dist_true||dist_pred)
    """
    # KL Divergence for different distribution types is out of scope
    assert dist_true.__class__ == dist_pred.__class__, "Error: input distributions should be the same type"

    # MultiCategoricalDistribution is not a PyTorch Distribution subclass
    # so we need to implement it ourselves!
    if isinstance(dist_pred, MultiCategoricalDistribution):
        assert dist_pred.action_dims == dist_true.action_dims, "Error: distributions must have the same input space"
        return th.stack(
            [th.distributions.kl_divergence(p, q) for p, q in zip(dist_true.distribution, dist_pred.distribution)],
            dim=1,
        ).sum(dim=1)

    # Use the PyTorch kl_divergence implementation
    else:
        return th.distributions.kl_divergence(dist_true.distribution, dist_pred.distribution)
    
class FullGaussianDistribution(Distribution):
    """
    Gaussian distribution with diagonal covariance matrix, for continuous actions.

    :param action_dim:  Dimension of the action space.
    """

    def __init__(self, action_dim: int, epsilon: float = 1e-6, **kwargs):
        super(FullGaussianDistribution, self).__init__()
        self.action_dim = action_dim
        self.mean_actions = None
        self.log_std = None
        self.state_dependent_std = kwargs['state_dependent_std']
        self.num_controlled_variables = kwargs['num_controlled_variables']
        self.subspace_basis_method = kwargs['subspace_basis_method']
        self.use_tanh_bijector = kwargs['use_tanh_bijector']
        # self.linearization_point = kwargs['linearization_point']
        self.target_entropy = kwargs['target_entropy']
        self.couple_muscles_only = kwargs['couple_muscles_only']
        self.full_mean = kwargs['full_mean']
        self.fixed_low_rank_std = kwargs['fixed_low_rank_std']
        self.mixture_prior_init = kwargs['mixture_prior_init']
        self.state_dependent_mixture_weights = kwargs['state_dependent_mixture_weights']
        self.learn_linearization = kwargs['learn_linearization']
        self.low_rank_log_std_init = 0.
        self.gaussian_actions = None
        self.gaussian_actions_low_rank = None
        self.gaussian_actions_full_rank = None
        self.epsilon = epsilon # Avoid NaN (prevents division by zero or log of zero)
        self.precoders=None
        self.linearization_points=None
        self.idx_low=None
        self.idx_full=None

    def get_initial_log_std(self, log_std, shared_log_std=False):

        def entropy_gaussian(Sigma):

            k = self.action_dim
        
            return k/2*np.log(np.pi * 2 * np.exp(1)) + 0.5*np.log(np.linalg.det(Sigma))
        
        def get_Sigma(s, log_std, shared_log_std):

            cov_diag_factor = np.ones(self.action_dim,) * np.exp(s)**2

            precoder = np.eye(self.action_dim)[:,:self.num_controlled_variables]

            if shared_log_std:

                # cov_diag_factor = np.ones(self.action_dim,) * np.exp(s)**2
                cov_perturb_factor = precoder @ (np.eye(self.num_controlled_variables) * np.exp(s))

            else:

                # cov_diag_factor = np.ones(self.action_dim,) * np.exp(log_std)**2
                cov_perturb_factor = precoder @ (np.eye(self.num_controlled_variables) * np.exp(log_std))

            cov_perturb = cov_perturb_factor @ cov_perturb_factor.T
                
            Sigma = np.diag(cov_diag_factor) + cov_perturb
        
            return Sigma
        
        def get_Sigma_and_entropy(s, log_std, shared_log_std):
        
            Sigma = get_Sigma(s, log_std, shared_log_std)
            
            entropy = entropy_gaussian(Sigma)
        
            return Sigma, entropy
        
        def entropy_difference(s, target_entropy, log_std, shared_log_std):
        
            _, entropy = get_Sigma_and_entropy(s, log_std, shared_log_std)
            
            return entropy - target_entropy  # We want entropy - target_entropy = 0

        # calculate entropy in case where there is no low-rank component
        # target_log_std = -1.60
        target_log_std = self.target_entropy
        Sigma = np.eye(self.action_dim,) * np.exp(target_log_std)**2
        target_entropy = entropy_gaussian(Sigma)
        # target_entropy = self.target_entropy
        
        low_rank_log_std_init = fsolve(lambda s: entropy_difference(s, target_entropy, log_std, shared_log_std), x0=-2)[0]
        Sigma, entropy = get_Sigma_and_entropy(low_rank_log_std_init, log_std, shared_log_std)

        entropy_error = entropy - target_entropy

        print("target entropy =", target_entropy)
        print("entropy =", entropy)
        print("entropy error:", entropy_error)
        print("fsolve log std =", low_rank_log_std_init)

        if abs(entropy_error) > 1e-6:
            sys.exit("Entropy error is too large!")

        if shared_log_std:

            return low_rank_log_std_init, low_rank_log_std_init
        
        else:

            return log_std, low_rank_log_std_init

    def proba_distribution_net(self, latent_dim: int, log_std_init: float = 0.0) -> Tuple[nn.Module, nn.Parameter]:
        """
        Create the layers and parameter that represent the distribution:
        one output will be the mean of the Gaussian, the other parameter will be the
        standard deviation (log std in fact to allow negative values)

        :param latent_dim: Dimension of the last layer of the policy (before the action layer)
        :param log_std_init: Initial value for the log standard deviation
        :return:
        """

        if self.full_mean == 'highD':
            num_mean_parameters = self.action_dim
        elif self.full_mean == 'lowD' or self.full_mean == 'lowDproper':
            num_mean_parameters = self.num_controlled_variables
        elif self.full_mean == 'mixture':
            num_mean_parameters = self.action_dim + self.num_controlled_variables

        if self.mixture_prior_init is not None and self.state_dependent_mixture_weights:
            num_mixture_params = 1
            mixture_weight = th.tensor(0.) # dummy, unused
        else:
            num_mixture_params = 0
            if self.mixture_prior_init is not None:
                mixture_weight = nn.Parameter(th.ones(1) * th.logit(th.tensor(self.mixture_prior_init)), requires_grad=True)
            else:
                mixture_weight = th.tensor(0.) # dummy, unused

        # if self.mixture_prior_init is None:
            # self.low_rank_log_std_init = self.get_initial_log_std(log_std_init)

        if self.full_mean == 'lowD':
            self.init_log_std_init, self.low_rank_log_std_init = self.get_initial_log_std(log_std_init)
        elif self.full_mean == 'lowDproper' or self.full_mean == 'mixture':
            self.low_rank_log_std_init = log_std_init
            self.init_log_std_init = log_std_init
        else:
            self.init_log_std_init, self.low_rank_log_std_init = self.get_initial_log_std(log_std_init)
        # self.low_rank_log_std_init = log_std_init

        if self.mixture_prior_init is not None:
            self.init_log_std_init = 0.5*np.log(np.exp(self.init_log_std_init)**2/self.mixture_prior_init)
            self.low_rank_log_std_init = 0.5*np.log(np.exp(self.low_rank_log_std_init)**2/(1-self.mixture_prior_init))

        if self.state_dependent_std['diagonal']==False and self.state_dependent_std['low_rank']==False:
            mean_actions_and_log_std = nn.Linear(latent_dim, num_mean_parameters + num_mixture_params)
            # if self.mixture_prior_init is None:
            log_std = nn.Parameter(
                                        th.cat([
                                            th.full((self.action_dim,), self.init_log_std_init),
                                            th.full((self.num_controlled_variables,), self.low_rank_log_std_init)
                                        ]),
                                        requires_grad=True
                                    )
            # else:
                # log_std = nn.Parameter(th.ones(self.action_dim+self.num_controlled_variables) * self.init_log_std_init, requires_grad=True)
        elif self.state_dependent_std['diagonal']==False and self.state_dependent_std['low_rank']:
            mean_actions_and_log_std = nn.Linear(latent_dim, num_mean_parameters + self.num_controlled_variables + num_mixture_params)
            log_std = nn.Parameter(th.full((self.action_dim,), self.init_log_std_init), requires_grad=True)
        elif self.state_dependent_std['diagonal'] and self.state_dependent_std['low_rank']==False:
            mean_actions_and_log_std = nn.Linear(latent_dim, num_mean_parameters + self.action_dim + num_mixture_params)
            # if self.mixture_prior_init is None:
            log_std = nn.Parameter(th.ones(self.num_controlled_variables) * self.low_rank_log_std_init, requires_grad=True)
            # else:
                # log_std = nn.Parameter(th.ones(self.num_controlled_variables) * self.init_log_std_init, requires_grad=True)
        else:
            mean_actions_and_log_std = nn.Linear(latent_dim, num_mean_parameters + self.action_dim + self.num_controlled_variables + num_mixture_params)
            log_std = []

        # if self.learn_linearization:
        #     state_independent_linearization_point = nn.Parameter(th.ones(self.action_dim) * 0.2, requires_grad=True)
        # else:
        #     state_independent_linearization_point = th.ones(self.action_dim)

        # return mean_actions_and_log_std, log_std, mixture_weight, self.low_rank_log_std_init, state_independent_linearization_point
        return mean_actions_and_log_std, log_std, mixture_weight, self.low_rank_log_std_init

    def proba_distribution(self, mean_actions: th.Tensor, diagonal_log_std: th.Tensor, low_rank_std: th.Tensor, precoder: th.Tensor, mixture_weight: th.Tensor, empowerment, latent_mean, log_std_init: float = 0.0) -> "FullGaussianDistribution":
        """
        Create the distribution given its parameters (mean, std)

        :param mean_actions:
        :param log_std:
        :param precoder:
        :return:
        """
        if self.state_dependent_std['diagonal']:
            delta_log_std = th.full((self.action_dim,), self.init_log_std_init, device=diagonal_log_std.device, dtype=diagonal_log_std.dtype)
            diagonal_std = th.clamp(diagonal_log_std+delta_log_std[None], min=-20, max=0).exp()
        else:
            # diagonal_std = th.ones_like(mean_actions) * th.clamp(diagonal_log_std, min=-20, max=0).exp()
            diagonal_std = th.clamp(diagonal_log_std[None,:].repeat(mean_actions.shape[0],1), min=-20, max=0).exp()
        cov_diag_factor = diagonal_std**2

        if self.state_dependent_std['low_rank']:
            # if self.mixture_prior_init is None:
            low_rank_std = th.clamp(low_rank_std+self.low_rank_log_std_init, min=-20, max=0).exp()
            # else:
                # delta_log_std = th.full((self.action_dim,), self.init_log_std_init)
                # low_rank_std = th.clamp(low_rank_std+delta_log_std[None], min=-20, max=2).exp()
        else:
            if self.full_mean == 'mixture':
                low_rank_std = th.clamp(low_rank_std[None,:].repeat(latent_mean.shape[0],1), min=-20, max=0).exp()
            else:
                low_rank_std = th.clamp(low_rank_std[None,:].repeat(mean_actions.shape[0],1), min=-20, max=0).exp()
            if self.fixed_low_rank_std:
                low_rank_std = th.ones_like(low_rank_std) * th.exp(th.tensor(self.low_rank_log_std_init))

        self.precoder = precoder
        
        if self.full_mean == 'mixture':

            self.distribution_low_rank = Independent(
                Normal(loc=latent_mean, scale=low_rank_std),  # elementwise
                1  # number of event dimensions
                )
            self.distribution_full_rank = Independent(
                Normal(loc=mean_actions, scale=diagonal_std),
                1)
            # self.distribution_low_rank = MultivariateNormal(loc=latent_mean, covariance_matrix=th.diag_embed(low_rank_std**2))
            # self.distribution_full_rank = MultivariateNormal(loc=mean_actions, covariance_matrix=th.diag_embed(cov_diag_factor))

        else:

            cov_perturb_factor = precoder * low_rank_std.unsqueeze(1)

            cov_perturb = th.bmm(cov_perturb_factor, cov_perturb_factor.transpose(1, 2))

            if self.mixture_prior_init is None:

                covariance_matrix = th.diag_embed(cov_diag_factor) + cov_perturb

            else:

                # mixture covariance (common mean)
                B = mean_actions.shape[0]
                if self.state_dependent_mixture_weights:
                    p_diag = th.sigmoid(mixture_weight + th.logit(th.tensor(self.mixture_prior_init))).unsqueeze(-1)
                else:
                    p_diag = th.sigmoid(mixture_weight).expand(B).unsqueeze(-1).unsqueeze(-1)
                p_low_rank = 1.-p_diag
                covariance_matrix = p_diag * th.diag_embed(cov_diag_factor) + p_low_rank * cov_perturb

            if self.full_mean == 'lowDproper':
                self.distribution = MultivariateNormal(loc=latent_mean, covariance_matrix=th.diag_embed(low_rank_std**2))
            else:
                self.distribution = MultivariateNormal(loc=mean_actions, covariance_matrix=covariance_matrix)

        return self, diagonal_std, low_rank_std, th.sigmoid(mixture_weight).mean(), empowerment

    def log_prob(self, actions: th.Tensor, obs: th.Tensor, gaussian_actions: Optional[th.Tensor] = None) -> th.Tensor:
        """
        Get the log probabilities of actions according to the distribution.
        Note that you must first call the ``proba_distribution()`` method.

        :param actions:
        :return:
        """
        if self.use_tanh_bijector:

            def clip_actions(actions, eps=1e-6):
                return th.clamp(actions, -1.0 + eps, 1.0 - eps)

            def log_prob_correction_manifold(actor_actions, precoder, epsilon=1e-6):
                clipped = clip_actions(actor_actions)
                tanh_deriv = 1.0 - clipped**2  # [batch_size, muscle_dim]
                Jac = tanh_deriv.unsqueeze(2) * precoder  # [batch_size, muscle_dim, z_dim]
                JTJ = th.einsum("bij,bik->bjk", Jac, Jac)  # [batch_size, z_dim, z_dim]
                jitter = epsilon * th.eye(JTJ.shape[-1], device=JTJ.device, dtype=JTJ.dtype).unsqueeze(0)
                JTJ += jitter
                L = th.linalg.cholesky(JTJ)
                log_det = 2 * th.sum(th.log(th.diagonal(L, dim1=-2, dim2=-1)), dim=1)
                return -0.5 * log_det

            if self.full_mean == 'mixture':
                
                actions = actions.to(th.float64)
                if gaussian_actions is None:
                    # It will be clipped to avoid NaN when inversing tanh
                    gaussian_actions = TanhBijector.inverse(actions)
                gaussian_actions = gaussian_actions.to(th.float64)

                log_prob = th.empty(obs.shape[0], device=obs.device, dtype=th.float64)
                if len(self.idx_low) > 0:
                    precoders = self.precoders.to(th.float64)
                    z_action = th.linalg.lstsq(precoders, gaussian_actions[self.idx_low] - self.linearization_points).solution
                    log_prob[self.idx_low] = self.distribution_low_rank.log_prob(z_action)
                    log_prob[self.idx_low] += log_prob_correction_manifold(actions[self.idx_low], precoders)
                if len(self.idx_full) > 0:
                    log_prob[self.idx_full] = self.distribution_full_rank.log_prob(gaussian_actions[self.idx_full])
                    log_prob[self.idx_full] -= th.sum(th.log(1 - actions[self.idx_full] ** 2 + self.epsilon), dim=1)
                return log_prob.to(th.float32)

            elif self.full_mean == 'lowDproper':

                actions = actions.to(th.float64)
                if gaussian_actions is None:
                    # It will be clipped to avoid NaN when inversing tanh
                    gaussian_actions = TanhBijector.inverse(actions)
                gaussian_actions = gaussian_actions.to(th.float64)

                precoders = self.precoders.to(th.float64)

                # Remember to use GS or UVT (orthogonal basis)

                # log_prob = self.distribution.log_prob(th.linalg.lstsq(precoders, actions).solution).to(th.float64)
                z_action = th.linalg.lstsq(precoders, gaussian_actions - self.linearization_points).solution
                log_prob = self.distribution.log_prob(z_action).to(th.float64)

                # Add squash corrections
                log_prob += log_prob_correction_manifold(actions, precoders.to(th.float64))
                return log_prob.to(th.float32)
            
            else:

                actions = actions.to(th.float64)
                if gaussian_actions is None:
                    # It will be clipped to avoid NaN when inversing tanh
                    gaussian_actions = TanhBijector.inverse(actions)
                gaussian_actions = gaussian_actions.to(th.float64)

                # Log likelihood for a Gaussian distribution
                log_prob = self.distribution.log_prob(gaussian_actions).to(th.float64)
    
                # Squash correction (from original SAC implementation)
                # this comes from the fact that tanh is bijective and differentiable
                log_prob -= th.sum(th.log(1 - actions ** 2 + self.epsilon), dim=1)
                return log_prob.to(th.float32)
        else:
            if self.full_mean == 'mixture':
                log_prob = th.empty(obs.shape[0], device=obs.device, dtype=th.float64)
                if len(self.idx_low) > 0:
                    precoders = self.precoders.to(th.float64)
                    log_prob[self.idx_low] = self.distribution_low_rank.log_prob(th.linalg.lstsq(precoders, actions[self.idx_low].to(th.float64)).solution)
                if len(self.idx_full) > 0:
                    log_prob[self.idx_full] = self.distribution_full_rank.log_prob(actions[self.idx_full].to(th.float64))
                # log_prob = obs[:, -1] * log_prob_full_rank + (1.-obs[:, -1]) * log_prob_low_rank
            elif self.full_mean == 'lowDproper':
                precoders = self.precoders.to(th.float64)
                log_prob = self.distribution.log_prob(th.linalg.lstsq(precoders, actions.to(th.float64)).solution)
            else:
                log_prob = self.distribution.log_prob(actions)
            return log_prob

    def entropy(self) -> th.Tensor:
        # return sum_independent_dims(self.distribution.entropy())
        if self.use_tanh_bijector:
            return None
        else:
            if self.full_mean == 'mixture':
                num_low = self.distribution_low_rank.base_dist.loc.shape[0]
                num_full = self.distribution_full_rank.base_dist.loc.shape[0]
                device = self.distribution_low_rank.base_dist.loc.device
                entropy = th.empty(num_low + num_full, device=device, dtype=th.float32)
                if len(self.idx_low) > 0:
                    entropy[self.idx_low] = self.distribution_low_rank.entropy()
                if len(self.idx_full) > 0:
                    entropy[self.idx_full] = self.distribution_full_rank.entropy()
                return entropy
            else:
                return self.distribution.entropy()

    # def sample(self) -> th.Tensor:
    #     # Reparametrization trick to pass gradients
    #     return self.distribution.rsample()

    # def mode(self) -> th.Tensor:
    #     return self.distribution.mean

    def sample(self) -> th.Tensor:
        if self.use_tanh_bijector:
            if self.full_mean == 'mixture':
                num_low = self.distribution_low_rank.base_dist.loc.shape[0]
                num_full = self.distribution_full_rank.base_dist.loc.shape[0]
                device = self.distribution_low_rank.base_dist.loc.device
                actions = th.empty(num_low + num_full, self.action_dim, device=device, dtype=th.float32)
                if len(self.idx_low) > 0:
                    self.gaussian_actions_low_rank = self.distribution_low_rank.sample()
                    muscle_commands = th.bmm(self.precoders, self.gaussian_actions_low_rank.unsqueeze(-1)).squeeze(-1)
                    actions[self.idx_low] = th.tanh(self.linearization_points + muscle_commands)
                if len(self.idx_full) > 0:
                    self.gaussian_actions_full_rank = self.distribution_full_rank.sample()
                    actions[self.idx_full] = th.tanh(self.gaussian_actions_full_rank)
                return actions
            else:
                # Reparametrization trick to pass gradients
                # self.gaussian_actions = self.distribution.rsample()
                self.gaussian_actions = self.distribution.sample()
                if self.full_mean == 'lowDproper':
                    muscle_commands = th.bmm(self.precoders, self.gaussian_actions.unsqueeze(-1)).squeeze(-1)
                    return th.tanh(self.linearization_points + muscle_commands)
                else:
                    return th.tanh(self.gaussian_actions)
        else:
            # return self.distribution.rsample()
            if self.full_mean == 'mixture':
                num_low = self.distribution_low_rank.base_dist.loc.shape[0]
                num_full = self.distribution_full_rank.base_dist.loc.shape[0]
                device = self.distribution_low_rank.base_dist.loc.device
                actions = th.empty(num_low + num_full, self.action_dim, device=device, dtype=th.float32)
                if len(self.idx_low) > 0:
                    samp = self.distribution_low_rank.sample()
                    muscle_commands = th.bmm(self.precoders, samp.unsqueeze(-1)).squeeze(-1)
                    actions[self.idx_low] = self.linearization_points + muscle_commands
                if len(self.idx_full) > 0:
                    actions[self.idx_full] = self.distribution_full_rank.sample()
                return actions
                
            elif self.full_mean == 'lowDproper':
                samp = self.distribution.sample()
                muscle_commands = th.bmm(self.precoders, samp.unsqueeze(-1)).squeeze(-1)
                return self.linearization_points + muscle_commands
            else:
                return self.distribution.sample()


    def mode(self) -> th.Tensor:
        if self.use_tanh_bijector:
            if self.full_mean == 'mixture':
                num_low = self.distribution_low_rank.base_dist.loc.shape[0]
                num_full = self.distribution_full_rank.base_dist.loc.shape[0]
                device = self.distribution_low_rank.base_dist.loc.device
                actions = th.empty(num_low + num_full, self.action_dim, device=device, dtype=th.float32)
                if len(self.idx_low) > 0:
                    self.gaussian_actions_low_rank = self.distribution_low_rank.mean
                    muscle_commands = th.bmm(self.precoders, self.gaussian_actions_low_rank.unsqueeze(-1)).squeeze(-1)
                    actions[self.idx_low] = th.tanh(self.linearization_points + muscle_commands)
                if len(self.idx_full) > 0:
                    self.gaussian_actions_full_rank = self.distribution_full_rank.mean
                    actions[self.idx_full] = th.tanh(self.gaussian_actions_full_rank)
                return actions
            else:
                self.gaussian_actions = self.distribution.mean
                # Squash the output
                if self.full_mean == 'lowDproper':
                    muscle_commands = th.bmm(self.precoders, self.gaussian_actions.unsqueeze(-1)).squeeze(-1)
                    return th.tanh(self.linearization_points + muscle_commands)
                else:
                    return th.tanh(self.gaussian_actions)
        else:
            if self.full_mean == 'mixture':
                num_low = self.distribution_low_rank.base_dist.loc.shape[0]
                num_full = self.distribution_full_rank.base_dist.loc.shape[0]
                device = self.distribution_low_rank.base_dist.loc.device
                actions = th.empty(num_low + num_full, self.action_dim, device=device, dtype=th.float32)
                if len(self.idx_low) > 0:
                    muscle_commands = th.bmm(self.precoders, self.distribution_low_rank.mean.unsqueeze(-1)).squeeze(-1)
                    actions[self.idx_low] = self.linearization_points + muscle_commands
                if len(self.idx_full) > 0:
                    actions[self.idx_full] = self.distribution_full_rank.mean
                return actions
            elif self.full_mean == 'lowDproper':
                muscle_commands = th.bmm(self.precoders, self.distribution.mean.unsqueeze(-1)).squeeze(-1)
                return self.linearization_points + muscle_commands
            else:
                return self.distribution.mean

    def actions_from_params(self, mean_actions: th.Tensor, log_std: th.Tensor, synergies: th.Tensor, deterministic: bool = False) -> th.Tensor:
        # Update the proba distribution
        # self.proba_distribution(mean_actions, log_std, synergies)
        # return self.get_actions(deterministic=deterministic)
        return None

    def log_prob_from_params(self, mean_actions: th.Tensor, log_std: th.Tensor, synergies: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        Compute the log probability of taking an action
        given the distribution parameters.

        :param mean_actions:
        :param log_std:
        :return:
        """
        # actions = self.actions_from_params(mean_actions, log_std, synergies)
        # log_prob = self.log_prob(actions)
        # return actions, log_prob
        return None