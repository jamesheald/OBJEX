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

"""Probability distributions in JAX."""

import abc
import jax
import jax.numpy as jnp


class ParametricDistribution(abc.ABC):
  """Abstract class for parametric (action) distribution."""

  def __init__(self, param_size, postprocessor, event_ndims, reparametrizable):
    """Abstract class for parametric (action) distribution.

    Specifies how to transform distribution parameters (i.e. actor output)
    into a distribution over actions.

    Args:
      param_size: size of the parameters for the distribution
      postprocessor: bijector which is applied after sampling (in practice, it's
        tanh or identity)
      event_ndims: rank of the distribution sample (i.e. action)
      reparametrizable: is the distribution reparametrizable
    """
    self._param_size = param_size
    self._postprocessor = postprocessor
    self._event_ndims = event_ndims  # rank of events
    self._reparametrizable = reparametrizable
    assert event_ndims in [0, 1]

  @abc.abstractmethod
  def create_dist(self, parameters):
    """Creates distribution from parameters."""
    pass

  @property
  def param_size(self):
    return self._param_size

  @property
  def reparametrizable(self):
    return self._reparametrizable
  
  def precoder_postprocess(self, event, precoder_apply, observations):
    return self._postprocessor.forward(event, precoder_apply, observations)
  
  def precoder_sample_log_prob(self, parameters, seed, precoder_apply, observations):
     dist = self.create_dist(parameters)
     raw_actions = dist.sample(seed=seed)
     log_probs = dist.log_prob(raw_actions).sum(axis=-1)
     postprocessed_actions, fldj = self._postprocessor.forward_log_det_jacobian(raw_actions, precoder_apply, observations)
     log_probs -= fldj
     return raw_actions, postprocessed_actions, log_probs
  
  def precoder_log_prob_entropy(self, parameters, raw_actions, seed, precoder_apply, observations):
     dist = self.create_dist(parameters)
     log_probs = dist.log_prob(raw_actions).sum(axis=-1)
     _, fldj = self._postprocessor.forward_log_det_jacobian2(raw_actions, precoder_apply, observations)
     log_probs -= fldj
     entropy = dist.entropy().sum(axis=-1)
     _, fldj = self._postprocessor.forward_log_det_jacobian2(
        dist.sample(seed=seed), precoder_apply, observations
        )
     entropy += fldj
     return log_probs, entropy

  def precoder_mode(self, parameters, precoder_apply, observations):
    """Returns the mode of the postprocessed distribution."""
    return self.precoder_postprocess(self.create_dist(parameters).mode(), precoder_apply, observations)

  def postprocess(self, event):
    return self._postprocessor.forward(event)

  def inverse_postprocess(self, event):
    return self._postprocessor.inverse(event)

  def sample_no_postprocessing(self, parameters, seed):
    return self.create_dist(parameters).sample(seed=seed)

  def sample(self, parameters, seed):
    """Returns a sample from the postprocessed distribution."""
    return self.postprocess(self.sample_no_postprocessing(parameters, seed))

  def mode(self, parameters):
    """Returns the mode of the postprocessed distribution."""
    return self.postprocess(self.create_dist(parameters).mode())

  def log_prob(self, parameters, actions):
    """Compute the log probability of actions."""
    dist = self.create_dist(parameters)
    log_probs = dist.log_prob(actions)
    log_probs -= self._postprocessor.forward_log_det_jacobian(actions)
    if self._event_ndims == 1:
      log_probs = jnp.sum(log_probs, axis=-1)  # sum over action dimension
    return log_probs

  def entropy(self, parameters, seed):
    """Return the entropy of the given distribution."""
    dist = self.create_dist(parameters)
    entropy = dist.entropy()
    entropy += self._postprocessor.forward_log_det_jacobian(
        dist.sample(seed=seed)
    )
    if self._event_ndims == 1:
      entropy = jnp.sum(entropy, axis=-1)
    return entropy

class JacobianBijector:
    def __init__(self, d, linearization_point):
        self.d = d  # Dimension of input z
        self.linearization_point = linearization_point
        # self.ShoulderBijector = TanhBijector()
        # self.MusclesBijector = SigmoidBijector()
        self.ShoulderBijector = IdentityPostprocessor()
        self.MusclesBijector = IdentityPostprocessor()

    def forward(self, z, precoder, observations):
        muscles_no_bias = jnp.einsum('...mn,...n->...m', precoder, z[...,6:])
        muscles_bias = muscles_no_bias + self.linearization_point
        # muscles_bias = muscles_no_bias + jnp.broadcast_to(self.linearization_point, muscles_no_bias.shape)
        a = jnp.concatenate([self.ShoulderBijector.forward(z[...,:6]), self.MusclesBijector.forward(muscles_bias)], axis=-1)
        return a
    
    def total_forward_log_det_jacobian(self, z, precoder):
       
        muscles_no_bias = jnp.einsum('...mn,...n->...m', precoder, z[...,6:])
        muscles_bias = muscles_no_bias + self.linearization_point
        a = jnp.concatenate([self.ShoulderBijector.forward(z[...,:6]), self.MusclesBijector.forward(muscles_bias)], axis=-1)

        # tanh change of volume
        fldj = self.ShoulderBijector.forward_log_det_jacobian(z[...,:6]).sum(axis=-1)

        # sigmoid change of volume
        fldj = fldj + self.MusclesBijector.forward_log_det_jacobian(muscles_bias).sum(axis=-1)

        # precoder change of volume
        gram = jnp.einsum('...jk,...jm->...km', precoder, precoder)

        return a, fldj, gram
    
    def forward_log_det_jacobian2(self, z, precoder, observations):

        a, fldj, gram = self.total_forward_log_det_jacobian(z, precoder)
        
        logdet_gram = jax.vmap(jax.vmap(lambda g: 2 * jnp.log(jnp.diagonal(jnp.linalg.cholesky(g + 1e-5 * jnp.eye(g.shape[-1])))).sum()))(gram)
        fldj = fldj + 0.5 * logdet_gram

        return a, fldj
    
    def forward_log_det_jacobian(self, z, precoder, observations):

        a, fldj, gram = self.total_forward_log_det_jacobian(z, precoder)
        
        logdet_gram = jax.vmap(lambda g: 2 * jnp.log(jnp.diagonal(jnp.linalg.cholesky(g + 1e-5 * jnp.eye(g.shape[-1])))).sum())(gram)
        fldj = fldj + 0.5 * logdet_gram

        return a, fldj

class NormalJacobianSigmoidDistribution(ParametricDistribution):
  """Normal distribution followed by tanh."""

  def __init__(self, event_size, linearization_point, min_std=0.001, var_scale=1):
    """Initialize the distribution.

    Args:
      event_size: the size of events (i.e. actions).
      min_std: minimum std for the gaussian.
      var_scale: adjust the gaussian's scale parameter.
    """
    # We apply tanh to gaussian actions to bound them.
    # Normally we would use TransformedDistribution to automatically
    # apply tanh to the distribution.
    # We can't do it here because of tanh saturation
    # which would make log_prob computations impossible. Instead, most
    # of the code operate on pre-tanh actions and we take the postprocessor
    # jacobian into account in log_prob computations.
    super().__init__(
        param_size=2 * event_size,
        postprocessor=JacobianBijector(event_size, linearization_point),
        event_ndims=1,
        reparametrizable=True,
    )
    self._min_std = min_std
    self._var_scale = var_scale

  def create_dist(self, parameters):
    loc, scale = jnp.split(parameters, 2, axis=-1)
    scale = (jax.nn.softplus(scale) + self._min_std) * self._var_scale
    return _NormalDistribution(loc=loc, scale=scale)

class PrecoderBijector:
    def __init__(self, d):
        self.d = d  # Dimension of input z
        # self.ShoulderBijector = TanhBijector()
        # self.MusclesBijector = SigmoidBijector()
        self.ShoulderBijector = IdentityPostprocessor()
        self.MusclesBijector = IdentityPostprocessor()

    def forward(self, z, precoder_apply, observations):
        # composed_bijector = precoder_state.apply_fn(precoder_state.params, observations)
        # # x: z with shape (batch1, batch2, ..., d)
        # # Returns: a = f([x, 0, ..., 0]) with shape (batch1, batch2, ..., D)
        # x_pad = jnp.concatenate((x, jnp.zeros(x.shape[:-1] + (self.D - self.d,))), axis=-1)
        # return composed_bijector.forward(x_pad)
        a = jnp.concatenate([self.ShoulderBijector.forward(z[...,:6]), precoder_apply(z[...,6:], observations)], axis=-1)
        # a = jax.nn.sigmoid(5. * (a - 0.5))
        return a

    def inverse(self, y):
        # y: a with shape (batch1, batch2, ..., D)
        # Returns: z with shape (batch1, batch2, ..., d) or NaN for invalid samples
        z_pad = self.bijector.inverse(y)
        # Check if last D-d components are zero for each sample
        # is_valid = jnp.all(jnp.abs(z_pad[..., self.d:]) < 1e-6, axis=-1)  # Shape: (batch1, batch2, ...)
        z = z_pad[..., :self.d]  # Shape: (batch1, batch2, ..., d)
        # Where is_valid is False, set output to NaN
        # return jnp.where(is_valid[..., None], z, jnp.full_like(z, jnp.nan))
        return z
    
    def forward_log_det_jacobian2(self, x, precoder_apply, observations):
        # x: z with shape (batch1, batch2, ..., d)
        # Returns: 0.5 * log det(J^T J) for each sample, shape (batch1, batch2, ...)
        def forward_fn(z, observations):
            # composed_bijector = precoder_state.apply_fn(precoder_state.params, observations)
            # z_pad = jnp.concatenate((z, jnp.zeros(z.shape[:-1] + (self.D - self.d,))), axis=-1)
            # a = composed_bijector.forward(z_pad)
            a = precoder_apply(z, observations)
            return a, a
        
        def single_jvp(z):
            # Compute forward transformation
            # y = forward_fn(z, obs=obs)  # Shape: (batch1, batch2, ..., D)
            # Compute D x d Jacobian (df/dz) using jacfwd
            # y = forward_fn(z)
            Jac, y = jax.vmap(jax.vmap(jax.jacrev(forward_fn, has_aux=True)))(z, observations)  # Shape: (batch1, batch2, ..., D, d)
            # sig_fldj = self.MusclesBijector.forward_log_det_jacobian(y)
            # Jac = jnp.exp(sig_fldj[...,None]) * Jac
            # y = self.MusclesBijector.forward(y)
            gram = jnp.einsum('...jk,...jl->...kl', Jac, Jac)
            # print("y shape", z.shape)
            # print("z shape", z.shape)
            # Compute gram matrix: J^T J
            # gram = jnp.matmul(J.transpose(*range(J.ndim-2), J.ndim-1, J.ndim-2), J)
            # gram: (batch1, batch2, ..., d, d), e.g., (128, 23, 23)
            # Compute logdet
            # _, logdet_gram = jax.vmap(jax.vmap(jnp.linalg.slogdet))(gram)
            logdet_gram = jax.vmap(jax.vmap(lambda g: 2 * jnp.log(jnp.diagonal(jnp.linalg.cholesky(g + 1e-5 * jnp.eye(g.shape[-1])))).sum()))(gram)
            # logdet_gram = logdet_gram[1]  # Extract logdet
            return y, 0.5 * logdet_gram
        
        y, fldj = single_jvp(x[...,6:])  # Shape: (batch1, batch2, ...)
        a = jnp.concatenate([self.ShoulderBijector.forward(x[...,:6]), y], axis=-1)
        fldj = fldj + self.ShoulderBijector.forward_log_det_jacobian(x[...,:6]).sum(axis=-1)
        return a, fldj

    def forward_log_det_jacobian(self, x, precoder_apply, observations):
        # x: z with shape (batch1, batch2, ..., d)
        # Returns: 0.5 * log det(J^T J) for each sample, shape (batch1, batch2, ...)
        def forward_fn(z, observations):
            # composed_bijector = precoder_state.apply_fn(precoder_state.params, observations)
            # z_pad = jnp.concatenate((z, jnp.zeros(z.shape[:-1] + (self.D - self.d,))), axis=-1)
            # a = composed_bijector.forward(z_pad)
            a = precoder_apply(z, observations)
            return a, a
        
        def single_jvp(z):
            # Compute forward transformation
            # y = forward_fn(z, obs=obs)  # Shape: (batch1, batch2, ..., D)
            # Compute D x d Jacobian (df/dz) using jacfwd
            # y = forward_fn(z)
            Jac, y = jax.vmap(jax.jacrev(forward_fn, has_aux=True))(z, observations)  # Shape: (batch1, batch2, ..., D, d)
            # sig_fldj = self.MusclesBijector.forward_log_det_jacobian(y)
            # Jac = jnp.exp(sig_fldj[...,None]) * Jac
            # y = self.MusclesBijector.forward(y)
            gram = jnp.einsum('...jk,...jl->...kl', Jac, Jac)
            # print("y shape", z.shape)
            # print("z shape", z.shape)
            # Compute gram matrix: J^T J
            # gram = jnp.matmul(J.transpose(*range(J.ndim-2), J.ndim-1, J.ndim-2), J)
            # gram: (batch1, batch2, ..., d, d), e.g., (128, 23, 23)
            # Compute logdet
            # _, logdet_gram = jax.vmap(jnp.linalg.slogdet)(gram)
            logdet_gram = jax.vmap(lambda g: 2 * jnp.log(jnp.diagonal(jnp.linalg.cholesky(g + 1e-5 * jnp.eye(g.shape[-1])))).sum())(gram)
            # logdet_gram = logdet_gram[1]  # Extract logdet
            return y, 0.5 * logdet_gram

        
        # def single_jvp(z):
        #     # Create basis with batch dimensions
        #     basis = jnp.eye(self.d)[None]  # Shape: (1, d, d)
        #     batch_shape = z.shape[:-1]  # e.g., (128,) or ()
        #     for i, size in enumerate(batch_shape):
        #         basis = basis.repeat(size, axis=0)  # Shape: (batch1, batch2, ..., d, d)

        #     def jvp_per_basis(z, b):
        #         y, jvp_b = jax.jvp(lambda z: forward_fn(z), (z,), (b,))  # jvp_b: (D,)
        #         return y, jvp_b

        #     # Vectorize over basis columns
        #     y, J_cols = jax.vmap(jvp_per_basis, in_axes=(None, -1), out_axes=(None, 0))(z, basis)
        #     # J_cols: (batch1, batch2, ..., D, d), e.g., (128, 39, 23)
        #     # Compute gram matrix: J^T J for each sample
        #     gram = jnp.matmul(J_cols.transpose(*range(J_cols.ndim-2), J_cols.ndim-1, J_cols.ndim-2), J_cols)
        #     # gram: (batch1, batch2, ..., d, d), e.g., (128, 23, 23)
        #     # Compute logdet
        #     if gram.ndim > 2:
        #         sign, logdet_gram = jax.vmap(jnp.linalg.slogdet, in_axes=0)(gram)
        #         logdet_gram = logdet_gram[1]  # Extract logdet
        #     else:
        #         sign, logdet_gram = jnp.linalg.slogdet(gram)
        #     return y, 0.5 * logdet_gram

        # Vectorize over all batch dimensions
        # num_batch_dims = x.ndim - 1  # Number of batch dimensions
        # vmap_fn = single_jvp
        # for _ in range(num_batch_dims):
        #     vmap_fn = jax.vmap(vmap_fn, in_axes=0, out_axes=0)
        # y, fldj = vmap_fn(x)  # Shape: (batch1, batch2, ...)
        y, fldj = single_jvp(x[...,6:])  # Shape: (batch1, batch2, ...)
        a = jnp.concatenate([self.ShoulderBijector.forward(x[...,:6]), y], axis=-1)
        fldj = fldj + self.ShoulderBijector.forward_log_det_jacobian(x[...,:6]).sum(axis=-1)
        return a, fldj

class NormalPrecoderSigmoidDistribution(ParametricDistribution):
  """Normal distribution followed by tanh."""

  def __init__(self, event_size, min_std=0.001, var_scale=1):
    """Initialize the distribution.

    Args:
      event_size: the size of events (i.e. actions).
      min_std: minimum std for the gaussian.
      var_scale: adjust the gaussian's scale parameter.
    """
    # We apply tanh to gaussian actions to bound them.
    # Normally we would use TransformedDistribution to automatically
    # apply tanh to the distribution.
    # We can't do it here because of tanh saturation
    # which would make log_prob computations impossible. Instead, most
    # of the code operate on pre-tanh actions and we take the postprocessor
    # jacobian into account in log_prob computations.
    super().__init__(
        param_size=2 * event_size,
        postprocessor=PrecoderBijector(event_size),
        event_ndims=1,
        reparametrizable=True,
    )
    self._min_std = min_std
    self._var_scale = var_scale

  def create_dist(self, parameters):
    loc, scale = jnp.split(parameters, 2, axis=-1)
    scale = (jax.nn.softplus(scale) + self._min_std) * self._var_scale
    return _NormalDistribution(loc=loc, scale=scale)

class SigmoidBijector:
  """Shifted-and-scaled Sigmoid Bijector."""

  def __init__(self, slope=5.0, center=0.5, eps=1e-7):
      self.slope = slope
      self.center = center
      self.eps = eps  # for numerical stability in log terms

  def forward(self, x):
      # σ(slope * (x - center))
      return jax.nn.sigmoid(self.slope * (x - self.center))

  def inverse(self, y):
      # logit(y)/slope + center
      y = jnp.clip(y, self.eps, 1.0 - self.eps)  # avoid log(0)
      return self.center + (1.0 / self.slope) * jnp.log(y / (1.0 - y))

  def forward_log_det_jacobian(self, x):
      # log(slope) + log(sigmoid(s)) + log(1 - sigmoid(s)), with s = slope*(x-center)
      s = self.slope * (x - self.center)
      # use softplus for stability: log(sigmoid(s)) = -softplus(-s), log(1-sigmoid(s)) = -softplus(s)
      return jnp.log(self.slope) - jax.nn.softplus(-s) - jax.nn.softplus(s)

# # ----- Tests -----
# bij = SigmoidBijector()

# # Check inverse(forward(x)) ≈ x
# x = jnp.linspace(-2, 2, 10)
# y = bij.forward(x)
# x_recon = bij.inverse(y)
# print("recon error:", abs(x - x_recon).mean())

# grad_fn = jax.vmap(jax.grad(lambda xi: bij.forward(xi)))
# jacobian = grad_fn(x)  # shape (10,)
# logdet_from_grad = jnp.log(jnp.abs(jacobian))

# manual_logdet = jax.vmap(bij.forward_log_det_jacobian)(x)

# print("grad error:", abs(logdet_from_grad - manual_logdet).mean())

class NormalSigmoidDistribution(ParametricDistribution):
  """Normal distribution followed by tanh."""

  def __init__(self, event_size, min_std=0.001, var_scale=1):
    """Initialize the distribution.

    Args:
      event_size: the size of events (i.e. actions).
      min_std: minimum std for the gaussian.
      var_scale: adjust the gaussian's scale parameter.
    """
    # We apply tanh to gaussian actions to bound them.
    # Normally we would use TransformedDistribution to automatically
    # apply tanh to the distribution.
    # We can't do it here because of tanh saturation
    # which would make log_prob computations impossible. Instead, most
    # of the code operate on pre-tanh actions and we take the postprocessor
    # jacobian into account in log_prob computations.
    super().__init__(
        param_size=2 * event_size,
        postprocessor=SigmoidBijector(),
        event_ndims=1,
        reparametrizable=True,
    )
    self._min_std = min_std
    self._var_scale = var_scale

  def create_dist(self, parameters):
    loc, scale = jnp.split(parameters, 2, axis=-1)
    scale = (jax.nn.softplus(scale) + self._min_std) * self._var_scale
    return _NormalDistribution(loc=loc, scale=scale)

class _NormalDistribution:
  """Normal distribution."""

  def __init__(self, loc, scale):
    self.loc = loc
    self.scale = scale

  def sample(self, seed):
    return jax.random.normal(seed, shape=self.loc.shape) * self.scale + self.loc

  def mode(self):
    return self.loc

  def log_prob(self, x):
    log_unnormalized = -0.5 * jnp.square(x / self.scale - self.loc / self.scale)
    log_normalization = 0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(self.scale)
    return log_unnormalized - log_normalization

  def entropy(self):
    log_normalization = 0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(self.scale)
    entropy = 0.5 + log_normalization
    return entropy * jnp.ones_like(self.loc)

  def kl_divergence(self, old_dist: '_NormalDistribution'):
    """Computes KL(old_dist || self)."""
    return jnp.sum(
        jnp.log(self.scale / old_dist.scale + 1e-5)
        + (jnp.square(old_dist.scale) + jnp.square(old_dist.loc - self.loc))
        / (2.0 * jnp.square(self.scale))
        - 0.5,
        axis=-1,
    )


class TanhBijector:
  """Tanh Bijector."""

  def forward(self, x):
    return jnp.tanh(x)

  def inverse(self, y):
    return jnp.arctanh(y)

  def forward_log_det_jacobian(self, x):
    return 2.0 * (jnp.log(2.0) - x - jax.nn.softplus(-2.0 * x))


class NormalTanhDistribution(ParametricDistribution):
  """Normal distribution followed by tanh."""

  def __init__(self, event_size, min_std=0.001, var_scale=1):
    """Initialize the distribution.

    Args:
      event_size: the size of events (i.e. actions).
      min_std: minimum std for the gaussian.
      var_scale: adjust the gaussian's scale parameter.
    """
    # We apply tanh to gaussian actions to bound them.
    # Normally we would use TransformedDistribution to automatically
    # apply tanh to the distribution.
    # We can't do it here because of tanh saturation
    # which would make log_prob computations impossible. Instead, most
    # of the code operate on pre-tanh actions and we take the postprocessor
    # jacobian into account in log_prob computations.
    super().__init__(
        param_size=2 * event_size,
        postprocessor=TanhBijector(),
        event_ndims=1,
        reparametrizable=True,
    )
    self._min_std = min_std
    self._var_scale = var_scale

  def create_dist(self, parameters):
    loc, scale = jnp.split(parameters, 2, axis=-1)
    scale = (jax.nn.softplus(scale) + self._min_std) * self._var_scale
    return _NormalDistribution(loc=loc, scale=scale)


class IdentityPostprocessor:
  """Identity postprocessor."""

  def forward(self, x):
    return x

  def inverse(self, x):
    return x

  def forward_log_det_jacobian(self, x):
    return jnp.zeros_like(x)


class NormalDistribution(ParametricDistribution):
  """Normal distribution."""

  def __init__(self, event_size: int) -> None:
    """Initialize the distribution.

    Args:
      event_size: the size of events (i.e. actions).
    """
    super().__init__(
        param_size=event_size,
        postprocessor=IdentityPostprocessor(),
        event_ndims=1,
        reparametrizable=True,
    )

  def create_dist(self, parameters):
    return _NormalDistribution(*parameters)