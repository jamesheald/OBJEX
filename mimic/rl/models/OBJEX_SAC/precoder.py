import torch as th

import torch.nn as nn
from torch.func import vmap, jacrev

class Precoder(nn.Module):
    def __init__(self, use_gram_schmidt=True):
        super().__init__()
        self.use_gram_schmidt = use_gram_schmidt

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
    
    def dynamics_forward_pass(self, linearization_point, obs, dynamics):
        obs = obs.unsqueeze(0)
        action = th.tanh(linearization_point.unsqueeze(0))
        y_prime_mean, _ = dynamics(obs, action)
        return y_prime_mean.squeeze(0)

    def get_precoder(self, linearization_point, obs, dynamics):

        F = jacrev(self.dynamics_forward_pass)(linearization_point, obs, dynamics) # [state_dim, action_dim]

        if self.use_gram_schmidt:
            # synergies = self.modified_gram_schmidt(F.T)
            U, _, Vh = th.linalg.svd(F, full_matrices=False)
            synergies = (U @ Vh).T
        else:
            synergies = F / (F.norm(dim=-1, keepdim=True) + 1e-8)
            synergies = synergies.T

        return synergies

    def forward(self, linearization_point, obs, dynamics):
        synergies = vmap(self.get_precoder, in_dims=(0,0,None), randomness='different')(linearization_point, obs, dynamics)
        return synergies # [batch_size, action_dim, z_dim]