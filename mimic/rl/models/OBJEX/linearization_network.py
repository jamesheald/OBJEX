import torch.nn as nn
import torch as th

class Linearize(nn.Module):
    def __init__(self, action_dim, net_arch_lin, policy_observations, drop_out_rates, use_tanh_bijector):
        super().__init__()
        self.policy_observations = policy_observations
        self.use_tanh_bijector = use_tanh_bijector
        self.state_independent_linearize = False

        if self.state_independent_linearize:

            self.register_parameter('linearization_point', nn.Parameter(th.zeros(action_dim).to('cuda'), requires_grad=True))

        else:

            # Build dynamics network
            layers = []
            for i, h_dim in enumerate(net_arch_lin):
                seq = nn.Sequential(
                    nn.Linear(len(policy_observations) if i == 0 else net_arch_lin[i - 1], h_dim),
                    nn.LayerNorm(h_dim),
                    nn.ReLU(),
                    nn.Dropout(drop_out_rates[i]) if drop_out_rates[i] > 0 else nn.Identity()
                )
                layers.append(seq)
            
            self.linearize = nn.ModuleList(layers)
            self.linearize_out = nn.Linear(net_arch_lin[-1], action_dim)

    def forward(self, obs):

        if self.state_independent_linearize:

            if self.use_tanh_bijector:
                return self.linearization_point[None].repeat(obs.shape[0],1)
            else:
                return th.tanh(self.linearization_point[None].repeat(obs.shape[0],1))

        else:

            x = obs[..., self.policy_observations]

            for layer in self.linearize:
                x = layer(x)
            x = self.linearize_out(x)

            if self.use_tanh_bijector:
                return x
            else:
                return th.tanh(x)