import torch as th
import torch.nn as nn
import torch.nn.functional as F

class Dynamics(nn.Module):
    def __init__(self, action_dim, net_arch_dyn, dynamics_observations, controlled_variables, drop_out_rates, bottleneck_actions, mse_loss, num_contact_obs):
        super().__init__()
        # self.dynamics_observations = dynamics_observations[:-(len(controlled_variables)+num_contact_obs+8+21)] + dynamics_observations[-len(controlled_variables):] # remove goals and time variables obs
        # self.dynamics_observations = dynamics_observations[:-(len(controlled_variables)+8)] + dynamics_observations[-len(controlled_variables):] # remove time obs (dynamics are time independent)
        self.dynamics_observations = dynamics_observations[:-8]
        self.bottleneck_actions = bottleneck_actions
        self.mse_loss = mse_loss
        self.drop_out_rates = drop_out_rates
        bottleneck_dim = min(len(controlled_variables), action_dim)
        self.state_independent_dynamics = False

        for i, h_dim in enumerate(net_arch_dyn):
            if net_arch_dyn[i] == -1:
                net_arch_dyn[i] = len(controlled_variables)

        if self.bottleneck_actions:
            layers = []
            for i, h_dim in enumerate(net_arch_dyn):
                seq = nn.Sequential(
                    nn.Linear(action_dim if i == 0 else net_arch_dyn[i - 1], h_dim),
                    nn.LayerNorm(h_dim),
                    nn.ReLU(),
                    # nn.Dropout(drop_out_rates[i]) if drop_out_rates[i] > 0 else nn.Identity()
                    # nn.Identity()
                )
                layers.append(seq)
            self.bottleneck = nn.ModuleList(layers)
            self.bottleneck_out = nn.Linear(net_arch_dyn[-1], bottleneck_dim)
            input_dim = len(self.dynamics_observations) + bottleneck_dim
        else:
            input_dim =len(self.dynamics_observations) + action_dim

        if self.state_independent_dynamics:
            input_dim -= len(self.dynamics_observations)

        layers = []
        for i, h_dim in enumerate(net_arch_dyn):
            seq = nn.Sequential(
                nn.Linear(input_dim if i == 0 else net_arch_dyn[i - 1], h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                # nn.Dropout(drop_out_rates[i]) if drop_out_rates[i] > 0 else nn.Identity()
            )
            layers.append(seq)
        
        self.dynamics = nn.ModuleList(layers)
        # if self.mse_loss:
        #     self.dynamics_out = nn.Linear(net_arch_dyn[-1], len(controlled_variables))
        # else:
        #     self.dynamics_out = nn.Linear(net_arch_dyn[-1], len(controlled_variables) * 2)
        self.dynamics_out = nn.Linear(net_arch_dyn[-1], len(controlled_variables))

    def get_log_var(self, x):
        sigma = F.softplus(x) + 1e-6
        log_var = 2 * th.log(sigma)
        return log_var

    def forward(self, obs, u, mask):

        # if self.bottleneck_actions:
        #     x = u.clone()
        #     for layer in self.bottleneck:
        #         x = layer(x)
        #     m = self.bottleneck_out(x)
        #     x = th.cat((obs[..., self.dynamics_observations], m), dim=-1)
        # else:
        #     # obs, u: [batch, dim]
        #     if self.state_independent_dynamics:
        #         x = u.clone()
        #     else:
        #         x = th.cat((obs[..., self.dynamics_observations], u), dim=-1)
        x = th.cat((obs[..., self.dynamics_observations], u), dim=-1)

        for layer_i, layer in enumerate(self.dynamics):
            x = layer(x)
            if self.drop_out_rates[layer_i] > 0 and mask is not None:
                # x = x * mask[layer_i].to(device='cuda', non_blocking=True)
                x = x * mask.to(device='cuda', non_blocking=True)
        x = self.dynamics_out(x)

        if self.mse_loss:
            return x, x*0.
            # s_prime_mean, s_prime_scale = th.chunk(x, 2, dim=-1)
            # s_prime_log_var = self.get_log_var(s_prime_scale)
            # return s_prime_mean, s_prime_log_var*0.
        else:
            s_prime_mean, s_prime_scale = th.chunk(x, 2, dim=-1)
            s_prime_log_var = self.get_log_var(s_prime_scale)
            return s_prime_mean, s_prime_log_var