import torch as th
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class GRUDynamics(nn.Module):
    """
    A GRU-based dynamics model that takes an initial state and a sequence of
    actions to predict the next state.

    Args:
        action_dim (int): The dimensionality of the action space.
        net_arch_dyn (List[int]): A list of integers representing the size
            of the hidden layers for the readout network.
        dynamics_observations (List[str]): A list of observation names to
            be used as input to the model.
        controlled_variables (List[str]): A list of variables that the
            dynamics model predicts.
        drop_out_rates (List[float]): Dropout rates for the layers.
        bottleneck_actions (bool): Flag for bottlenecking actions.
        mse_loss (bool): If True, the model predicts a single value (mean).
            If False, it predicts a mean and log variance.
        num_contact_obs (int): The number of contact observations.
    """
    def __init__(self, 
                 action_dim: int, 
                 net_arch_dyn: List[int], 
                 dynamics_observations: List[str], 
                 controlled_variables: List[str], 
                 drop_out_rates: List[float], 
                 bottleneck_actions: bool, 
                 mse_loss: bool, 
                 num_contact_obs: int):
        super().__init__()

        # These parameters are adapted from your original code
        # We will use the first layer size in net_arch_dyn as the GRU hidden size
        assert len(net_arch_dyn) >= 1, "net_arch_dyn must have at least one layer for the GRU's hidden size."
        
        self.dynamics_observations = dynamics_observations[:-(len(controlled_variables) + 8)] + dynamics_observations[-len(controlled_variables):]
        self.controlled_variables = controlled_variables
        self.bottleneck_actions = bottleneck_actions
        self.mse_loss = mse_loss
        self.drop_out_rates = drop_out_rates
        self.state_independent_dynamics = False

        gru_hidden_size = net_arch_dyn[0]
        # The input to the GRU is the action sequence
        gru_input_size = action_dim

        # A linear layer to process the initial observation into the GRU's hidden state
        obs_input_size = len(self.dynamics_observations)
        self.obs_to_h0 = nn.Sequential(
            nn.Linear(obs_input_size, gru_hidden_size),
            nn.ReLU()
        )

        # --- Manual GRU Implementation for vmap compatibility ---
        # The original nn.GRUCell causes a slow fallback for vmap.
        # We now manually define the linear layers for the GRU gates to ensure full
        # compatibility and better performance.

        # Input-to-hidden weights and biases
        self.w_ir = nn.Linear(gru_input_size, gru_hidden_size)
        self.w_iz = nn.Linear(gru_input_size, gru_hidden_size)
        self.w_in = nn.Linear(gru_input_size, gru_hidden_size)
        
        # Hidden-to-hidden weights and biases
        self.w_hr = nn.Linear(gru_hidden_size, gru_hidden_size, bias=False)
        self.w_hz = nn.Linear(gru_hidden_size, gru_hidden_size, bias=False)
        self.w_hn = nn.Linear(gru_hidden_size, gru_hidden_size, bias=False)

        # A readout network that takes the GRU hidden states and outputs the prediction
        readout_layers = []
        # The first layer takes the GRU hidden state
        input_dim_readout = gru_hidden_size
        for i, h_dim in enumerate(net_arch_dyn):
            # We skip the first layer size since it's used for the GRU's hidden size
            if i == 0:
                continue
            
            readout_layers.append(
                nn.Sequential(
                    nn.Linear(input_dim_readout, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.ReLU(),
                )
            )
            input_dim_readout = h_dim
        
        # If there are no additional layers in net_arch_dyn, use the GRU hidden size as the final input
        final_readout_dim = net_arch_dyn[-1] if len(net_arch_dyn) > 1 else gru_hidden_size
        self.readout = nn.ModuleList(readout_layers)
        
        # The final output layer, as in your original code
        if self.mse_loss:
            self.dynamics_out = nn.Linear(final_readout_dim, len(controlled_variables))
        else:
            self.dynamics_out = nn.Linear(final_readout_dim, len(controlled_variables) * 2)

    def get_log_var(self, x):
        """Calculates log variance from the output scale."""
        sigma = F.softplus(x) + 1e-6
        log_var = 2 * th.log(sigma)
        return log_var

    def forward(self, obs: th.Tensor, u_seq: th.Tensor, mask: th.Tensor = None):
        """
        Forward pass for the GRU-based dynamics model using a manual, vmap-compatible GRU.

        Args:
            obs (th.Tensor): The initial observation (state).
                             Shape: (batch_size, obs_dim)
            u_seq (th.Tensor): The sequence of actions.
                               Shape: (batch_size, sequence_length, action_dim)
            mask (th.Tensor, optional): A mask for padded sequences.
                                        Shape: (batch_size, sequence_length).
                                        Defaults to None.

        Returns:
            A tuple containing the predicted next state mean and log variance
            for each timestep in the action sequence.
            Shape: (batch_size, sequence_length, controlled_variables_dim)
        """
        # Ensure tensors are on the same device as the model
        device = next(self.parameters()).device
        obs = obs.to(device)
        u_seq = u_seq.to(device)
        
        # 1. Process the initial observation to get the initial hidden state
        batch_size, sequence_length, _ = u_seq.shape
        initial_obs_subset = obs[..., self.dynamics_observations]
        h0 = self.obs_to_h0(initial_obs_subset)
        
        # --- Manual GRU Forward Pass ---
        hidden_states = []
        hx = h0
        for t in range(sequence_length):
            # The current input u_t has shape (batch_size, action_dim)
            u_t = u_seq[:, t, :]
            
            # Compute the gates manually
            # r_t = sigmoid(W_ir * u_t + W_hr * h_{t-1} + b_ir + b_hr)
            # z_t = sigmoid(W_iz * u_t + W_hz * h_{t-1} + b_iz + b_hz)
            # n_t = tanh(W_in * u_t + r_t * (W_hn * h_{t-1}) + b_in + b_hn)
            # h_t = (1 - z_t) * n_t + z_t * h_{t-1}
            
            # The bias terms are handled by nn.Linear
            r = th.sigmoid(self.w_ir(u_t) + self.w_hr(hx))
            z = th.sigmoid(self.w_iz(u_t) + self.w_hz(hx))
            n = th.tanh(self.w_in(u_t) + r * self.w_hn(hx))
            
            # Update the hidden state
            hx = (1 - z) * n + z * hx
            hidden_states.append(hx)

        # Stack the hidden states to get a tensor of shape (sequence_length, batch_size, hidden_size)
        gru_output = th.stack(hidden_states, dim=0)
        # Reshape to (batch_size, sequence_length, hidden_size) to match the nn.GRU output
        gru_output = gru_output.permute(1, 0, 2)
        
        # Reshape to (batch_size * sequence_length, hidden_size)
        x = gru_output.reshape(-1, gru_output.shape[-1])

        # 2. Apply the readout network
        for layer in self.readout:
            x = layer(x)
        
        # 3. Get the final output
        x = self.dynamics_out(x)
        
        # 4. Reshape the output back to (batch_size, sequence_length, output_dim)
        output_dim = len(self.controlled_variables)
        if not self.mse_loss:
            output_dim *= 2
        x = x.view(batch_size, sequence_length, output_dim)

        if self.mse_loss:
            return x, x*0.
        else:
            s_prime_mean, s_prime_scale = th.chunk(x, 2, dim=-1)
            s_prime_log_var = self.get_log_var(s_prime_scale)
            return s_prime_mean, s_prime_log_var