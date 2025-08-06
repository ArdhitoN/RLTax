import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class AgentPolicy(nn.Module):
    """Policy network for agents in the AI Economist simulation."""
    def __init__(self, num_channels=7, num_nonspatial=105, num_actions=50, hidden_size=128):
        """
        Initialize the agent policy network.
        
        Args:
            num_channels (int): Number of spatial grid cell types (e.g., empty, water, stone).
            num_nonspatial (int): Size of non-spatial observation vector:
                - inventory: 3 (stone, wood, coin)
                - build_skill: 1
                - market: 2 type of resource x 4 × 11 values each = 44 (own_bids, own_asks, others_bids, others_asks for stone and wood)
                - tax_info: 7 (tax rates) + 1 (time_in_period) + 4 (prev_incomes) + 1 (marginal_rate) = 13
                Total: 3 + 1 + 88 + 13 = 105
            
            num_actions (int): Number of possible actions (50: NO-OP, move, build, trade).
            hidden_size (int): Size of hidden layers.
        """
        super(AgentPolicy, self).__init__()
        # Convolutional layers for spatial input (11x11 grid)
        self.conv1 = nn.Conv2d(num_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc_spatial = nn.Linear(64 * 11 * 11, hidden_size)
        
        # Fully connected layers for non-spatial input (inventory, market, etc.)
        self.fc_nonspatial = nn.Linear(num_nonspatial, hidden_size)
        
        # LSTM for temporal dependencies
        self.lstm = nn.LSTM(hidden_size * 2, hidden_size)
        
        # Output heads: action logits and value estimate
        self.action_head = nn.Linear(hidden_size, num_actions)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, spatial, nonspatial, hidden):
        """
        Forward pass to compute action logits and value.
        
        Args:
            spatial (torch.Tensor): Spatial observation (batch_size, num_channels, 11, 11).
            nonspatial (torch.Tensor): Non-spatial observation (batch_size, num_nonspatial).
            hidden (tuple): LSTM hidden state (h_0, c_0).
        
        Returns:
            action_logits (torch.Tensor): Logits for action probabilities.
            value (torch.Tensor): Estimated value of the state.
            hidden (tuple): Updated LSTM hidden state.
        """
        # Process spatial input
        x_spatial = F.relu(self.conv1(spatial))
        x_spatial = F.relu(self.conv2(x_spatial))
        x_spatial = x_spatial.view(-1, 64 * 11 * 11)
        x_spatial = F.relu(self.fc_spatial(x_spatial))
        
        # Process non-spatial input
        x_nonspatial = F.relu(self.fc_nonspatial(nonspatial))
        
        # Concatenate features
        x = torch.cat((x_spatial, x_nonspatial), dim=1)
        
        # Pass through LSTM
        x, hidden = self.lstm(x.unsqueeze(0), hidden)
        x = x.squeeze(0)
        
        # Output action logits and value
        action_logits = self.action_head(x)
        value = self.value_head(x)
        return action_logits, value, hidden
    

    def forward_sequence(self, spatial_seq, nonspatial_seq, hidden):
        seq_len = spatial_seq.size(0)
        action_logits_list = []
        values_list = []
        for t in range(seq_len):
            action_logits, value, hidden = self.forward(spatial_seq[t], nonspatial_seq[t], hidden)
            action_logits_list.append(action_logits)
            values_list.append(value)
        action_logits_seq = torch.stack(action_logits_list)  # Shape: (seq_len, 1, num_actions)
        values_seq = torch.stack(values_list)                # Shape: (seq_len, 1, 1)
        return action_logits_seq, values_seq, hidden

class PlannerPolicy(nn.Module):
    """Policy network for the planner in the AI Economist simulation."""
    def __init__(self, num_inputs=68, hidden_size=256):
        """
        Initialize the planner policy network.
        
        Args:
            num_inputs (int): Size of the observation vector (e.g., inventories, market state):
            - inventories: 4 agents × 3 = 12
            - market: 2 resources × (11 bids + 11 asks) = 44
            - tax_info: 7 + 1 + 4 = 12
            Total: 12 + 44 + 12 = 68
            
            hidden_size (int): Size of hidden layers.
        """
        super(PlannerPolicy, self).__init__()
        # Fully connected layer for flattened input
        self.fc1 = nn.Linear(num_inputs, hidden_size)
        
        # LSTM for temporal dependencies
        self.lstm = nn.LSTM(hidden_size, hidden_size)
        
        # Action heads: one for each of 7 tax brackets (21 possible rates each)
        self.action_heads = nn.ModuleList([nn.Linear(hidden_size, 21) for _ in range(7)])
        
        # Value head
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x, hidden):
        """
        Forward pass to compute action logits and value.
        
        Args:
            x (torch.Tensor): Flattened observation (batch_size, num_inputs).
            hidden (tuple): LSTM hidden state (h_0, c_0).
        
        Returns:
            action_logits (list): List of logits for each tax bracket's action probabilities.
            value (torch.Tensor): Estimated value of the state.
            hidden (tuple): Updated LSTM hidden state.
        """
        # Process input
        x = F.relu(self.fc1(x))
        
        # Pass through LSTM
        x, hidden = self.lstm(x.unsqueeze(0), hidden)
        x = x.squeeze(0)
        
        # Output action logits for each tax bracket and value
        action_logits = [head(x) for head in self.action_heads]
        value = self.value_head(x)
        return action_logits, value, hidden


    def forward_sequence(self, state_seq, hidden):
        seq_len = state_seq.size(0)
        all_action_logits = []  # Accumulate all timesteps' logits here
        values_list = []
        for t in range(seq_len):
            action_logits, value, hidden = self.forward(state_seq[t], hidden)
            all_action_logits.append(action_logits)  # Append list of 7 tensors
            values_list.append(value)
        # Transpose to [7, seq_len, 21]
        action_logits_seq = [torch.stack([all_action_logits[t][i] for t in range(seq_len)]) for i in range(7)]
        values_seq = torch.stack(values_list)
        return action_logits_seq, values_seq, hidden

# # Helper functions to sample actions
# def get_agent_action(policy, obs, hidden):
#     """
#     Sample an action from the agent policy.
    
#     Args:
#         policy (AgentPolicy): The agent's policy network.
#         obs (dict): Observation dictionary with 'spatial', 'inventory', etc.
#         hidden (tuple): Current LSTM hidden state.
    
#     Returns:
#         action (int): Sampled action index (0-49).
#         hidden (tuple): Updated hidden state.
#     """
#     # Example observation processing (adjust based on actual observation structure)
#     spatial = torch.tensor(obs['spatial'], dtype=torch.float32).unsqueeze(0)  # Shape: (1, num_channels, 11, 11)
#     nonspatial = torch.tensor(obs['nonspatial'], dtype=torch.float32).unsqueeze(0)  # Shape: (1, num_nonspatial)
#     with torch.no_grad():
#         action_logits, _, hidden = policy(spatial, nonspatial, hidden)
#         action = torch.distributions.Categorical(logits=action_logits).sample().item()
#     return action, hidden

# def get_planner_action_old(policy, obs, hidden):
#     """
#     Sample tax rate actions from the planner policy.
    
#     Args:
#         policy (PlannerPolicy): The planner's policy network.
#         obs (dict): Observation dictionary with 'inventories', 'market', etc.
#         hidden (tuple): Current LSTM hidden state.
    
#     Returns:
#         actions (list): List of 7 tax rate indices (0-20 each).
#         hidden (tuple): Updated hidden state.
#     """
#     # Example observation processing (adjust based on actual observation structure)
#     x = torch.tensor(obs['flat_obs'], dtype=torch.float32).unsqueeze(0)  # Shape: (1, num_inputs)
#     with torch.no_grad():
#         action_logits_list, _, hidden = policy(x, hidden)
#         actions = [torch.distributions.Categorical(logits=logits).sample().item() for logits in action_logits_list]
#     return actions, hidden

# Action sampling functions
def get_agent_action(policy, spatial, nonspatial, hidden):
    """Sample an action from the agent policy with preprocessed inputs."""
    with torch.no_grad():
        action_logits, _, hidden = policy(spatial, nonspatial, hidden)
        dist = torch.distributions.Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
    return action.item(), log_prob.item(), hidden



def get_planner_action(policy, obs, hidden):
    with torch.no_grad():        
        action_logits_list, _, hidden = policy(obs, hidden)
        actions = [torch.distributions.Categorical(logits=logits).sample() for logits in action_logits_list]
        log_probs = [torch.distributions.Categorical(logits=logits).log_prob(a) for logits, a in zip(action_logits_list, actions)]
    return [a.item() for a in actions], log_probs, hidden

# Example initialization
if __name__ == "__main__":
    # Agent policy
    agent_policy = AgentPolicy(num_channels=6, num_nonspatial=105)  # Adjust num_nonspatial as needed
    agent_hidden = (torch.zeros(1, 1, 128), torch.zeros(1, 1, 128))  # Initial hidden state
    
    # Planner policy (example num_inputs; adjust based on actual observation size)
    num_agents = 4
    num_inputs = num_agents * 3 + 88 + 7 + 1 + num_agents  # inventories, market, tax info
    planner_policy = PlannerPolicy(num_inputs=num_inputs)
    planner_hidden = (torch.zeros(1, 1, 256), torch.zeros(1, 1, 256))  # Initial hidden state
    
    # Dummy observations (replace with actual environment data)
    agent_obs = {
        'spatial': np.zeros((6, 11, 11)),  # Example: 6 channels, 11x11 grid
        'nonspatial': np.zeros(105)  # Example non-spatial vector
    }
    planner_obs = {
        'flat_obs': np.zeros(num_inputs)  # Example flattened observation
    }
    
    # Get actions
    agent_action, agent_hidden = get_agent_action(agent_policy, agent_obs, agent_hidden)
    planner_actions, planner_hidden = get_planner_action(planner_policy, planner_obs, planner_hidden)
    
    print(f"Agent action: {agent_action}")
    print(f"Planner tax rates: {planner_actions}")