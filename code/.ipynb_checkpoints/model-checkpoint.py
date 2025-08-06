import flax.linen as nn
import jax.numpy as jnp

class AgentPolicy(nn.Module):
    """Agent policy network: CNN + LSTM + FC."""
    action_dim: int = 5  # up/down/left/right/stay
    
    @nn.compact
    def __call__(self, spatial_obs, non_spatial_obs, hidden_state):
        # CNN for spatial grid patch (e.g., 7x7 local view)
        x = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(spatial_obs)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))  # Flatten
        
        # LSTM for temporal data
        lstm = nn.LSTMCell()(hidden_state, x)
        x, next_hidden = lstm[0], lstm[1]
        
        # Concatenate non-spatial features (e.g., inventory, planner state)
        x = jnp.concatenate([x, non_spatial_obs], axis=-1)
        
        # FC layers for action logits
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        logits = nn.Dense(self.action_dim)(x)
        return logits, next_hidden

class AgentValue(nn.Module):
    """Agent value network: Similar to policy but outputs scalar."""
    @nn.compact
    def __call__(self, spatial_obs, non_spatial_obs, hidden_state):
        x = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(spatial_obs)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))
        
        lstm = nn.LSTMCell()(hidden_state, x)
        x, _ = lstm[0], lstm[1]
        
        x = jnp.concatenate([x, non_spatial_obs], axis=-1)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        value = nn.Dense(1)(x)
        return value

class PlannerPolicy(nn.Module):
    """Planner network: CNN + FC for tax rate decisions."""
    num_agents: int = 4
    
    @nn.compact
    def __call__(self, global_state):
        # CNN over full 25x25 grid
        x = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(global_state)
        x = nn.relu(x)
        x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
        x = x.reshape((x.shape[0], -1))
        
        # FC layers for tax rates
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        tax_rates = nn.Dense(self.num_agents)(x)  # One rate per agent
        return jax.nn.sigmoid(tax_rates)  # Bound rates between 0 and 1