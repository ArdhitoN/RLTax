import jax
import jax.numpy as jnp
import equinox as eqx
import distrax

class AgentPolicy(eqx.Module):
    """Policy network for agents in the AI Economist simulation using JAX and Equinox."""
    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    fc_spatial: eqx.nn.Linear
    fc_nonspatial: eqx.nn.Linear
    lstm: eqx.nn.LSTMCell
    action_head: eqx.nn.Linear
    value_head: eqx.nn.Linear

    def __init__(self, num_channels=7, num_nonspatial=105, num_actions=50, hidden_size=128, key=None):
        if key is None:
            key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 7)  # Updated to 7 keys for all layers
        self.conv1 = eqx.nn.Conv2d(num_channels, 32, kernel_size=3, stride=1, padding=1, key=keys[0])
        self.conv2 = eqx.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, key=keys[1])
        self.fc_spatial = eqx.nn.Linear(64 * 11 * 11, hidden_size, key=keys[2])
        self.fc_nonspatial = eqx.nn.Linear(num_nonspatial, hidden_size, key=keys[3])
        self.lstm = eqx.nn.LSTMCell(input_size=hidden_size * 2, hidden_size=hidden_size, key=keys[4])
        self.action_head = eqx.nn.Linear(hidden_size, num_actions, key=keys[5])
        self.value_head = eqx.nn.Linear(hidden_size, 1, key=keys[6])

    def __call__(self, spatial, nonspatial, hidden):
        x_spatial = jax.nn.relu(self.conv1(spatial))
        x_spatial = jax.nn.relu(self.conv2(x_spatial))
        x_spatial = x_spatial.reshape(64 * 11 * 11)  # Changed to (7744,)
        x_spatial = jax.nn.relu(self.fc_spatial(x_spatial))
        x_nonspatial = jax.nn.relu(self.fc_nonspatial(nonspatial))
        x = jnp.concatenate([x_spatial, x_nonspatial], axis=-1)
        hidden = self.lstm(x, hidden)
        action_logits = self.action_head(hidden[0])
        value = self.value_head(hidden[0])
        return action_logits, value, hidden

    def forward_sequence(self, spatial_seq, nonspatial_seq, hidden):
        action_logits_list, values_list = [], []
        for t in range(spatial_seq.shape[0]):
            action_logits, value, hidden = self(spatial_seq[t], nonspatial_seq[t], hidden)
            action_logits_list.append(action_logits)
            values_list.append(value)
        return jnp.stack(action_logits_list), jnp.stack(values_list), hidden

class PlannerPolicy(eqx.Module):
    """Policy network for the planner in the AI Economist simulation using JAX and Equinox."""
    fc1: eqx.nn.Linear
    lstm: eqx.nn.LSTMCell
    action_heads: list
    value_head: eqx.nn.Linear

    def __init__(self, num_inputs=68, hidden_size=256, num_brackets=7, key=None):
        if key is None:
            key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 3 + num_brackets)
        self.fc1 = eqx.nn.Linear(num_inputs, hidden_size, key=keys[0])
        self.lstm = eqx.nn.LSTMCell(input_size=hidden_size, hidden_size=hidden_size, key=keys[1])
        self.action_heads = [eqx.nn.Linear(hidden_size, 21, key=keys[2 + i]) for i in range(num_brackets)]
        self.value_head = eqx.nn.Linear(hidden_size, 1, key=keys[2 + num_brackets])

    def __call__(self, x, hidden):
        x = jax.nn.relu(self.fc1(x))
        hidden = self.lstm(x, hidden)
        action_logits = [head(hidden[0]) for head in self.action_heads]
        value = self.value_head(hidden[0])
        return action_logits, value, hidden

    def forward_sequence(self, state_seq, hidden):
        all_action_logits, values_list = [], []
        for t in range(state_seq.shape[0]):
            action_logits, value, hidden = self(state_seq[t], hidden)
            all_action_logits.append(action_logits)
            values_list.append(value)
        action_logits_seq = [[all_action_logits[t][i] for t in range(state_seq.shape[0])] 
                            for i in range(len(self.action_heads))]
        action_logits_seq = [jnp.stack(logits) for logits in action_logits_seq]
        values_seq = jnp.stack(values_list)
        return action_logits_seq, values_seq, hidden

def get_agent_action(policy, spatial, nonspatial, hidden, rng_key):
    """Sample an action from the agent policy with preprocessed inputs."""
    action_logits, _, hidden = policy(spatial, nonspatial, hidden)
    dist = distrax.Categorical(logits=action_logits)
    action = dist.sample(seed=rng_key)
    log_prob = dist.log_prob(action)
    return action.item(), log_prob.item(), hidden

def get_planner_action(policy, x, hidden, rng_key):
    """Sample tax rate actions from the planner policy with preprocessed input."""
    action_logits_list, _, hidden = policy(x, hidden)
    actions, log_probs = [], []
    for logits in action_logits_list:
        dist = distrax.Categorical(logits=logits)
        action = dist.sample(seed=rng_key)
        actions.append(action.item())
        log_probs.append(dist.log_prob(action).item())
        rng_key, _ = jax.random.split(rng_key)
    return actions, log_probs, hidden

if __name__ == "__main__":
    rng_key = jax.random.PRNGKey(0)
    agent_policy = AgentPolicy(key=rng_key)
    planner_policy = PlannerPolicy(key=rng_key)

    # Dummy observations without batch dimension
    spatial = jax.random.normal(rng_key, (7, 11, 11))  # (channels, height, width)
    nonspatial = jax.random.normal(rng_key, (105,))    # (num_nonspatial,)
    hidden = (jnp.zeros((128,)), jnp.zeros((128,)))    # LSTM hidden state for single sample
    rng_key, subkey = jax.random.split(rng_key)
    action, log_prob, hidden = get_agent_action(agent_policy, spatial, nonspatial, hidden, subkey)

    x = jax.random.normal(rng_key, (68,))  # (num_inputs,)
    hidden = (jnp.zeros((256,)), jnp.zeros((256,)))  # LSTM hidden state for single sample
    rng_key, subkey = jax.random.split(rng_key)
    actions, log_probs, hidden = get_planner_action(planner_policy, x, hidden, subkey)

    print(f"Agent action: {action}, Log Prob: {log_prob}")
    print(f"Planner actions: {actions}, Log Probs: {log_probs}")