import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from env import EconomicEnv
from agent_network import AgentPolicy, PlannerPolicy, get_agent_action, get_planner_action

    
# Preprocessing functions
def preprocess_agent_obs(obs, num_channels=7):
    """Preprocess agent observation into spatial and non-spatial tensors."""
    spatial = obs['spatial']
    spatial = np.where(spatial == -1, 6, spatial)
    spatial_tensor = torch.tensor(spatial, dtype=torch.long)
    spatial_onehot = F.one_hot(spatial_tensor, num_classes=num_channels).permute(2, 0, 1).float()
    
    inventory = torch.tensor([obs['inventory']['stone'], obs['inventory']['wood'], obs['inventory']['coin']], dtype=torch.float32)
    build_skill = torch.tensor([obs['build_skill']], dtype=torch.float32)
    market = []
    for resource in ['stone', 'wood']:
        market.extend(obs['market'][resource]['own_bids'])
        market.extend(obs['market'][resource]['own_asks'])
        market.extend(obs['market'][resource]['others_bids'])
        market.extend(obs['market'][resource]['others_asks'])
    market = torch.tensor(market, dtype=torch.float32)
    tax_info = torch.tensor(obs['tax_info']['current_tax_rates'] + [obs['tax_info']['time_in_period']] + 
                            obs['tax_info']['prev_incomes'] + [obs['tax_info']['marginal_rate']], dtype=torch.float32)
    
    nonspatial = torch.cat([inventory, build_skill, market, tax_info])
    return spatial_onehot.unsqueeze(0), nonspatial.unsqueeze(0)

def preprocess_planner_obs(obs, num_agents=4):
    """Preprocess planner observation into a flat tensor."""
    inventories = []
    for inv in obs['inventories']:
        inventories.extend([inv['stone'], inv['wood'], inv['coin']])
    inventories = torch.tensor(inventories, dtype=torch.float32)
    
    market = []
    for resource in ['stone', 'wood']:
        bids_count = [0] * 11
        asks_count = [0] * 11
        for bid in obs['market'][resource]['bids']:
            bids_count[bid['price']] += 1
        for ask in obs['market'][resource]['asks']:
            asks_count[ask['price']] += 1
        market.extend(bids_count)
        market.extend(asks_count)
    market = torch.tensor(market, dtype=torch.float32)
    
    tax_info = torch.tensor(obs['tax_info']['current_tax_rates'] + [obs['tax_info']['time_in_period']] + 
                            obs['tax_info']['prev_incomes'], dtype=torch.float32)
    
    flat_obs = torch.cat([inventories, market, tax_info])
    return flat_obs.unsqueeze(0)


# Main integration function
def run_simulation(num_episodes=5):
    # Initialize components
    env = EconomicEnv(num_agents=4)
    agent_policies = [AgentPolicy(num_channels=7, num_nonspatial=105) for _ in range(env.num_agents)]
    planner_policy = PlannerPolicy(num_inputs=68)
    
    for episode in range(num_episodes):
        # Reset environment and hidden states
        obs, planner_obs = env.reset()
        agent_hiddens = [(torch.zeros(1, 1, 128), torch.zeros(1, 1, 128)) for _ in range(env.num_agents)]
        planner_hidden = (torch.zeros(1, 1, 256), torch.zeros(1, 1, 256))
        done = False
        total_agent_rewards = [0.0] * env.num_agents
        total_planner_reward = 0.0
        
        print(f"\nEpisode {episode + 1}")
        
        while not done:
            # Agent actions
            agent_actions = []
            for i, agent_obs in enumerate(obs):
                spatial, nonspatial = preprocess_agent_obs(agent_obs)
                action, agent_hiddens[i] = get_agent_action(agent_policies[i], spatial, nonspatial, agent_hiddens[i])
                agent_actions.append(action)
            
            # Planner action (only at tax period start)
            planner_actions = None
            if env.timestep % env.tax_period == 0:
                planner_obs_prepped = preprocess_planner_obs(planner_obs)
                planner_actions, _, planner_hidden = get_planner_action(planner_policy, planner_obs_prepped, planner_hidden)
            
            # Step environment
            next_obs, next_planner_obs, agent_rewards, planner_reward, done = env.step(agent_actions, planner_actions)
            
            # Accumulate rewards
            for i in range(env.num_agents):
                total_agent_rewards[i] += agent_rewards[i]
            total_planner_reward += planner_reward
            
            obs, planner_obs = next_obs, next_planner_obs
        
        print(f"Total Agent Rewards: {total_agent_rewards}")
        print(f"Total Planner Reward: {total_planner_reward}")




if __name__ == "__main__":
    run_simulation()