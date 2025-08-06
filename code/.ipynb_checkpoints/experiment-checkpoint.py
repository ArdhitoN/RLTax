import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import os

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


# PPO hyperparameters
LEARNING_RATE = 3e-4
GAMMA = 0.99
LAMBDA = 0.95
EPOCHS = 10
CLIP_EPS = 0.2

def compute_gae(rewards, values, dones, next_value):
    """Compute Generalized Advantage Estimation (GAE)."""
    advantages = []
    gae = 0
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_val = next_value
        else:
            next_val = values[t + 1]
        delta = rewards[t] + GAMMA * next_val * (1 - dones[t]) - values[t]
        gae = delta + GAMMA * LAMBDA * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    return advantages

def ppo_update(policy, optimizer, spatial_seq, nonspatial_seq, actions_seq, old_log_probs_seq, advantages_seq, returns_seq, hidden):
    """Perform PPO update for agent policy and return loss."""
    action_logits_seq, values_seq, _ = policy.forward_sequence(spatial_seq, nonspatial_seq, hidden)
    action_logits_seq = action_logits_seq.squeeze(1)
    values_seq = values_seq.squeeze(-1)
    dist = torch.distributions.Categorical(logits=action_logits_seq)
    actions = actions_seq.squeeze(-1)
    new_log_probs = dist.log_prob(actions)
    ratio = torch.exp(new_log_probs - old_log_probs_seq.squeeze(-1))
    surr1 = ratio * advantages_seq.squeeze(-1)
    surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages_seq.squeeze(-1)
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(values_seq, returns_seq.squeeze(-1))
    loss = policy_loss + 0.5 * value_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def ppo_update_planner(policy, optimizer, states_seq, actions_seq, old_log_probs_seq, advantages_seq, returns_seq, hidden):
    """Perform PPO update for planner policy and return loss."""
    action_logits_seq, values_seq, _ = policy.forward_sequence(states_seq, hidden)
    values_seq = values_seq.squeeze(-1)
    new_log_probs = torch.zeros(states_seq.size(0))
    for i in range(7):
        dist = torch.distributions.Categorical(logits=action_logits_seq[i].squeeze(1))
        log_prob = dist.log_prob(actions_seq[:, i])
        new_log_probs += log_prob
    ratio = torch.exp(new_log_probs - old_log_probs_seq)
    surr1 = ratio * advantages_seq
    surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages_seq
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(values_seq, returns_seq)
    loss = policy_loss + 0.5 * value_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def plot_metrics(metrics, save_dir='figures'):
    """Generate and save visualizations for simulation metrics."""
    os.makedirs(save_dir, exist_ok=True)
    episodes = metrics['episode']

    # Average agent metrics over episodes
    avg_utilities = [np.mean(u) for u in metrics['utilities']]
    avg_coins = [np.mean(c) for c in metrics['coins']]
    avg_labors = [np.mean(l) for l in metrics['labors']]

    plt.figure()
    plt.plot(episodes, avg_utilities)
    plt.title('Average Agent Utility Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Utility')
    plt.savefig(os.path.join(save_dir, 'avg_utility.png'))
    plt.close()

    plt.figure()
    plt.plot(episodes, avg_coins)
    plt.title('Average Agent Coins Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Coins')
    plt.savefig(os.path.join(save_dir, 'avg_coins.png'))
    plt.close()

    plt.figure()
    plt.plot(episodes, avg_labors)
    plt.title('Average Agent Labor Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Labor')
    plt.savefig(os.path.join(save_dir, 'avg_labor.png'))
    plt.close()

    # Tax rates over episodes
    tax_rates = np.array(metrics['tax_rates'])
    plt.figure()
    for i in range(tax_rates.shape[1]):
        plt.plot(episodes, tax_rates[:, i], label=f'Bracket {i+1}')
    plt.title('Tax Rates Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Tax Rate')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'tax_rates.png'))
    plt.close()

    # Social metrics over episodes
    plt.figure()
    plt.plot(episodes, metrics['equality'], label='Equality')
    plt.plot(episodes, metrics['productivity'], label='Productivity')
    plt.plot(episodes, metrics['social_welfare'], label='Social Welfare')
    plt.title('Social Metrics Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'social_metrics.png'))
    plt.close()

    # PPO losses over episodes
    avg_agent_losses = [np.mean(losses) for losses in metrics['agent_losses']]
    plt.figure()
    plt.plot(episodes, avg_agent_losses, label='Average Agent Loss')
    plt.plot(episodes, metrics['planner_loss'], label='Planner Loss')
    plt.title('PPO Losses Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'ppo_losses.png'))
    plt.close()

    # Total trades over episodes
    plt.figure()
    plt.plot(episodes, metrics['total_trades'])
    plt.title('Total Trades Over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Number of Trades')
    plt.savefig(os.path.join(save_dir, 'total_trades.png'))
    plt.close()

    # Distributions at final episode
    final_utilities = metrics['utilities'][-1]
    final_coins = metrics['coins'][-1]
    final_labors = metrics['labors'][-1]
    final_build_skills = metrics['build_skills'][-1]
    final_incomes = metrics['incomes'][-1]

    plt.figure()
    plt.hist(final_utilities, bins=10)
    plt.title('Agent Utility Distribution (Final Episode)')
    plt.xlabel('Utility')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_dir, 'final_utility_dist.png'))
    plt.close()

    plt.figure()
    plt.hist(final_coins, bins=10)
    plt.title('Agent Coin Distribution (Final Episode)')
    plt.xlabel('Coins')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_dir, 'final_coin_dist.png'))
    plt.close()

    plt.figure()
    plt.hist(final_labors, bins=10)
    plt.title('Agent Labor Distribution (Final Episode)')
    plt.xlabel('Labor')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_dir, 'final_labor_dist.png'))
    plt.close()

    plt.figure()
    plt.hist(final_build_skills, bins=10)
    plt.title('Agent Build Skill Distribution (Final Episode)')
    plt.xlabel('Build Skill')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_dir, 'final_build_skill_dist.png'))
    plt.close()

    plt.figure()
    plt.hist(final_incomes, bins=10)
    plt.title('Agent Income Distribution (Final Episode)')
    plt.xlabel('Income')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(save_dir, 'final_income_dist.png'))
    plt.close()


def train_simulation(num_episodes=1000, save_dir='figures'):
    # Initialize environment and policies
    env = EconomicEnv(num_agents=4)
    agent_policies = [AgentPolicy(num_channels=7, num_nonspatial=105) for _ in range(env.num_agents)]
    planner_policy = PlannerPolicy(num_inputs=68)
    
    agent_optimizers = [optim.Adam(policy.parameters(), lr=LEARNING_RATE) for policy in agent_policies]
    planner_optimizer = optim.Adam(planner_policy.parameters(), lr=LEARNING_RATE)
    
    metrics = {
        'episode': [],
        'total_agent_rewards': [],
        'total_planner_reward': [],
        'utilities': [],
        'coins': [],
        'labors': [],
        'build_skills': [],
        'tax_rates': [],
        'equality': [],
        'productivity': [],
        'social_welfare': [],
        'incomes': [],
        'total_trades': [],
        'agent_losses': [],
        'planner_loss': []
    }

    for episode in range(num_episodes):
        # Reset environment and hidden states
        obs, planner_obs = env.reset()
        agent_hiddens = [(torch.zeros(1, 1, 128), torch.zeros(1, 1, 128)) for _ in range(env.num_agents)]
        planner_hidden = (torch.zeros(1, 1, 256), torch.zeros(1, 1, 256))
        done = False
        

        total_agent_rewards = [0.0] * env.num_agents
        total_planner_reward = 0.0
        
        # Trajectory storage
        agent_trajectories = [[] for _ in range(env.num_agents)]
        planner_trajectory = []
        current_planner_reward = 0.0
        
        while not done:
            # Agent actions
            agent_actions = []
            for i, agent_obs in enumerate(obs):
                spatial, nonspatial = preprocess_agent_obs(agent_obs)
                action_logits, value, agent_hiddens[i] = agent_policies[i](spatial, nonspatial, agent_hiddens[i])
                action = torch.distributions.Categorical(logits=action_logits).sample()
                log_prob = torch.distributions.Categorical(logits=action_logits).log_prob(action)
                agent_actions.append(action.item())
                agent_trajectories[i].append((spatial, nonspatial, action, log_prob, value, agent_rewards[i] if agent_trajectories[i] else 0, done))
                # action, log_prob, agent_hiddens[i] = get_agent_action(agent_policies[i], spatial, nonspatial, agent_hiddens[i])
                # _, value, _ = agent_policies[i](spatial, nonspatial, agent_hiddens[i])
                # agent_actions.append(action)
                # agent_trajectories[i].append((spatial, nonspatial, action, log_prob, value.item(), 0, done))
            
            # Planner action (only at tax period start)
            planner_actions = None
            planner_log_probs = None
            if env.timestep % env.tax_period == 0:
                if planner_trajectory and current_planner_reward != 0:
                    state, actions, log_probs, value, _ = planner_trajectory[-1]
                    planner_trajectory[-1] = (state, actions, log_probs, value, current_planner_reward)
                current_planner_reward = 0.0
                planner_obs_prepped = preprocess_planner_obs(planner_obs)
                planner_actions, planner_log_probs, planner_hidden = get_planner_action(planner_policy, planner_obs_prepped, planner_hidden)
                _, value, _ = planner_policy(planner_obs_prepped, planner_hidden)
                planner_trajectory.append((planner_obs_prepped, planner_actions, planner_log_probs, value, 0.0))                
                # planner_trajectory.append((planner_obs_prepped, planner_actions, planner_log_probs, value.item(), 0.0))
            
            # Step environment
            next_obs, next_planner_obs, agent_rewards, planner_reward, done = env.step(agent_actions, planner_actions)
            current_planner_reward += planner_reward
            
            # Update agent trajectories with rewards
            for i in range(env.num_agents):
                total_agent_rewards[i] += agent_rewards[i]
                if agent_trajectories[i]:
                    s, ns, a, lp, v, _, d = agent_trajectories[i][-1]
                    agent_trajectories[i][-1] = (s, ns, a, lp, v, agent_rewards[i], d)
            
            obs, planner_obs = next_obs, next_planner_obs
        
        # Append final planner reward
        if planner_trajectory and current_planner_reward != 0:
            state, actions, log_probs, value, _ = planner_trajectory[-1]
            planner_trajectory[-1] = (state, actions, log_probs, value, current_planner_reward)
        
        # Process agent trajectories
        agent_losses = []
        for i in range(env.num_agents):
            trajectory = agent_trajectories[i]
            spatial_seq = torch.stack([t[0] for t in trajectory])
            nonspatial_seq = torch.stack([t[1] for t in trajectory])
            actions_seq = torch.stack([t[2] for t in trajectory]).unsqueeze(-1)
            old_log_probs_seq = torch.stack([t[3] for t in trajectory]).unsqueeze(-1)
            values = [t[4].item() for t in trajectory]
            rewards = [t[5] for t in trajectory]
            dones = [t[6] for t in trajectory]
            next_value = 0
            advantages = compute_gae(rewards, values, dones, next_value)
            returns = [adv + val for adv, val in zip(advantages, values)]
            
            advantages_seq = torch.tensor(advantages, dtype=torch.float32).unsqueeze(-1)
            returns_seq = torch.tensor(returns, dtype=torch.float32)
            
            hidden = (torch.zeros(1, 1, 128), torch.zeros(1, 1, 128))
            loss = ppo_update(agent_policies[i], agent_optimizers[i], spatial_seq, nonspatial_seq, 
                       actions_seq, old_log_probs_seq, advantages_seq, returns_seq, hidden)

            agent_losses.append(loss)

        # Process planner trajectory
        planner_loss = 0
        if planner_trajectory:
            states_seq = torch.stack([t[0] for t in planner_trajectory])
            actions_seq = torch.tensor([t[1] for t in planner_trajectory], dtype=torch.long)
            old_log_probs_seq = torch.stack([sum(t[2]) for t in planner_trajectory])
            values = [t[3].item() for t in planner_trajectory]
            rewards = [t[4] for t in planner_trajectory]
            dones = [False] * (len(planner_trajectory) - 1) + [done]
            next_value = 0
            advantages = compute_gae(rewards, values, dones, next_value)
            returns = [adv + val for adv, val in zip(advantages, values)]
            
            advantages_seq = torch.tensor(advantages, dtype=torch.float32)
            returns_seq = torch.tensor(returns, dtype=torch.float32)
            
            hidden = (torch.zeros(1, 1, 256), torch.zeros(1, 1, 256))
            planner_loss = ppo_update_planner(planner_policy, planner_optimizer, states_seq, actions_seq, 
                              old_log_probs_seq, advantages_seq, returns_seq, hidden)
            

        episode_metrics = env.get_metrics()
        metrics['episode'].append(episode)
        metrics['total_agent_rewards'].append(total_agent_rewards)
        metrics['total_planner_reward'].append(total_planner_reward)
        metrics['utilities'].append(episode_metrics['utilities'])
        metrics['coins'].append(episode_metrics['coins'])
        metrics['labors'].append(episode_metrics['labors'])
        metrics['build_skills'].append(episode_metrics['build_skills'])
        metrics['tax_rates'].append(episode_metrics['tax_rates'])
        metrics['equality'].append(episode_metrics['equality'])
        metrics['productivity'].append(episode_metrics['productivity'])
        metrics['social_welfare'].append(episode_metrics['social_welfare'])
        metrics['incomes'].append(episode_metrics['incomes'])
        metrics['total_trades'].append(episode_metrics['total_trades'])
        metrics['agent_losses'].append(agent_losses)
        metrics['planner_loss'].append(planner_loss)

        print(f"Episode {episode + 1} completed.")
        print(f"")


    plot_metrics(metrics, save_dir)
    print(f"Visualizations saved in '{save_dir}' directory.")

if __name__ == "__main__":
    train_simulation(num_episodes=2)