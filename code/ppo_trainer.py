import torch
import torch.nn as nn
import torch.optim as optim
from collections import namedtuple
from economy import EconomyEnv
# from util.callbacks import logwrapper_callback, wandb_callback

# Define Transition for storing rollout data
Transition = namedtuple('Transition', ['observation', 'action', 'reward', 'done', 'value', 'log_prob', 'info'])

class AgentState:
    def __init__(self, actor, critic, opt_policy, opt_value):
        self.actor = actor
        self.critic = critic
        self.opt_policy = opt_policy
        self.opt_value = opt_value

class TrainState:
    def __init__(self, population, government):
        self.population = population
        self.government = government

class PpoTrainerParams:
    def __init__(self, **kwargs):
        self.num_envs = kwargs.get('num_envs', 6)
        self.total_timesteps = kwargs.get('total_timesteps', 1e6)
        self.trainer_seed = kwargs.get('trainer_seed', 0)
        self.backend = kwargs.get('backend', 'gpu')
        self.num_log_episodes_after_training = kwargs.get('num_log_episodes_after_training', 1)
        self.debug = kwargs.get('debug', True)
        self.learning_rate = kwargs.get('learning_rate', 0.0005)
        self.anneal_lr = kwargs.get('anneal_lr', True)
        self.gamma = kwargs.get('gamma', 0.999)
        self.gae_lambda = kwargs.get('gae_lambda', 0.95)
        self.max_grad_norm = kwargs.get('max_grad_norm', 1.0)
        self.clip_coef = kwargs.get('clip_coef', 0.20)
        self.clip_coef_vf = kwargs.get('clip_coef_vf', 10.0)
        self.ent_coef_start_pop = kwargs.get('ent_coef_start_pop', 0.1)
        self.ent_coef_start_gov = kwargs.get('ent_coef_start_gov', 0.1)
        self.vf_coef = kwargs.get('vf_coef', 0.25)
        self.num_steps = kwargs.get('num_steps', 150)
        self.num_minibatches = kwargs.get('num_minibatches', 6)
        self.update_epochs = kwargs.get('update_epochs', 6)
        self.share_policy_nets = kwargs.get('share_policy_nets', True)
        self.share_value_nets = kwargs.get('share_value_nets', True)
        self.network_size_pop_policy = kwargs.get('network_size_pop_policy', [128, 128])
        self.network_size_pop_value = kwargs.get('network_size_pop_value', [128, 128])
        self.network_size_gov = kwargs.get('network_size_gov', [128, 128])
        self.batch_size = self.num_envs * self.num_steps
        self.num_iterations = int(self.total_timesteps // self.num_steps // self.num_envs)

def build_ppo_trainer(env, trainer_params, load_model=None):
    config = PpoTrainerParams(**trainer_params)
    eval_env = env  # Simplified for this example
    # env = LogWrapper(env)

    pop_observation_space = env.observation_space(agent="population")
    pop_action_space = env.action_space(agent="population")
    gov_observation_space = env.observation_space(agent="government")
    gov_action_space = env.action_space(agent="government")

    device = torch.device("cuda" if config.backend == "gpu" and torch.cuda.is_available() else "cpu")

    # Initialize networks
    from networks import ActorNetwork, ActorNetworkMultiDiscrete, ValueNetwork
    population_actor = ActorNetwork(pop_observation_space.shape[-1], config.network_size_pop_policy, pop_action_space.n).to(device)
    population_critic = ValueNetwork(pop_observation_space.shape[-1], config.network_size_pop_value).to(device)
    government_actor = ActorNetworkMultiDiscrete(gov_observation_space.shape, config.network_size_gov, gov_action_space.nvec).to(device)
    government_critic = ValueNetwork(gov_observation_space.shape, config.network_size_gov).to(device)

    # Optimizers
    optimizer = optim.AdamW([
        {'params': population_actor.parameters()},
        {'params': population_critic.parameters()},
        {'params': government_actor.parameters()},
        {'params': government_critic.parameters()}
    ], lr=config.learning_rate, eps=1e-5)

    if config.anneal_lr:
        scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.00000001 / config.learning_rate, total_iters=config.num_iterations * config.num_minibatches * config.update_epochs)

    train_state = TrainState(
        population=AgentState(population_actor, population_critic, optimizer, optimizer),
        government=AgentState(government_actor, government_critic, optimizer, optimizer)
    )

    def eval_func():
        # Placeholder for evaluation logic
        pass

    def train_func():
        # Placeholder for training logic
        pass

    return train_func, eval_func

if __name__ == "__main__":
    env_params = {"num_population": 12}
    trainer_params = {"debug": False}
    env = EconomyEnv(**env_params)
    train_func, eval_func = build_ppo_trainer(env, trainer_params)
    train_func()