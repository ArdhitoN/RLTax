from .env import EconomyEnv
from .ppo import build_ppo_trainer, PpoTrainerParams
from .util import log_eval_logs_to_wandb, get_pareto_skill_dists
import jax
import jax.numpy as jnp
import equinox as eqx
import argparse
import wandb
import numpy as np
import os
import time

import optuna
import matplotlib.pyplot as plt
# from scipy import stats
import scipy.stats as st

wandb.require("core")

WANDB_PROJECT_NAME = "TaxRL_v2"
argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("-w", "--wandb", action="store_true")
argument_parser.add_argument("-s", "--seed", type=int, default=42)
argument_parser.add_argument("-ps", "--population_seed", type=int, default=42)
argument_parser.add_argument("-a", "--num_agents", type=int, default=4)
argument_parser.add_argument("-e", "--num_envs", type=int, default=6)
argument_parser.add_argument("-t", "--total_timesteps", type=int, default=5e6)
argument_parser.add_argument("-r", "--num_resources", type=int, default=2)
argument_parser.add_argument("-d", "--debug", action="store_true")
argument_parser.add_argument("-l", "--load_model", type=str, default=None)
argument_parser.add_argument("-i", "--individual_policies", action="store_true")
argument_parser.add_argument("-iv", "--individual_value_nets", action="store_true")
argument_parser.add_argument("-g", "--enable_government", action="store_true", default=False)
argument_parser.add_argument("-wg", "--wandb_group", type=str, default=None)
argument_parser.add_argument("-npp", "--network_size_pop_policy", nargs="+", type=int, default=[128, 128])
argument_parser.add_argument("-npv", "--network_size_pop_value", nargs="+", type=int, default=[128, 128])
argument_parser.add_argument("-ng", "--network_size_gov", nargs="+", type=int, default=[128, 128])
argument_parser.add_argument("--trade_prices", nargs="+", type=int, default=np.arange(1,11,step=2, dtype=int))
argument_parser.add_argument("--eval_runs", type=int, default=3)
argument_parser.add_argument("--rollout_length", type=int, default=150)
argument_parser.add_argument("--init_learned_skills", action="store_true")
argument_parser.add_argument("--skill_multiplier", type=float, default=0.0)
argument_parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
argument_parser.add_argument("--n_trials", type=int, default=50, help="Number of trials for tuning")
argument_parser.add_argument("--n_seeds", type=int, default=3, help="Number of seeds for evaluation")

args, extra_args = argument_parser.parse_known_args()

# Convert extra_args to a dictionary. we assume that they set environment parameters.
env_parameters = {}
for i in range(0, len(extra_args), 2):
    key = extra_args[i].lstrip('--')
    # check if the value is a float or an int
    if "." in extra_args[i + 1]:
        try:
            value = float(extra_args[i + 1])
        except ValueError:
            value = extra_args[i + 1]
    else:
        try:
            value = int(extra_args[i + 1])
        except ValueError:
            value = extra_args[i + 1]
    # if its a False or True string, convert it to a boolean
    if value == "False":
        value = False
    elif value == "True":
        value = True
    env_parameters[key] = value


craft_skills, gather_skills = None, None
if args.init_learned_skills:
    craft_skills, gather_skills = get_pareto_skill_dists(args.population_seed, args.num_agents, args.num_resources)

env = EconomyEnv(
    seed=args.population_seed,
    num_population=args.num_agents,
    num_resources=args.num_resources,
    init_craft_skills=craft_skills,
    init_gather_skills=gather_skills,
    enable_government=args.enable_government,
    possible_trade_prices=args.trade_prices,
    base_skill_development_multiplier=args.skill_multiplier,
    **env_parameters
)
print("skills\n", jnp.concatenate([env.init_craft_skills[:, None], env.init_gather_skills], axis=1))

config = PpoTrainerParams(
    total_timesteps=args.total_timesteps,
    num_envs=args.num_envs,
    debug=args.debug,
    trainer_seed=args.seed,
    share_policy_nets=not args.individual_policies,
    share_value_nets=not args.individual_value_nets,
    num_log_episodes_after_training=args.eval_runs,
    network_size_pop_policy=args.network_size_pop_policy,
    network_size_pop_value=args.network_size_pop_value,
    network_size_gov=args.network_size_gov,
    num_steps=args.rollout_length,
    learning_rate=0.00048,
    clip_coef=0.23,
    vf_coef=0.3,
    ent_coef_start_pop=0.17,
    ent_coef_start_gov=0.15,
    gamma=0.995
)

merged_config = {**config.__dict__, **env.__dict__}
merged_config = jax.tree.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x, merged_config)
_, merged_config = eqx.partition(merged_config, eqx.is_array)

if args.wandb:
    wandb.init(
        project=WANDB_PROJECT_NAME,
        config=merged_config,
        group=args.wandb_group
    )

train_func, eval_func = build_ppo_trainer(env, config, args.load_model)
train_func_jit = eqx.filter_jit(train_func, backend=config.backend)
out = train_func_jit()
trained_agent = out["train_state"]
metrics = out["train_metrics"]

# save the model
if not os.path.exists("models"):
    os.makedirs("models")
eqx.tree_serialise_leaves(f"models/ppo_{time.time()}", trained_agent)

if args.wandb:
    wandb.finish()

if config.num_log_episodes_after_training > 0:
    rng = jax.random.PRNGKey(args.seed)
    rng, eval_key = jax.random.split(rng)
    eval_keys = jax.random.split(
        eval_key, config.num_log_episodes_after_training
    )
    # eval_rewards, eval_logs = jax.vmap(eval_func, in_axes=(0, None))(
    #     eval_keys, trained_agent
    # )
    # log_eval_logs_to_wandb(eval_logs, args, WANDB_PROJECT_NAME, merged_config, env)
    for i in range(len(eval_keys)):
        eval_rewards, eval_logs = eval_func(eval_key, trained_agent)
        eval_logs = jax.tree.map(lambda x: np.expand_dims(x, axis=0), eval_logs)
        log_eval_logs_to_wandb(eval_logs, args, WANDB_PROJECT_NAME, merged_config, env, id=i)


# def create_env(seed, trial=None):
#     craft_skills, gather_skills = None, None
#     if args.init_learned_skills:
#         craft_skills, gather_skills = get_pareto_skill_dists(seed, args.num_agents, args.num_resources)
    
#     skill_multiplier = args.skill_multiplier if trial is None else trial.suggest_float("skill_multiplier", 0.0, 0.1)
    
#     env = EconomyEnv(
#         seed=seed,
#         num_population=args.num_agents,
#         num_resources=args.num_resources,
#         init_craft_skills=craft_skills,
#         init_gather_skills=gather_skills,
#         enable_government=args.enable_government,
#         possible_trade_prices=args.trade_prices,
#         base_skill_development_multiplier=skill_multiplier,
#         **env_parameters
#     )

#     print("skills\n", jnp.concatenate([env.init_craft_skills[:, None], env.init_gather_skills], axis=1))

#     return env
    

# def evaluate_model(env, trained_agent, eval_keys, eval_func):
#     eval_rewards, eval_logs = jax.vmap(eval_func, in_axes=(0, None))(eval_keys, trained_agent)
#     equality = np.mean(eval_logs["equality"], axis=(0, 1))
#     productivity = np.mean(eval_logs["productivity"], axis=(0, 1))
#     social_welfare = equality * productivity
#     return social_welfare, eval_logs


# def objective(trial):
#     seeds = [args.seed + i for i in range(args.n_seeds)]
#     social_welfares = []
    
#     for seed in seeds:
#         env = create_env(seed, trial)
#         config = create_config(trial)
#         train_func, eval_func = build_ppo_trainer(env, config, args.load_model)
#         train_func_jit = eqx.filter_jit(train_func, backend=config.backend)
#         out = train_func_jit()
#         trained_agent = out["train_state"]
        
#         rng = jax.random.PRNGKey(seed)
#         rng, eval_key = jax.random.split(rng)
#         eval_keys = jax.random.split(eval_key, config.num_log_episodes_after_training)
        
#         social_welfare, _ = evaluate_model(env, trained_agent, eval_keys, eval_func)
#         social_welfares.append(social_welfare)
    
#     return np.mean(social_welfares)



# def create_config(trial=None):
#     learning_rate = 0.0005 if trial is None else trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
#     clip_coef = 0.20 if trial is None else trial.suggest_float("clip_coef", 0.1, 0.3)
#     vf_coef = 0.25 if trial is None else trial.suggest_float("vf_coef", 0.1, 0.5)
#     ent_coef_start_pop = 0.1 if trial is None else trial.suggest_float("ent_coef_start_pop", 0.05, 0.2)
#     ent_coef_start_gov = 0.1 if trial is None else trial.suggest_float("ent_coef_start_gov", 0.05, 0.2)
#     gamma = 0.99 if trial is None else trial.suggest_float("gamma", 0.95, 0.999)
    
#     return PpoTrainerParams(
#         total_timesteps=args.total_timesteps,
#         num_envs=args.num_envs,
#         debug=args.debug,
#         trainer_seed=args.seed,
#         share_policy_nets=not args.individual_policies,
#         share_value_nets=not args.individual_value_nets,
#         num_log_episodes_after_training=args.eval_runs,
#         network_size_pop_policy=args.network_size_pop_policy,
#         network_size_pop_value=args.network_size_pop_value,
#         network_size_gov=args.network_size_gov,
#         num_steps=args.rollout_length,
#         learning_rate=learning_rate,
#         clip_coef=clip_coef,
#         vf_coef=vf_coef,
#         ent_coef_start_pop=ent_coef_start_pop,
#         ent_coef_start_gov=ent_coef_start_gov,
#         gamma=gamma
#     )

# if __name__ == "__main__":
#     config = create_config()
    
#     # Create initial environment for merged_config
#     env = create_env(args.seed)
    
#     merged_config = {**config.__dict__, **env.__dict__}
#     merged_config = jax.tree.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x, merged_config)
#     _, merged_config = eqx.partition(merged_config, eqx.is_array)
    
#     if args.wandb:
#         wandb.init(
#             project=WANDB_PROJECT_NAME,
#             config=merged_config,
#             group=args.wandb_group
#         )

#     if args.tune:
#         study = optuna.create_study(direction="maximize")
#         study.optimize(objective, n_trials=args.n_trials)
        
#         print("Best trial:")
#         trial = study.best_trial
#         print(f"  Value: {trial.value}")
#         print("  Params: ")
#         for key, value in trial.params.items():
#             print(f"    {key}: {value}")
        
#         # Train with best hyperparameters
#         env = create_env(args.seed, trial)
#         config = create_config(trial)
#     else:
#         env = create_env(args.seed)
#         config = create_config()
    
    
#     train_func, eval_func = build_ppo_trainer(env, config, args.load_model)
#     train_func_jit = eqx.filter_jit(train_func, backend=config.backend)
    
#     seeds = [args.seed + i for i in range(args.n_seeds)]
#     eval_logs_list = []
#     metrics_list = []
    
#     for seed in seeds:
#         env = create_env(seed)
#         out = train_func_jit()

#         trained_agent = out["train_state"]
#         metrics = out["train_metrics"]
#         metrics_list.append(metrics)
        
#         rng = jax.random.PRNGKey(seed)
#         rng, eval_key = jax.random.split(rng)
#         eval_keys = jax.random.split(eval_key, config.num_log_episodes_after_training)
        
#         _, eval_logs = evaluate_model(env, trained_agent, eval_keys, eval_func)
#         eval_logs_list.append(eval_logs)
    
#     np.save('metrics_list.npy', metrics_list)
#     np.save('eval_logs_list.npy', eval_logs_list)

#     # Save model
#     if not os.path.exists("models"):
#         os.makedirs("models")
#     eqx.tree_serialise_leaves(f"models/ppo_{time.time()}", trained_agent)
    
#     if args.wandb:
#         for i, eval_logs in enumerate(eval_logs_list):
#             eval_logs = jax.tree.map(lambda x: np.expand_dims(x, axis=0), eval_logs)
#             log_eval_logs_to_wandb(eval_logs, args, WANDB_PROJECT_NAME, merged_config, env, id=i)
#         wandb.finish()