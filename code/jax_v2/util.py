import chex
import jax.numpy as jnp
import jax
import numpy as np
import wandb
import time
import matplotlib.pyplot as plt
import pickle
import os


class MultiDiscrete(object):
    """
    Minimal implementation of a MultiDiscrete space.
    input nvec: array of integers representing the number of discrete values in each dimension
    """

    def __init__(self, nvec: chex.Array, dtype: jnp.dtype = jnp.int8, start: int = 0):
        assert (
            len(nvec.shape) == 1 and nvec.shape[0] > 0
        ), "nvec must be a 1D array with at least one element"
        assert np.all(nvec > 0), "All elements in nvec must be greater than 0"
        self.nvec = nvec
        self.shape = nvec.shape
        self.n = self.shape[0]
        self.num_action_types = self.shape[0]
        self.num_actions_per_type = nvec
        self.dtype = dtype
        self.start = start

        # check if all elements in nvec are the same
        if np.all(nvec == nvec[0]):
            self.uniform = True
        else:
            self.uniform = False
            raise NotImplementedError(
                "Non-uniform MultiDiscrete spaces are not supported"
            )

    def sample(self, key: chex.PRNGKey) -> chex.Array:
        return jax.random.randint(key, self.shape, self.start, self.nvec)

    def contains(self, x: chex.Array) -> bool:
        return (
            x.shape == self.shape
            and jnp.all(x >= self.start)
            and jnp.all(x < self.nvec)
        )
    
def get_gini(endowments):
    #From: https://github.com/salesforce/ai-economist/blob/master/ai_economist/foundation/scenarios/utils/social_metrics.py
    # Altered for jax.numpy

    """Returns the normalized Gini index describing the distribution of endowments.

    https://en.wikipedia.org/wiki/Gini_coefficient

    Args:
        endowments (ndarray): The array of endowments for each of the agents in the
            simulated economy.

    Returns:
        Normalized Gini index for the distribution of endowments (float). A value of 1
            indicates everything belongs to 1 agent (perfect inequality), whereas a
            value of 0 indicates all agents have equal endowments (perfect equality).

    Note:
        Uses a slightly different method depending on the number of agents. For fewer
        agents (<30), uses an exact but slow method. Switches to using a much faster
        method for more agents, where both methods produce approximately equivalent
        results.
    """
    n_agents = len(endowments)

    if n_agents < 30:  # Slower. Accurate for all n.
        diff_ij = jnp.abs(
            endowments.reshape((n_agents, 1)) - endowments.reshape((1, n_agents))
        )
        diff = jnp.sum(diff_ij)
        norm = 2 * n_agents * endowments.sum(axis=0)
        unscaled_gini = diff / (norm + 1e-10)
        gini = unscaled_gini / ((n_agents - 1) / n_agents)
        return gini

    # Much faster. Slightly overestimated for low n.
    s_endows = jnp.sort(endowments)
    return 1 - (2 / (n_agents + 1)) * jnp.sum(
        jnp.cumsum(s_endows) / (jnp.sum(s_endows) + 1e-10)
    )

def get_pareto_skill_dists(seed, num_agents, num_resources):
    rng = jax.random.PRNGKey(seed) 
    rng, ratio_seed, shuffle_seed = jax.random.split(rng, 3)
    max_bonus_craft = 5
    max_bonus_gather = 3
    ratios = np.random.pareto(1, (50_000, ))
    ratios = jax.random.pareto(
        ratio_seed, 
        1, 
        shape=(10000, num_agents, num_resources + 1)
    ).sort().mean(axis=0)
    ratios = ratios / ratios.sum(axis=1, keepdims=True)
    ratios = jax.random.permutation(shuffle_seed, ratios, axis=1, independent=True)
    ratios = ratios + jax.random.normal(ratio_seed, ratios.shape) * 0.5 # some noise added
    ratios = jnp.maximum(0, ratios)
    ratios = ratios / ratios.sum(axis=1, keepdims=True)
    ratios = jnp.nan_to_num(ratios, nan=0.0)
    # order on the first skill, so we know the first agents are skilled at crafting
    ratios = ratios[ratios[:, 0].argsort(descending=True)]
    craft_skills = max_bonus_craft * ratios[:, 0]
    gather_skills = max_bonus_gather * ratios[:, 1:]
    return craft_skills, gather_skills


def argmax_2d_array(a, dtype=None):
    """ 
        applies argmax and a custom unravel_index function. 
        Basically the same as np.unravel_index(np.argmax(a), a.shape)
        Works only on 2D arrays, but is faster compared to the original jnp/np implementation
    """
    argmax = jnp.argmax(a)
    if dtype is not None:
        return (argmax // a.shape[1]).astype(dtype), (argmax % a.shape[1]).astype(dtype)
    return argmax // a.shape[1], argmax % a.shape[1]


# Callback
def logwrapper_callback(info):
    num_envs = info["num_envs"]
    return_values = info["returned_episode_returns"][info["returned_episode"]]
    timesteps = info["timestep"][info["returned_episode"]] * num_envs
    for t in range(len(timesteps)): 
        print(f"global step={timesteps[t]}, episodic return={return_values[t]}")

def wandb_callback(info):
    if wandb.run is None:
        raise wandb.Error(
            """
                wandb logging is enabled, but wandb.run is not defined.
                Please initialize wandb before using this callback.
            """
        )
    num_envs = info["num_envs"]
    return_values = info["returned_episode_returns"][info["returned_episode"]]
    if len(return_values) == 0:
        return # no episodes finished
    equalities = info["equality"][info["returned_episode"]]
    productivities = info["productivity"][info["returned_episode"]]
    coins = info["coin"][info["returned_episode"]]
    labors = info["labor"][info["returned_episode"]]
    timesteps = info["timestep"][info["returned_episode"]] * num_envs

    try:
        losses = info["loss_info"]
        total_loss, actor_loss, value_loss, entropy = jax.tree.map(jnp.mean, losses)
    except KeyError:
        total_loss, actor_loss, value_loss, entropy = None, None, None, None
    episode_returns_averaged = np.mean(np.array(return_values), axis=0)
    coins_averaged = np.mean(np.array(coins), axis=0)
    labors_averaged = np.mean(np.array(labors), axis=0)
    wandb.log(
        {
            "per_agent_episode_return": {
                f"{agent_id}": episode_returns_averaged[agent_id]
                for agent_id in range(len(episode_returns_averaged)-1)
            },
            "mean_population_episode_return": np.mean(episode_returns_averaged),
            "government_reward": episode_returns_averaged[-1],
            "total_episode_return_sum": np.sum(episode_returns_averaged),
            "total_loss": total_loss,
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "training timestep": timesteps[-1],
            "productivity": productivities.mean(),
            "equality": equalities.mean(),
            "per_agent_coin": {
                f"{agent_id}": coins_averaged[agent_id]
                for agent_id in range(len(coins_averaged))
            },
            "per_agent_labor": {
                f"{agent_id}": labors_averaged[agent_id]
                for agent_id in range(len(labors_averaged))
            },
            "mean_population_coin": np.mean(coins_averaged),
            "mean_population_labor": np.mean(labors_averaged),
            "median_population_coin": np.median(coins_averaged),
            "median_population_labor": np.median(labors_averaged),
            "median_population_episode_return": np.median(episode_returns_averaged),
        }
    )


# Logging
def log_eval_logs_to_wandb(log, args, wandb_project_name, config, env, id=None):
    if args.wandb_group is None:
        group_name = f"eval_logs_{int(time.time())}"
    else:
        group_name = args.wandb_group
    num_envs = log["timestep"].shape[0]
    num_steps_per_episode = log["timestep"].shape[1]
    for env_id in range(num_envs):
        run = wandb.init(
            project=wandb_project_name,
            config=config,
            tags=["eval"],
            group=group_name,
        )
        for step in range(0, num_steps_per_episode, 25):
            log_step = jax.tree.map(lambda x: x[env_id, step], log)
            run.log(log_step)

        # ACTION DISTRIBUTION
        bins = np.concatenate([
            np.arange(0, env.trade_actions_total, len(env.possible_trade_prices), dtype=int),
            np.arange(env.trade_actions_total, env.action_space("population").n + 1, dtype=int),
        ], dtype=int)

        resources = config["num_resources"]
        shared_policy = config["share_policy_nets"]
        shared_values = config["share_value_nets"]
        agent_ids = config["insert_agent_ids"]
        seed = config["trainer_seed"]
        pop_seed = config["seed"]
        wandb_id = run.id
        folder = "population_actions"
        if not os.path.exists(folder):
            os.makedirs(folder)

        # save the action distribution dict as a file
        name = f"{folder}/_r-{resources}_s-{shared_policy}_sv-{shared_values}_ai-{agent_ids}_seed-{seed}_popseed-{pop_seed}-{id}"
        with open(f"{name}_{wandb_id}.pkl", "wb") as f:
            pickle.dump(log["population_actions"], f)

        agent_action_dists = []
        for agent_id, agent_actions in log["population_actions"].items():
            counts, _ = np.histogram(agent_actions[env_id], bins=bins)
            agent_action_dists.append(counts)
        agent_action_dists = np.stack(agent_action_dists, axis=0)
        pairwise_diffs = np.abs(agent_action_dists[:, None] - agent_action_dists)
        total_diffs = pairwise_diffs.sum() // 2
        run.summary[f"Total action dist differences"] = total_diffs

        # Send action distribution as image to wandb:
        for agent_id, agent_actions in log["population_actions"].items():
            counts, _ = np.histogram(agent_actions[env_id], bins=bins)

            labels = [label for pair in zip([f"buy_{i}" for i in range(env.num_resources)], [f"sell_{i}" for i in range(env.num_resources)]) for label in pair] + [f"gather_{i}" for i in range(env.num_resources)] + ["craft"]
            if len(counts) > len(labels):
                labels.append("noop")
            action_dist = {
                label: count for label, count in zip(labels, counts)
            }
            total = sum(action_dist.values())
            action_dist = {k: v / total for k, v in action_dist.items()}
            fig = plt.figure()
            plt.bar(list(action_dist.keys()), action_dist.values())
            plt.ylabel("Percentage of actions")
            plt.ylim(0, 1)
            run.log({f"Action dist agent {agent_id}": wandb.Image(fig)}, commit=agent_id == len(log["population_actions"]) - 1)
            plt.close()

        run.finish()





