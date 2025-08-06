import numpy as np
from pettingzoo import ParallelEnv
from gym.spaces import Box, Discrete, MultiDiscrete
from typing import Dict, Tuple, Any

class EconomyEnv(ParallelEnv):
    """A multi-agent economy environment compatible with PettingZoo."""

    metadata = {"render_modes": [], "name": "economy_env"}

    def __init__(self, num_population=12, num_resources=2, max_steps=1000):
        super().__init__()
        self.num_population = num_population
        self.num_resources = num_resources
        self.max_steps_in_episode = max_steps
        self.tax_period_length = 100
        self.enable_government = True
        self.allow_noop = True
        self.starting_coin = 15
        self.trade_expiry_time = 30
        self.possible_trade_prices = np.arange(1, 11, step=2, dtype=np.int8)
        self.max_orders_per_agent = 15
        self.coin_per_craft = 20
        self.gather_labor_cost = 1
        self.craft_labor_cost = 1
        self.trade_labor_cost = 0.05
        self.craft_diff_resources_required = int(np.log2(self.num_resources)) if num_resources > 1 else 0
        self.craft_num_resource_required = 2
        self.tax_bracket_cutoffs = np.array([0, 380.980, 755.188, np.inf])
        self.isoelastic_eta = 0.27
        self.labor_coefficient = 1
        self.max_skill_level = 5
        self.base_skill_development_multiplier = 0.0

        # Agent setup
        self.agents = [f"pop_{i}" for i in range(self.num_population)] + ["gov"]
        self.possible_agents = self.agents.copy()

        # Initialize skills
        self.init_craft_skills = np.clip(np.random.normal(1, 1, self.num_population), 0, self.max_skill_level)
        self.init_gather_skills = np.clip(np.random.normal(1, 1, (self.num_population, self.num_resources)), 0, self.max_skill_level)

        # State
        self.state = None
        self.timestep = 0

    def reset(self, seed=None, options=None):
        """Reset the environment and return initial observations."""
        if seed is not None:
            np.random.seed(seed)
        
        start_coin = np.ones(self.num_population, dtype=np.int32) * self.starting_coin
        self.state = {
            "utility": {"population": np.zeros(self.num_population), "government": 0.0},
            "inventory_coin": start_coin,
            "inventory_labor": np.zeros(self.num_population),
            "inventory_resources": np.zeros((self.num_population, self.num_resources), dtype=np.int16),
            "escrow_coin": np.zeros(self.num_population, dtype=np.int32),
            "escrow_resources": np.zeros((self.num_population, self.num_resources), dtype=np.int16),
            "skills_craft": self.init_craft_skills.copy(),
            "skills_gather_resources": self.init_gather_skills.copy(),
            "market_orders": np.zeros((self.trade_expiry_time, self.num_resources, 2, self.num_population), dtype=np.int8),
            "trade_price_history": np.zeros((self.trade_expiry_time, self.num_resources), dtype=np.float16),
            "tax_rates": np.zeros(len(self.tax_bracket_cutoffs) - 1, dtype=np.float32),
            "start_year_inventory_coin": start_coin.copy(),
            "income_this_period_pre_tax": np.zeros(self.num_population, dtype=np.int32),
            "income_prev_period_pre_tax": np.zeros(self.num_population, dtype=np.int32),
            "marginal_income": np.ones(self.num_population, dtype=np.float32),
            "net_tax_payed_prev_period": np.zeros(self.num_population, dtype=np.int32),
            "productivity": 0.0,
            "equality": 0.0
        }
        self.timestep = 0
        self.calculate_utilities()
        observations = self.get_observations()
        return observations, {}

    def step(self, actions: Dict[str, Any]) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """Step the environment with actions from all agents."""
        old_utility = self.state["utility"].copy()
        pop_actions = np.array([actions[f"pop_{i}"] for i in range(self.num_population)])
        gov_action = actions["gov"] if self.enable_government else np.zeros(len(self.tax_bracket_cutoffs) - 1)

        # Update state
        self.update_state(pop_actions, gov_action)
        self.timestep += 1

        # Compute results
        observations = self.get_observations()
        rewards = self.get_rewards(old_utility)
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: self.timestep >= self.max_steps_in_episode for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        if any(truncations.values()):
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def get_observations(self):
        """Generate observations for all agents."""
        state = self.state
        is_tax_day = self.timestep % self.tax_period_length == 0 if self.enable_government else 0

        # Market info
        highest_buy = np.max(state["market_orders"], axis=0)[:, 0, :]
        lowest_sell = np.min(state["market_orders"], axis=0)[:, 1, :]
        highest_buy_per_resource = np.max(highest_buy, axis=1)
        lowest_sell_per_resource = np.min(lowest_sell, axis=1)
        avg_prices = np.nan_to_num(np.mean(state["trade_price_history"], axis=0, where=state["trade_price_history"] != 0), nan=0)

        # Population observations
        private_obs = np.column_stack([
            state["inventory_coin"] / 1000,
            state["inventory_resources"] / 10,
            state["inventory_labor"] / 100,
            state["escrow_coin"] / 1000,
            state["escrow_resources"],
            state["skills_craft"],
            state["skills_gather_resources"],
            highest_buy.T,
            lowest_sell.T,
            state["marginal_income"],
            state["income_this_period_pre_tax"] / 1000,
            state["income_prev_period_pre_tax"] / 1000,
        ])
        global_obs = np.hstack([state["tax_rates"], highest_buy_per_resource, lowest_sell_per_resource, avg_prices, is_tax_day])
        global_obs = np.tile(global_obs, (self.num_population, 1))
        pop_obs = np.hstack([private_obs, global_obs])

        # Government observation
        count_per_bracket = np.bincount(np.digitize(state["income_this_period_pre_tax"], self.tax_bracket_cutoffs) - 1, minlength=len(self.tax_bracket_cutoffs)-1)
        gov_obs = np.concatenate([
            np.array([is_tax_day, state["inventory_coin"].mean() / 1000, state["inventory_coin"].std() / 1000, np.median(state["inventory_coin"]) / 1000,
                      state["start_year_inventory_coin"].mean() / 1000, state["start_year_inventory_coin"].std() / 1000, np.median(state["start_year_inventory_coin"]) / 1000,
                      state["income_this_period_pre_tax"].mean() / 1000, state["income_this_period_pre_tax"].std() / 1000, np.median(state["income_this_period_pre_tax"]) / 1000]),
            count_per_bracket / self.num_population,
            state["tax_rates"],
            avg_prices / 10,
        ])

        return {f"pop_{i}": pop_obs[i] for i in range(self.num_population)} | {"gov": gov_obs}

    def get_rewards(self, old_utility):
        """Calculate rewards as the difference in utility."""
        new_utility = self.state["utility"]
        pop_rewards = new_utility["population"] - old_utility["population"]
        gov_reward = new_utility["government"] - old_utility["government"]
        return {f"pop_{i}": pop_rewards[i] for i in range(self.num_population)} | {"gov": gov_reward}

    def update_state(self, pop_actions, gov_action):
        """Update the environment state based on actions."""
        self.component_gather_and_craft(pop_actions)
        self.component_trading(pop_actions)
        self.component_taxation(gov_action)
        self.calculate_utilities()

    def calculate_utilities(self):
        """Update utilities for population and government."""
        agent_total_coin = self.state["inventory_coin"] + self.state["escrow_coin"]
        util_consumption = (agent_total_coin ** (1 - self.isoelastic_eta) - 1) / (1 - self.isoelastic_eta)
        util_labor = self.state["inventory_labor"] * self.labor_coefficient
        self.state["utility"]["population"] = util_consumption - util_labor

        productivity = np.sum(agent_total_coin) / self.num_population
        equality = 1 - self.get_gini(agent_total_coin)
        self.state["productivity"] = productivity
        self.state["equality"] = equality
        self.state["utility"]["government"] = productivity * equality

    def component_gather_and_craft(self, actions):
        """Handle gathering and crafting actions."""
        gather_indices = np.arange(self.num_resources) + self.trade_actions_total()
        craft_index = self.trade_actions_total() + self.num_resources

        gather_actions = (actions[:, None] == gather_indices[None, :])

        skill_success = np.random.uniform(0, 1.1, self.num_population)
        gather_bonus = gather_actions * np.floor(self.state["skills_gather_resources"] + skill_success[:, None]).astype(np.int16)
        self.state["inventory_resources"] += gather_bonus
        self.state["inventory_labor"] += np.any(gather_actions, axis=1) * self.gather_labor_cost

        craft_actions = actions == craft_index
        can_craft = (self.state["inventory_resources"] >= self.craft_num_resource_required).sum(axis=1) >= self.craft_diff_resources_required
        will_craft = craft_actions & can_craft
        craft_gains = will_craft * (self.coin_per_craft * self.state["skills_craft"]).astype(np.int32)
        self.state["inventory_coin"] += craft_gains

        highest_indices = np.argsort(self.state["inventory_resources"], axis=1)[:, ::-1][:, :self.craft_diff_resources_required]
        resource_changes = np.zeros_like(self.state["inventory_resources"], dtype=bool)
        for i, idx in enumerate(highest_indices):
            resource_changes[i, idx] = will_craft[i]
        self.state["inventory_resources"] -= resource_changes * self.craft_num_resource_required
        self.state["inventory_labor"] += will_craft * self.craft_labor_cost

    def component_trading(self, actions):
        """Handle trading actions."""
        trade_time_index = self.timestep % self.trade_expiry_time
        num_trade_actions = self.trade_actions_total()

        # Expire old orders
        expired_orders = self.state["market_orders"][trade_time_index]
        self.state["inventory_coin"] += np.sum(expired_orders[:, 0, :], axis=0)
        self.state["escrow_coin"] -= np.sum(expired_orders[:, 0, :], axis=0)
        self.state["inventory_resources"] += expired_orders[:, 1, :].astype(bool).T
        self.state["escrow_resources"] -= expired_orders[:, 1, :].astype(bool).T

        # Process new actions
        num_trade_actions = self.trade_actions_total()  # e.g., 20
        num_actions = self.action_space("pop_0").n      # e.g., 24
        one_hot_full = np.eye(num_actions, dtype=np.int8)[actions]
        one_hot_market_actions = one_hot_full[:, :num_trade_actions]
        tiled_prices = np.tile(self.possible_trade_prices, num_trade_actions // len(self.possible_trade_prices))
        one_hot_market_actions *= tiled_prices
        market_actions = one_hot_market_actions.reshape(self.num_population, self.num_resources, 2, -1).sum(axis=-1)
        self.state["market_orders"][trade_time_index] = market_actions

        agents_spend = np.sum(market_actions[:, 0, :], axis=0)
        self.state["inventory_coin"] -= agents_spend
        self.state["escrow_coin"] += agents_spend
        agents_sell = market_actions[:, 1, :].astype(bool)
        self.state["inventory_resources"] -= agents_sell.T
        self.state["escrow_resources"] += agents_sell.T
        self.state["inventory_labor"] += np.any(market_actions, axis=(0, 1)) * self.trade_labor_cost

        # Process trades
        market_orders_rolled = np.roll(self.state["market_orders"], -(trade_time_index + 1), axis=0)
        for r in range(self.num_resources):
            orders = market_orders_rolled[:, r:r+1, :, :]
            buy_orders = orders[:, 0, 0, :].flatten()
            sell_orders = orders[:, 0, 1, :].flatten()
            agent_ids = np.tile(np.arange(self.num_population), self.trade_expiry_time)
            buy_idx = np.argsort(buy_orders)[::-1]
            sell_idx = np.argsort(np.where(sell_orders == 0, np.inf, sell_orders))
            buy_orders, sell_orders = buy_orders[buy_idx], sell_orders[sell_idx]
            buy_ids, sell_ids = agent_ids[buy_idx], agent_ids[sell_idx]
            valid_trades = (buy_orders >= sell_orders) & (buy_orders != 0) & (sell_orders != 0)
            trade_prices = np.where(valid_trades, buy_orders, 0)
            self.state["inventory_coin"][sell_ids] += trade_prices * valid_trades
            self.state["escrow_coin"][buy_ids] -= trade_prices * valid_trades
            self.state["inventory_resources"][buy_ids] += valid_trades
            self.state["escrow_resources"][sell_ids] -= valid_trades
            self.state["trade_price_history"][trade_time_index, r] = np.mean(trade_prices[trade_prices != 0]) if np.any(trade_prices) else 0

        self.state["market_orders"] = np.roll(market_orders_rolled, trade_time_index + 1, axis=0)

    def component_taxation(self, actions):
        """Handle taxation actions."""
        is_tax_day = self.timestep % self.tax_period_length == 0 and self.enable_government
        if is_tax_day:
            income = self.state["inventory_coin"] + self.state["escrow_coin"] - self.state["start_year_inventory_coin"]
            self.state["income_prev_period_pre_tax"] = income
            income_in_bracket = np.clip(income[:, None] - self.tax_bracket_cutoffs[:-1], 0, self.tax_bracket_cutoffs[1:] - self.tax_bracket_cutoffs[:-1])
            tax_due = np.minimum(np.sum(income_in_bracket * self.state["tax_rates"], axis=1), self.state["inventory_coin"])
            total_tax = tax_due.sum()
            redistribute = total_tax // self.num_population
            self.state["inventory_coin"] -= tax_due
            self.state["inventory_coin"] += redistribute
            self.state["net_tax_payed_prev_period"] = tax_due - redistribute
            self.state["tax_rates"] = actions * 0.05
            self.state["start_year_inventory_coin"] = self.state["inventory_coin"] + self.state["escrow_coin"]
        
        income_this_period = self.state["inventory_coin"] + self.state["escrow_coin"] - self.state["start_year_inventory_coin"]
        self.state["income_this_period_pre_tax"] = income_this_period
        highest_bracket = np.digitize(income_this_period, self.tax_bracket_cutoffs) - 1
        self.state["marginal_income"] = 1 - self.state["tax_rates"][highest_bracket]

    def get_gini(self, endowments):
        """Calculate the Gini coefficient."""
        n = len(endowments)
        if n < 30:
            diff_ij = np.abs(endowments[:, None] - endowments[None, :])
            return np.sum(diff_ij) / (2 * n * endowments.sum() + 1e-10) / ((n - 1) / n)
        s_endows = np.sort(endowments)
        return 1 - (2 / (n + 1)) * np.sum(np.cumsum(s_endows)) / (s_endows.sum() + 1e-10)

    def observation_space(self, agent):
        """Return the observation space for an agent."""
        obs, _ = self.reset()
        if "pop" in agent:
            return Box(low=0, high=1000, shape=obs[agent].shape, dtype=np.float32)
        return Box(low=0, high=1000, shape=obs["gov"].shape, dtype=np.float32)

    def action_space(self, agent):
        """Return the action space for an agent."""
        if "pop" in agent:
            num_actions = self.num_resources + 1 + self.trade_actions_total() + (1 if self.allow_noop else 0)
            return Discrete(num_actions)
        return MultiDiscrete([21] * (len(self.tax_bracket_cutoffs) - 1))

    def trade_actions_total(self):
        """Calculate total trade actions."""
        return self.num_resources * 2 * len(self.possible_trade_prices)

if __name__ == "__main__":
    env = EconomyEnv()
    obs, _ = env.reset(seed=0)
    print("Initial observations:", obs)
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
    print("Step results:", obs, rewards)