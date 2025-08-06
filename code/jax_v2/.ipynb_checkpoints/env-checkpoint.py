import jax 
import jax.numpy as jnp
import chex
from typing import Tuple, Union, NamedTuple, Dict
import equinox as eqx
import numpy as np
import time

from gymnax.environments import spaces
from dataclasses import replace, asdict
import optax

from .util import MultiDiscrete, get_gini

# @chex.dataclass(frozen=True)
# class EnvState:
#     time: int

@chex.dataclass(frozen=True)
class EnvState:
    # For population agents (collective metrics)
    productivity: float
    equality: float

    # For population agents (individual metric)
    utility: dict[str, chex.Array]

    # For population agents (private information; human attributes)
    skills_gather_resources: chex.Array                                      # shape: (num_population, num_resources)
    skills_craft: chex.Array                                                 # shape: (num_population,)
    
    # For population agents (semi-private information; individual derivative/synthesized attribute)
    inventory_coin: chex.Array                                               # shape: (num_population,)
    inventory_labor: chex.Array                                              # shape: (num_population,)
    inventory_resources: chex.Array                                          # shape: (num_population,)

    # For population agents (public information; temporary inventory for trading in the economy)
    escrow_coin: chex.Array                                                  # shape: (num_population,)
    escrow_resources: chex.Array                                             # shape: (num_population, num_resources)

    # For population agents (public information; collective information about market state)
    market_orders: chex.Array                                                # shape: (expiry_time, num_resources * 2 (sell/buy), num_population)
    trade_price_history: chex.Array                                          # shape: (expiry_time, num_resources)

    # For tax planner agent and population agents (public information; related to tax info needed for both parties)
    tax_rates: chex.Array                                                    # shape: (len(tax_bracket_cutoffs) - 1,)
    start_year_inventory_coin: chex.Array                                    # shape: (num_population,) 
    income_this_period_pre_tax: chex.Array                                   # shape: (num_population,) 
    income_prev_period_pre_tax: chex.Array                                   # shape: (num_population,) 
    marginal_income: chex.Array                                              # shape: (num_population,) 
    net_tax_payed_prev_period: chex.Array                                    # shape: (num_population,) 

    # Generic info
    timestep: int = 0
    

class TimeStep(NamedTuple):
    observation: chex.Array
    reward: Union[float, chex.Array]
    terminated: bool
    truncated: bool
    info: dict

class JaxBaseEnv(eqx.Module):
    """
    Because this class inherits from eqx.Module, it is a Pytree node and a dataclass
    """

    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], EnvState]:
        raise NotImplementedError


    # still needed for eval_env
    def step(self, key: chex.PRNGKey, state: EnvState, action: Union[int, float, chex.Array]) -> Tuple[TimeStep, EnvState]:
        """
        This code is similar to:
        if done:
            next_state = state_reset
            obs        = obs_reset
        else:
            next_state = state_step
            obs        = obs_step
        But because JAX need everythign to be traceable, we : 
        - Precompute two scenario (are we done yet? step or reset?)
        - Tree-map + select for all field state
        - Use lax cond to choose the proper observation

        With that scheme, the step function still can be pure functional, thus could be jit-ted and vmap-ed.
        """

        # Scenario 1: step as usual 
        (obs_step, reward, terminated, truncated, info), state_step = self.step_env(key, state, action)

        # Scenario 2: reset
        obs_reset, state_reset = self.reset(key)

        # terminated or truncated? --> done
        done = jnp.any(jnp.logical_or(terminated["population"], truncated["population"]))

        # observe next_state based on 2 scenario + done condition
        # jax.lax.select(cond, A, B) → if cond True, then return A, else B.
        next_state = jax.tree_util.tree_map(lambda x_reset, x_step: jax.lax.select(done, x_reset, x_step), state_reset, state_step)

        # select observation based on done condition
        obs = jax.lax.cond(done, lambda: obs_reset, lambda: obs_step)

        # Add last observation
        info["terminal_observation"] = obs_step

        return TimeStep(obs, reward, terminated, truncated, info), next_state

    # Usually used 
    def step_env(self, key: chex.PRNGKey, state: EnvState, action: Dict[str, chex.Array]) -> Tuple[TimeStep, EnvState]:
        raise NotImplementedError


    def __check_init__(self):
        """
        To check validity of initialized parameters     
        """
        pass


class EconomyEnv(JaxBaseEnv):
    name: str = "economy_env"
    seed: int = 0
    
    enable_government: bool = True
    allow_noop: bool = True

    num_population: int = 4
    num_resources: int = 2

    # Steps related
    max_steps_in_episode: int = 1000
    tax_period_length: int = 100

    # Coins
    starting_coin: int = 15

    # Skills related
    init_gather_skills: np.ndarray = None
    init_craft_skills: np.ndarray = None
    max_skill_level: float = 5
    base_skill_development_multiplier: float = .0

    # Craft related
    craft_diff_resources_required: int = 2
    craft_num_resource_required: int = 2
    coin_per_craft : int = 20
    
    # Labor costs
    gather_labor_cost: int = 1
    craft_labor_cost: int = 2 # Change according to AI Economist to be greater
    trade_labor_cost: int = 0.05
    labor_coefficient: float = 1
    
    # Trades related
    trade_expiry_time: int = 30
    max_orders_per_agent : int = 15
    # Default for prices: [1,3,5,7,9]
    possible_trade_prices: np.ndarray = eqx.field(converter=np.asarray, default_factory = lambda: np.arange(1, 11, step=2, dtype=np.int8))

    # Tax related
    # Indonesia: 
    # 0 - 60jt      : 5%
    # 60 - 250jt    : 15%
    # 250 - 500jt   : 25%
    # 500 - 5000jt  : 30%
    # >5000jt       : 35%
    # Scaled down --> /1e6
    # tax_bracket_cutoffs_default = np.array([0, 60, 250, 500, 5000, np.inf]) 
    tax_bracket_cutoffs: np.ndarray = eqx.field(converter=np.asarray, default_factory = lambda: np.array([0, 60, 250, 500, 5000, np.inf]) )
    
    # Utility factor (diminishing return)
    isoelastic_eta : float = 0.27
    
    # Rarely used
    create_info: bool = False
    # create_info: bool = True
    insert_agent_ids: bool = False

    # General explanation: class attributes vs @property
    # @property:
    # - is used to create derivative attribute,  
    # - it is recomputed every time we access it.
    # - can be set at initialization, e.g., EconomyEnv({"num_agents": 4})
    # Meanwhile, the class attributes are:
    # - static, 
    # - it will become leaf in pytree JAX/Equinox, 
    # - could be set via constructor (__init__)

    @property
    def num_agents(self):
        # return num_population_agents + 1 tax_planner
        return self.num_population + 1

    @property
    def trade_actions_per_resource(self):
        return 2 * len(self.possible_trade_prices)

    @property
    def trade_actions_total(self):
        return self.num_resources * self.trade_actions_per_resource      

    # This one can't be a property because it needs an argument, i.e., resource_index
    def gather_resource_action_index(self, resource_index: int):
        return self.trade_actions_total + resource_index
        
    @property
    def craft_action_index(self):
        return self.trade_actions_total + self.num_resources

    def __post_init__(self):
        key = jax.random.PRNGKey(self.seed)
        key, subkey = jax.random.split(key)

        if self.init_gather_skills is None:
            # Use normal distribution with mean = 0, variance=1, then add 1 to it
            # So eventually we'll get distrbution with mean = 1
            # Then clip if the value exceed the max skill level to the value of max
            init_gather_skills = jax.random.normal(key, shape=(self.num_population, self.num_resources)) + 1
            init_gather_skills = jnp.clip(init_gather_skills, 0, self.max_skill_level)
            # self.__setattr__("init_gather_skills", init_gather_skills)
            self.init_gather_skills = init_gather_skills

        if self.init_craft_skills is None:
            # The same key is used, it's ok bcs the dimension of init_craft_skills is different from init_gather_skills, thus will produce different result
            # init_craft_skills = jax.random.normal(key, shape=(self.num_population,)) + 1

            # Try different keys to make sure it's independent random
            init_craft_skills = jax.random.normal(subkey, shape=(self.num_population,)) + 1
            init_craft_skills = jnp.clip(init_craft_skills, 0, self.max_skill_level)
            # self.__setattr__("init_craft_skills", init_craft_skills)
            self.init_craft_skills = init_craft_skills        

    # General explanation: eqx.filter_jit
    # Filtered and jitted function uses eqx.filter_jit:
    # - Filter is for filtering what need to be updated
    # - Jitted is for just-in-time compiling the function so that it is faster 

    
    @eqx.filter_jit
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], EnvState]:
        start_coin = jnp.ones(self.num_population, dtype=jnp.int32) * self.starting_coin
        state = EnvState(
            utility={
                "population": jnp.zeros(self.num_population),
                "government": 0.
            },
            inventory_coin=start_coin,
            inventory_labor=jnp.zeros(self.num_population),
            inventory_resources=jnp.zeros((self.num_population, self.num_resources), dtype=jnp.int16),
            escrow_coin=jnp.zeros(self.num_population, dtype=jnp.int32),
            escrow_resources=jnp.zeros((self.num_population, self.num_resources), dtype=jnp.int16),
            skills_craft=self.init_craft_skills,
            skills_gather_resources=self.init_gather_skills,
            market_orders=jnp.zeros((self.trade_expiry_time, self.num_resources, 2, self.num_population), dtype=jnp.int8), # 2 for buy and sell
            trade_price_history=jnp.zeros((self.trade_expiry_time, self.num_resources), dtype=jnp.float16),
            tax_rates=jnp.zeros(len(self.tax_bracket_cutoffs) - 1, dtype=jnp.float32),
            start_year_inventory_coin=start_coin,
            income_this_period_pre_tax=jnp.zeros(self.num_population, dtype=jnp.int32),
            income_prev_period_pre_tax=jnp.zeros(self.num_population, dtype=jnp.int32),
            marginal_income=jnp.ones(self.num_population, dtype=jnp.float32),
            net_tax_payed_prev_period=jnp.zeros(self.num_population, dtype=jnp.int32),
            timestep=0,
            productivity=0.,
            equality=0.
        )
        state = self.calculate_utilities(state)
        observations = self.get_observations_and_action_masks(state)
        return observations, state
    
    @eqx.filter_jit
    def step_env(self, rng: chex.PRNGKey, state: EnvState, actions: Dict[str, chex.Array]) -> Tuple[TimeStep, EnvState]:

        new_state = self.update_state(state, actions, rng)
        observations = self.get_observations_and_action_masks(new_state)
        reward = self.get_rewards(state, new_state)
        terminated, truncated = self.get_terminal_truncated(new_state)
        info = self.get_info(new_state, actions)

        return TimeStep(observations, reward, terminated, truncated, info), new_state
    
    def get_observations_and_action_masks(self, state: EnvState) -> Dict[str, chex.Array]:
        obs = self.get_observations(state)
        action_masks = self.get_action_masks(state)
        observations = {
            key: {"observation": obs[key], "action_mask": action_masks[key]} 
            for key in obs
        }
        return observations

    
    @eqx.filter_jit
    def get_observations(self, state: EnvState) -> Dict[str, chex.Array]:
        """
            Should take in a state and return an observation array of shape (num_population, num_features)
            Also returns the action mask of shape (num_population, num_actions)
        """

        is_tax_day = state.timestep % self.tax_period_length == 0 if self.enable_government else 0

        ### Market info
        # state.market_orders = of shape (expiry_time, num_resources, 2, num_population)
        # for each resource we need the highest buy per agent and lowest sell per agent
        highest_order_per_resource_per_agent = jnp.max(state.market_orders, axis=0)
        lowest_order_per_resource_per_agent = jnp.min(state.market_orders, axis=0)
        highest_buy_order_per_resource_per_agent = highest_order_per_resource_per_agent[:, 0, :]
        lowest_sell_order_per_resource_per_agent = lowest_order_per_resource_per_agent[:, 1, :]
        highest_buy_order_per_resource = jnp.max(highest_buy_order_per_resource_per_agent, axis=1)
        lowest_sell_order_per_resource = jnp.min(lowest_sell_order_per_resource_per_agent, axis=1)
        average_prices = jnp.nan_to_num(
            jnp.mean(state.trade_price_history, axis=0, where=state.trade_price_history != 0),
            nan=0
        )

        private_observations = [ 
            state.inventory_coin / 1000,
            state.inventory_resources / 10,
            state.inventory_labor / 100,
            state.escrow_coin / 1000,
            state.escrow_resources,
            state.skills_craft,
            state.skills_gather_resources,
            highest_buy_order_per_resource_per_agent.T,
            lowest_sell_order_per_resource_per_agent.T,
            state.marginal_income,
            state.income_this_period_pre_tax / 1000,
            state.income_prev_period_pre_tax / 1000,
        ]
        if self.insert_agent_ids:
            agent_ids = np.arange(self.num_population)
            binary_agent_ids = ((agent_ids[:, None] & (1 << np.arange(self.num_population.bit_length()))) > 0).astype(int)[:, ::-1]
            private_observations.append(binary_agent_ids)
        private_observations = jnp.column_stack(private_observations)

        global_observations = jnp.hstack([
            # state.timestep,
            state.tax_rates,
            highest_buy_order_per_resource,
            lowest_sell_order_per_resource,
            average_prices,
            is_tax_day,
        ])
        global_observations = jnp.broadcast_to(global_observations, (self.num_population, global_observations.shape[0]))

        observations_population = jnp.hstack([private_observations, global_observations])

        
        # the number of agents that are in each of the brackets:
        highest_brackets_per_agent = jnp.digitize(state.income_this_period_pre_tax, self.tax_bracket_cutoffs) - 1
        count_per_bracket = jnp.bincount(highest_brackets_per_agent, length=len(self.tax_bracket_cutoffs)-1)

        observation_government = jnp.concatenate([
            jnp.array([
                is_tax_day, 
                state.inventory_coin.mean() / 1000,
                state.inventory_coin.std() / 1000,
                jnp.median(state.inventory_coin) / 1000,
                state.start_year_inventory_coin.mean() / 1000,
                state.start_year_inventory_coin.std() / 1000,
                jnp.median(state.start_year_inventory_coin) / 1000,
                state.income_this_period_pre_tax.mean() / 1000,
                state.income_this_period_pre_tax.std() / 1000,
                jnp.median(state.income_this_period_pre_tax) / 1000,
            ]),
            count_per_bracket / self.num_population,
            state.tax_rates,
            average_prices / 10,
        ]).flatten()

        return {
            "population": observations_population,
            "government": observation_government
        }

    @eqx.filter_jit
    def get_action_masks(self, state: EnvState) -> chex.Array:
        # For convinience, trade actions will be the first actions, this is helpful in the trade_action_processing function
        coin_inventory = state.inventory_coin
        resources_inventory = state.inventory_resources 

        ### trade
        # prices = np.arange(self.trade_price_floor, self.trade_price_ceiling + 1)
        prices = self.possible_trade_prices
        num_trade_actions = int(self.trade_actions_per_resource / 2)
        # Buy orders (need enough coin)
        buy_resource_masks = (coin_inventory[:, None] >= prices).astype(jnp.bool)
        buy_resource_masks = jnp.expand_dims(buy_resource_masks, axis=1).repeat(self.num_resources, axis=1)
        # Sell orders (need at least 1 resource)
        sell_resource_masks = (resources_inventory >= 1).astype(jnp.bool)[:, :, None].repeat(num_trade_actions, axis=-1)
        trade_masks = jnp.concatenate([buy_resource_masks, sell_resource_masks], axis=-1).reshape(self.num_population, -1)

        # agent can't trade if they reached the max number of orders
        num_orders_per_agent = jnp.count_nonzero(state.market_orders, axis=(0, 1, 2))
        orders_remaining = (num_orders_per_agent <= self.max_orders_per_agent)[:, None]
        trade_masks = trade_masks * orders_remaining

        ### gather: always available
        gather_masks = jnp.ones((self.num_population, self.num_resources), dtype=jnp.int16)

        ### craft
        # craft_masks = (resources_inventory >= self.craft_num_resource_required).all(axis=1)[:, None].astype(jnp.bool)
        craft_masks = (
            (resources_inventory >= self.craft_num_resource_required).sum(axis=1) >= self.craft_diff_resources_required
        )[:, None].astype(jnp.bool)

        population_masks = jnp.concatenate([trade_masks, gather_masks, craft_masks], axis=1)

        if self.allow_noop:
            do_nothing_masks = jnp.ones((self.num_population, 1), dtype=jnp.bool)
            population_masks = jnp.concatenate([population_masks, do_nothing_masks], axis=1)

        # Gov actions: won't have any effect when not a tax day
        gov_action_space_nvec = self.action_space("government").nvec
        government_masks = jnp.ones((len(gov_action_space_nvec), gov_action_space_nvec[0]), dtype=jnp.bool)

        return {
            "population": population_masks,
            "government": government_masks
        }
    

    @eqx.filter_jit
    def get_rewards(self, old_state: EnvState, new_state: EnvState) -> chex.Array:
        """ Returns the difference in utility for a timestep as the reward """
        return jax.tree.map(
            lambda x, y: y - x, old_state.utility, new_state.utility
        )
        
    @eqx.filter_jit
    def get_terminal_truncated(self, state: EnvState) -> Tuple[bool, bool]:
        terminated = False # no termination
        truncated = state.timestep >= self.max_steps_in_episode
        return ({
            "population": jnp.broadcast_to(terminated, (self.num_population,)),
            "government": terminated
        }, {
            "population": jnp.broadcast_to(truncated, (self.num_population,)),
            "government": truncated
        })
    
    @eqx.filter_jit
    def get_info(self, state: EnvState, actions) -> Dict[str, chex.Array]:
        if not self.create_info:
            return {
                "coin": state.inventory_coin,
                "labor": state.inventory_labor,
                "productivity": state.productivity,
                "equality": state.equality,
            }
        state_dict = asdict(state)
        state_dict.update({"population_actions": actions["population"]})
        state_dict.update({"government_actions": actions["government"]})
        state_dict.update({"population_utility": state.utility["population"]})
        state_dict.update({"government_utility": state.utility["government"]})
        info_keys = [
            # "escrow_coin",
            # "escrow_resources",
            "inventory_coin",
            "inventory_labor",
            # "inventory_resources",
            "skills_craft",
            # "skills_gather_resources",
            "population_utility",
            # "government_utility",
            "population_actions",
            # "government_actions",
            "timestep",
            "tax_rates",
            "trade_price_history",
            "productivity",
            "equality",
            # "income_this_period_pre_tax",
            # "income_prev_period_pre_tax",
            # "marginal_income",
            # "net_tax_payed_prev_period",
        ]
        info = {}
        for key in info_keys:
            if state_dict[key].shape == (self.num_population,):
                info[key] = {
                    i: state_dict[key][i] for i in range(self.num_population)
                }
            elif state_dict[key].shape == (self.num_population, self.num_resources):
                info[key] = {}
                for r in range(self.num_resources):
                    info[key][r] = {
                        i: state_dict[key][i, r] for i in range(self.num_population)
                    }
            elif key == "government_actions" or key == "tax_rates":
                info[key] = {
                    i: state_dict[key][i] for i in range(len(state_dict[key]))
                }
            elif key == "trade_price_history":
                info[key] = jnp.nan_to_num(
                    jnp.mean(state_dict[key], axis=0, where=state_dict[key] != 0),
                    nan=0
                )
                info[key] = {
                    i: info[key][i] for i in range(len(info[key]))
                }
            else:
                info[key] = state_dict[key]
        return info

    @eqx.filter_jit
    def update_state(self, state: EnvState, action: Dict[str, chex.Array], rng: chex.PRNGKey) -> EnvState:
        gather_key, trade_key = jax.random.split(rng, 2)

        # POPULATION
        population_actions = action["population"] # an array with a discrete action for each agent
        state = self.component_gather_and_craft(state, population_actions, gather_key)
        state = self.component_trading(state, population_actions, trade_key)

        # GOVERNMENT
        # NOTE: component taxation also updates parts of the observation that are used, even when government is disabled
        government_action = action["government"] # an array with a multi-discrete action for the government
        state = self.component_taxation(state, government_action)

        # Calculate utilities
        state = self.calculate_utilities(state)

        return state.replace(
            timestep=state.timestep + 1,
        )
    
    def calculate_utilities(self, state: EnvState) -> Dict[str, chex.Array]:
        """
            Utility functions per agent, dictating the rewards.
            Rewards are the difference in utility per timestep.
            These utility functions follow that of the AI-economist:
            https://github.com/salesforce/ai-economist/blob/master/ai_economist/foundation/scenarios/utils/rewards.py
        """
        agent_total_coin = state.inventory_coin + state.escrow_coin

        # Population utility: isoelastic utility minus labor
        # https://en.wikipedia.org/wiki/Isoelastic_utility
        util_consumption = (agent_total_coin ** (1 - self.isoelastic_eta) - 1) / (1 - self.isoelastic_eta)
        util_labor = state.inventory_labor * self.labor_coefficient
        util_population = util_consumption - util_labor

        # Government utility: productivity * equality
        EQUALITY_WEIGHT = 1.0 # 0 (U = prod) and 1 (U = prod * eq)
        productivity = jnp.sum(agent_total_coin) / self.num_population
        equality = 1 - get_gini(agent_total_coin)
        equality_weighted = EQUALITY_WEIGHT * equality + (1 - EQUALITY_WEIGHT)
        util_government = equality_weighted * productivity

        return state.replace(
            utility = {
                "population": util_population,
                "government": util_government
            },
            productivity=productivity,
            equality=equality
        )
    
    @eqx.filter_jit
    def component_gather_and_craft(self, state: EnvState, agent_actions: chex.Array, key: chex.PRNGKey) -> EnvState:
        gather_resource_action_indices = np.arange(self.num_resources) + self.gather_resource_action_index(0)

        key, luck_key = jax.random.split(key)
        skill_success = jax.random.uniform(luck_key, (self.num_population,), maxval=1.1)
        labor_inventories = state.inventory_labor
        resource_inventories = state.inventory_resources
        coin_inventories = state.inventory_coin
        
        gather_actions = (agent_actions == gather_resource_action_indices[:, None]).T # (num_population, num_resources)
        # gather_bonus = gather_actions * (jnp.floor(state.skills_gather_resources)).astype(jnp.int16)
        gather_bonus = gather_actions * (jnp.floor(state.skills_gather_resources + skill_success[:, None])).astype(jnp.int16)
        resource_inventories += (gather_bonus).astype(jnp.int16)
        labor_inventories += jnp.any(gather_actions, axis=1) * self.gather_labor_cost
        
        craft_actions = agent_actions == self.craft_action_index
        craft_actions = craft_actions # & (resource_inventories >= self.craft_num_resource_required).all(axis=1)
        craft_gains = craft_actions * (self.coin_per_craft * state.skills_craft).astype(jnp.int32)
        coin_inventories += craft_gains.astype(jnp.int32)

        # Crafting:
        can_craft = (resource_inventories >= self.craft_num_resource_required).sum(axis=1) >= self.craft_diff_resources_required
        will_craft = craft_actions * can_craft

        # Fixed arrays:
        highest_resource_indices = jnp.argsort(resource_inventories, axis=1, descending=True)
        resources_to_craft_with = jnp.zeros(resource_inventories.shape, dtype=bool)
        resources_to_craft_with = resources_to_craft_with.at[np.arange(self.num_population)[:, None], highest_resource_indices[:, :self.craft_diff_resources_required]].set(True)
        resource_changes = resources_to_craft_with * self.craft_num_resource_required * will_craft[:, None]

        resource_inventories -= resource_changes
        # resource_inventories -= (craft_actions * self.craft_num_resource_required)[:, None].astype(jnp.int16)
        labor_inventories += (will_craft * self.craft_labor_cost)

        # Skill development
        if self.base_skill_development_multiplier > 0:
            sched = optax.exponential_decay(
                init_value=self.base_skill_development_multiplier, 
                transition_steps=5, 
                decay_rate=0.005
            ) # learning with high skill is harder
            gather_multiplier = sched(state.skills_gather_resources)
            craft_multiplier = sched(state.skills_craft)
            gather_skill_development = (gather_actions * gather_multiplier) + 1
            skills_gather_resources = jnp.minimum(state.skills_gather_resources * gather_skill_development, self.max_skill_level)
            craft_skill_development = (will_craft * craft_multiplier) + 1
            skills_craft = jnp.minimum(state.skills_craft * craft_skill_development, self.max_skill_level)
            state = state.replace(
                skills_gather_resources=skills_gather_resources,
                skills_craft=skills_craft
            )

        return state.replace(
            inventory_coin=coin_inventories,
            inventory_labor=labor_inventories,
            inventory_resources=resource_inventories
        )

    @eqx.filter_jit
    def component_trading(self, state: EnvState, actions: chex.Array, key: chex.PRNGKey) -> EnvState:
        trade_time_index = state.timestep % self.trade_expiry_time
        # prices = np.arange(self.trade_price_floor, self.trade_price_ceiling + 1, dtype=jnp.int16)
        prices = self.possible_trade_prices
        num_trade_actions = self.trade_actions_total

        coin_inventory = state.inventory_coin
        coin_escrow = state.escrow_coin
        resource_inventory = state.inventory_resources
        resource_escrow = state.escrow_resources
        labor_inventory = state.inventory_labor
        market_orders = state.market_orders # (expiry_time, num_resources, 2, num_population)
        trade_price_history = state.trade_price_history

        ### Expire previous bids/asks: return escrow to inventory
        expired_orders = market_orders[trade_time_index]
        expired_buys = expired_orders[:, 0, :]
        expired_sells = expired_orders[:, 1, :]
        coin_inventory += jnp.sum(expired_buys, axis=0, dtype=jnp.int32)
        coin_escrow -= jnp.sum(expired_buys, axis=0, dtype=jnp.int32)
        resource_inventory += expired_sells.astype(jnp.bool).T
        resource_escrow -= expired_sells.astype(jnp.bool).T

        ### Process actions (new bids/asks)
        # create a one-hot encoded matrix from the actions array (the first num_actions in actions are trade actions)
        one_hot_market_actions = jax.nn.one_hot(actions, num_trade_actions, dtype=jnp.int8) # (num_population, num_trade_actions)
        one_hot_market_actions *= jnp.tile(prices, num_trade_actions // len(prices)) # correct for pricing
        market_actions = one_hot_market_actions.reshape(self.num_population, self.num_resources, 2, -1).sum(axis=-1, dtype=jnp.int8)
        market_actions = jnp.moveaxis(market_actions, 0, -1).astype(jnp.int8) # (num_resources, 2, num_population) (these are the action of this timestep)

        # update market state:
        market_orders = market_orders.at[trade_time_index].set(market_actions)

        # update inventories
        agents_spend_on_buys = jnp.sum(market_actions[:, 0, :], axis=0, dtype=jnp.int32) # (num_population,)
        agents_that_sell_per_resource = jnp.array(market_actions[:, 1, :], dtype=jnp.bool) # (num_resources, num_population)
        agents_that_traded = jnp.any(market_actions, axis=(0, 1)) # (num_population,)

        coin_inventory -= agents_spend_on_buys
        coin_escrow += agents_spend_on_buys
        resource_inventory -= agents_that_sell_per_resource.T
        resource_escrow += agents_that_sell_per_resource.T
        labor_inventory += agents_that_traded * self.trade_labor_cost
                     
        # Make sure the oldest orders are the first in the array (so that they are prioritized):
        market_orders_rolled = jnp.roll(market_orders, -(trade_time_index+1), axis=0)

        def process_resource_orders(resource_orders: chex.Array):
            reordered_orders = jnp.squeeze(resource_orders, axis=1)
            # randomize agent order such that final tie breaker is random
            random_agent_order = jax.random.permutation(key, np.arange(self.num_population))
            reordered_orders = reordered_orders[:, :, random_agent_order]
            reordered_orders = jnp.moveaxis(reordered_orders, 1, 0)
            reordered_orders = reordered_orders.reshape(2, -1)
            agent_ids = jnp.tile(random_agent_order, self.trade_expiry_time)
            trade_times = jnp.repeat(np.arange(self.trade_expiry_time), self.num_population)

            buy_orders = reordered_orders[0]
            sell_orders = reordered_orders[1]
            order_of_buys = jnp.argsort(buy_orders, descending=True)#[::-1]
            order_of_sells = jnp.argsort(jnp.where(sell_orders == 0, jnp.inf, sell_orders))
            buy_orders = buy_orders[order_of_buys]
            sell_orders = sell_orders[order_of_sells]
            buy_agent_ids = agent_ids[order_of_buys]
            sell_agent_ids = agent_ids[order_of_sells]
            buy_trade_times = trade_times[order_of_buys]
            sell_trade_times = trade_times[order_of_sells]

            valid_trades = (buy_orders >= sell_orders) & (buy_orders != 0) & (sell_orders != 0)
            trade_prices = (jax.lax.select(sell_trade_times > buy_trade_times, sell_orders, buy_orders)) * valid_trades
            buyers_discounts = (buy_orders - trade_prices) * valid_trades
            num_resources_traded = valid_trades.astype(jnp.int16)

            # where num_resources_trades == 0, the trade did not occur
            # set buy_agent_ids and sell_agent_ids to self.num_population + 2 (out of bounds)
            # JAX will ignore these indices
            buy_agent_ids += (self.num_population * 2) * ~valid_trades
            sell_agent_ids += (self.num_population * 2) * ~valid_trades

            coin_inventory_changes = jnp.zeros(self.num_population, dtype=jnp.int32)
            coin_escrow_changes = jnp.zeros(self.num_population, dtype=jnp.int32)
            resource_inventory_changes = jnp.zeros(self.num_population, dtype=jnp.int16)
            resource_escrow_changes = jnp.zeros(self.num_population, dtype=jnp.int16)

            coin_inventory_changes = coin_inventory_changes.at[sell_agent_ids].add(trade_prices)
            coin_inventory_changes = coin_inventory_changes.at[buy_agent_ids].add(buyers_discounts)
            coin_escrow_changes = coin_escrow_changes.at[buy_agent_ids].add(-(trade_prices + buyers_discounts))
            resource_inventory_changes = resource_inventory_changes.at[buy_agent_ids].add(num_resources_traded)
            resource_escrow_changes = resource_escrow_changes.at[sell_agent_ids].add(-num_resources_traded)

            inventory_changes = jnp.stack([
                coin_inventory_changes,
                coin_escrow_changes,
                resource_inventory_changes,
                resource_escrow_changes
            ], axis=1)

            # Price history
            avg_trade_price_this_step = jnp.nan_to_num(
                jnp.mean(trade_prices, where=trade_prices != 0), nan=0
            )

            # update the market itself, set occured trades to 0
            resource_orders = resource_orders.at[buy_trade_times, 0, 0, buy_agent_ids].set(0)
            resource_orders = resource_orders.at[sell_trade_times, 0, 1, sell_agent_ids].set(0)

            return (inventory_changes, avg_trade_price_this_step, resource_orders)

        per_resource_orders = jnp.split(market_orders_rolled, self.num_resources, axis=1)
        orders_out = jax.tree.map(process_resource_orders, per_resource_orders)

        inventory_changes = jnp.stack([x[0] for x in orders_out], axis=1)
        total_coin_inventory_changes = inventory_changes[:, :, 0].sum(axis=1)
        total_coin_escrow_changes = inventory_changes[:, :, 1].sum(axis=1)
        resource_inventory_changes = inventory_changes[:, :, 2].astype(jnp.int16)
        resource_escrow_changes = inventory_changes[:, :, 3].astype(jnp.int16)
        avg_trade_price_this_step = jnp.array([x[1] for x in orders_out], dtype=jnp.float16)
        market_orders_rolled = jnp.concatenate([x[2] for x in orders_out], axis=1)

        coin_inventory += total_coin_inventory_changes
        coin_escrow += total_coin_escrow_changes
        resource_inventory += resource_inventory_changes
        resource_escrow += resource_escrow_changes
        trade_price_history = trade_price_history.at[trade_time_index].set(avg_trade_price_this_step)

        # roll back to original order
        market_orders = jnp.roll(market_orders_rolled, (trade_time_index+1), axis=0)

        return state.replace(
            inventory_coin=coin_inventory,
            escrow_coin=coin_escrow,
            inventory_resources=resource_inventory,
            escrow_resources=resource_escrow,
            inventory_labor=labor_inventory,
            market_orders=market_orders,
            trade_price_history=trade_price_history
        )
    
    def component_taxation(self, state: EnvState, actions: chex.Array) -> EnvState:

        def process_tax_day(state: EnvState):
            inventory_coin = state.inventory_coin
            year_income_per_agent = income_prev_period_pre_tax
            tax_rates = state.tax_rates
            tax_bracket_cutoffs = self.tax_bracket_cutoffs

            income_in_tax_bracket = jnp.clip(year_income_per_agent[:, None] - tax_bracket_cutoffs[:-1], 0, tax_bracket_cutoffs[1:] - tax_bracket_cutoffs[:-1])
            tax_in_brackets_per_agent = income_in_tax_bracket * tax_rates
            total_tax_due_per_agent = tax_in_brackets_per_agent.sum(axis=-1)
            # can't pay more than you have in inventory (escrow is not considered)
            total_tax_due_per_agent = jnp.minimum(total_tax_due_per_agent, inventory_coin).astype(jnp.int32)
            total_tax_due = total_tax_due_per_agent.sum()
            taxes_to_distribute = (total_tax_due // self.num_population).astype(jnp.int32) # Uniform distribution of taxes

            # Collect taxes and redistribute
            inventory_coin -= total_tax_due_per_agent
            inventory_coin += taxes_to_distribute
            net_tax_payed = total_tax_due_per_agent - taxes_to_distribute

            # Now set the new tax rates according to the actions
            # actions is an array in [0, 20] with an element per bracket. e.g. action == 3: 15% (3 * 5%)
            new_tax_rates = jnp.array(actions, dtype=jnp.float32) * 0.05

            # Update the state along with the start_year_inventory_coin
            state = state.replace(
                inventory_coin=inventory_coin,
                tax_rates=new_tax_rates,
                net_tax_payed_prev_period=net_tax_payed
            )

            return state

        is_tax_day = state.timestep % self.tax_period_length == 0 if self.enable_government else False
        income_prev_period_pre_tax = jax.lax.select(
            is_tax_day,
            state.inventory_coin + state.escrow_coin - state.start_year_inventory_coin,
            state.income_prev_period_pre_tax
        )
        start_year_inventory_coin = jax.lax.select(
            is_tax_day,
            state.inventory_coin + state.escrow_coin,
            state.start_year_inventory_coin
        )
        income_this_period_pre_tax = state.inventory_coin + state.escrow_coin - start_year_inventory_coin
        
        state = jax.lax.cond(
            is_tax_day,
            process_tax_day,
            lambda state: state,
            state
        )

        # Marginal incomes
        highest_bracket_per_agent = jnp.digitize(income_this_period_pre_tax, self.tax_bracket_cutoffs) - 1
        applicable_tax_rates = state.tax_rates[highest_bracket_per_agent]
        return state.replace(
            marginal_income=1 - applicable_tax_rates,
            income_this_period_pre_tax=income_this_period_pre_tax,
            income_prev_period_pre_tax=income_prev_period_pre_tax,
            start_year_inventory_coin=start_year_inventory_coin
        )
    
    @eqx.filter_jit
    def obs_dict_to_neural_input(self, obs_dict: dict):
        return jnp.array(jax.tree.leaves(obs_dict))
    
    def observation_space(self, agent: str):
        obs, _ = self.reset(jax.random.PRNGKey(0))
        if agent == "population":
            obs = obs["population"]["observation"][0]
            return spaces.Box(
                low=jnp.full(obs.shape[-1], 0),
                high=jnp.full(obs.shape[-1], 1000),
                shape=(obs.shape[-1],),
                dtype=jnp.float32
            )
        elif agent == "government":
            obs = obs["government"]["observation"]
            return spaces.Box(
                low=jnp.full(obs.shape[0], 0),
                high=jnp.full(obs.shape[0], 1000),
                shape=obs.shape[0],
                dtype=jnp.float32
            )
        else:
            raise ValueError(f"Unknown agent: {agent}")
        
    def action_space(self, agent: str):
        if agent == "population":
            num_actions = 1 if self.allow_noop else 0 # do nothing
            num_actions += self.num_resources # gather
            num_actions += 1 # craft
            num_actions += self.trade_actions_total # trade (buy and sell)
            # for convenience, in a discrete action space, we assume the trade actions
            # to be the first (2 * self.trade_actions_total) actions
            return spaces.Discrete(num_actions)
        elif agent == "government":
            num_actions_per_bracket = 21 # every 5% up to 100% (incl. 0%)
            num_brackets = len(self.tax_bracket_cutoffs) - 1
            actions = np.full(num_brackets, num_actions_per_bracket)
            return MultiDiscrete(actions)
        else:
            raise ValueError(f"Unknown agent: {agent}")


class JaxEnvWrapper(eqx.Module):
    _env: eqx.Module 
    
    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)


@chex.dataclass(frozen=True)
class LogEnvState:
    env_state: EnvState
    episode_returns: float
    returned_episode_returns: float
    timestep: int


class LogWrapper(JaxEnvWrapper):
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, LogEnvState]:
        obs, env_state = self._env.reset(key)
        num_agents = self._env.num_agents
        state = LogEnvState(
            env_state=env_state,
            episode_returns=jnp.zeros(num_agents),
            returned_episode_returns=jnp.zeros(num_agents),
            timestep=0,
        )
        return obs, state

    def step(
        self,
        key: chex.PRNGKey,
        state: LogEnvState,
        action: Union[int, float, chex.Array],
    ) -> Tuple[TimeStep, LogEnvState]:
        (obs, reward, terminated, truncated, info), env_state = self._env.step(
            key, state.env_state, action
        )
        ep_rewards = jax.tree.leaves(reward)
        ep_rewards = jnp.concatenate([ep_rewards[1], jnp.expand_dims(ep_rewards[0], axis=-1)])
        done = jnp.any(jnp.logical_or(terminated["population"], truncated["population"]))
        new_episode_return = state.episode_returns + ep_rewards
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done)
            + new_episode_return * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode"] = done
        info["timestep"] = state.timestep
        return TimeStep(obs, reward, terminated, truncated, info), state

if __name__ == "__main__":
    env = EconomyEnv()
    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)
    print("Initial observations:", obs)
    print("Initial state:", state)

    actions = {
        "population": jnp.array([0, 1, 2, 3]),  # Dummy actions
        "government": jnp.array([0, 0, 0, 0, 0])  # Dummy tax rates
    }
    timestep, new_state = env.step_env(key, state, actions)
    print("Step result:", timestep)
    print("New state:", new_state)


    
    