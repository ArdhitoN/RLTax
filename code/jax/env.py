import jax 
import jax.numpy as jnp
import chex
from typing import Tuple, Union, NamedTuple
import equinox as eqx
import numpy as np
import time

from gymnax.environments import spaces
from dataclasses import replace, asdict
import optax

from utils import MultiDiscrete, get_gini

# @chex.dataclass(frozen=True)
# class EnvState:
#     time: int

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
    income_prev_preiod_pre_tax: chex.Array                                   # shape: (num_population,) 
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

    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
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
        done = jnp.any(jnp.logical_or(terminated["population"], truncated["population"])

        # observe next_state based on 2 scenario + done condition
        # jax.lax.select(cond, A, B) → if cond True, then return A, else B.
        next_state = jax.tree_map(lambda x_reset, x_step: jax.lax.select(done, x_reset, x_step), state_reset, state_step)

        # select observation based on done condition
        obs = jax.lax.cond(done, lambda: obs_reset, lambda: obs_step)

        # Add last observation
        info["terminal_observation"] = obs_step

        return TimeStep(obs, reward, terminated, truncated, info), next_state

    # Usually used 
    def step_env(self, key: chex.PRNGKey, state: EnvState, action: Union[int, float, chex.Array]) -> Tuple[TimeStep, EnvState]:
        raise NotImplementedError


    def __check_init__(self):
        """
        To check validity of initialized parameters     
        """"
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
    craft_num_resources_required: int = 2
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
    tax_bracket_cutoffs_default = np.array([0, 60, 250, 500, 5000, np.inf]) 
    tax_bracket_cutoffs: np.ndarray = eqx.field(converter=np.asarray, default_factory = lambda: tax_bracket_cutoffs_default)
    
    # Utility factor (diminishing return)
    isoelastic_eta : float = 0.27
    
    # Rarely used
    create_info: bool = False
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
        return 2 * len(self.possible_trade_price)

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
        key, subkey = jax.random.PRNGKey(self.seed)

        if self.init_gather_skills is None:
            # Use normal distribution with mean = 0, variance=1, then add 1 to it
            # So eventually we'll get distrbution with mean = 1
            # Then clip if the value exceed the max skill level to the value of max
            init_gather_skills = jax.random.normal(key, shape=(self.num_population, self.num_resources)) + 1
            init_gather_skills = jnp.clip(init_craft_skills, 0, self.max_skill_level)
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
    def step_env(self, key: chex.PRNGKey, state: EnvState, action: Union[int, float, chex.Array]) -> Tuple[TimeStep, EnvState]:
        pass

    @eqx.filter_jit
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, EnvState]:
        pass

    