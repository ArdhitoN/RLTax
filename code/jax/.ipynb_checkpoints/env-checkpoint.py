import jax 
import jax.numpy as jnp
import chex
from typing import Tuple, Union, NamedTuple
import equinox as eqx
import numpy as np
import time

@chex.dataclass(frozen=True)
class EnvState:
    time: int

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

    # Normally used 
    def step_env(self, key: chex.PRNGKey, state: EnvState, action: Union[int, float, chex.Array]) -> Tuple[TimeStep, EnvState]:
        raise NotImplementedError


    def __check_init__(self):
        """
        To check validity of initialized parameters     
        """"
        pass



    
    
