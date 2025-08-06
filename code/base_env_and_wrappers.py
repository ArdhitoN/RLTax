import numpy as np
from dataclasses import dataclass
from typing import Tuple, Union, Dict, NamedTuple

@dataclass(frozen=True)
class EnvState:
    time: int

class TimeStep(NamedTuple):
    observation: Dict[str, np.ndarray]
    reward: Union[float, np.ndarray, Dict[str, np.ndarray]]
    done: Dict[str, Union[bool, np.ndarray]]
    discount: Union[float, np.ndarray]
    info: Dict

class BaseEnv:
    def step(self, state: EnvState, action: Dict[str, np.ndarray]) -> Tuple[TimeStep, EnvState]:
        """Performs step transitions in the environment."""
        (obs_step, reward, terminated, truncated, info), state_step = self.step_env(state, action)
        done = truncated["government"]  # Episode ends when truncated (same for all agents)

        if done:
            obs, state = self.reset_env()
        else:
            obs = obs_step
            state = state_step

        info["terminal_observation"] = obs_step
        return TimeStep(obs, reward, terminated, truncated, info), state

    def reset(self) -> Tuple[Dict[str, np.ndarray], EnvState]:
        """Performs resetting of environment."""
        obs, state = self.reset_env()
        return obs, state

    def reset_env(self) -> Tuple[Dict[str, np.ndarray], EnvState]:
        """Environment-specific reset transition."""
        raise NotImplementedError

    def step_env(self, state: EnvState, action: Dict[str, np.ndarray]) -> Tuple[TimeStep, EnvState]:
        """Environment-specific step transition."""
        raise NotImplementedError

class EnvWrapper:
    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

@dataclass(frozen=True)
class LogEnvState:
    env_state: EnvState
    episode_returns: np.ndarray
    returned_episode_returns: np.ndarray
    timestep: int

class LogWrapper(EnvWrapper):
    def reset(self) -> Tuple[Dict[str, np.ndarray], LogEnvState]:
        obs, env_state = self._env.reset()
        num_agents = self._env.num_agents
        state = LogEnvState(
            env_state=env_state,
            episode_returns=np.zeros(num_agents),
            returned_episode_returns=np.zeros(num_agents),
            timestep=0,
        )
        return obs, state

    def step(self, state: LogEnvState, action: Dict[str, np.ndarray]) -> Tuple[TimeStep, LogEnvState]:
        (obs, reward, terminated, truncated, info), env_state = self._env.step(state.env_state, action)
        # Handle reward as a dict
        ep_rewards_pop = reward["population"]
        ep_rewards_gov = np.array([reward["government"]])
        ep_rewards = np.concatenate([ep_rewards_pop, ep_rewards_gov])
        done = np.any(np.logical_or(terminated["population"], truncated["population"]))

        new_episode_return = state.episode_returns + ep_rewards
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done) + new_episode_return * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode"] = done
        info["timestep"] = state.timestep
        return TimeStep(obs, reward, terminated, truncated, info), state