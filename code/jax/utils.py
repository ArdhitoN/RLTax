import chex
import jax.numpy as jnp
import jax
import numpy as np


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

