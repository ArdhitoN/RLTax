import jax
import jax.numpy as jnp
from jax import random

class EconomicEnv:
    """AI Economist simulation environment with agents and a social planner, implemented in JAX."""

    def __init__(self, num_agents=4, grid_size=(25, 25), tax_period=100, seed=42):
        """Initialize the environment with a grid, agents, market, and tax system."""
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.tax_period = tax_period
        self.rng_key = random.PRNGKey(seed)

        # Grid constants
        self.EMPTY, self.WATER, self.STONE, self.WOOD, self.HOUSE, self.AGENT = 0, 1, 2, 3, 4, 5

        # Initial state
        self.state = self.reset()

    @property
    def timestep(self):
        return self.state['timestep']
        
    def _setup_grid(self, rng_key):
        """Set up the grid with water barriers and resource regeneration cells."""
        grid = jnp.zeros(self.grid_size, dtype=jnp.int32)
        is_stone_regen = jnp.zeros(self.grid_size, dtype=jnp.bool_)
        is_wood_regen = jnp.zeros(self.grid_size, dtype=jnp.bool_)

        mid = self.grid_size[0] // 2
        # Water barriers
        grid = grid.at[mid, :].set(self.WATER)
        grid = grid.at[:, mid].set(self.WATER)
        # Passages
        grid = grid.at[mid, mid // 2].set(self.EMPTY)
        grid = grid.at[mid, mid + mid // 2].set(self.EMPTY)
        grid = grid.at[mid // 2, mid].set(self.EMPTY)
        grid = grid.at[mid + mid // 2, mid].set(self.EMPTY)

        # Define quadrants and their resources
        quadrants = [
            ((0, mid), (0, mid), ['stone', 'wood']),  # Top-left: both
            ((0, mid), (mid + 1, self.grid_size[1]), ['stone']),  # Top-right: stone
            ((mid + 1, self.grid_size[0]), (0, mid), ['wood']),  # Bottom-left: wood
            ((mid + 1, self.grid_size[0]), (mid + 1, self.grid_size[1]), [])  # Bottom-right: none
        ]

        for (i_start, i_end), (j_start, j_end), resources in quadrants:
            mask = (grid[i_start:i_end, j_start:j_end] == self.EMPTY)
            coords = jnp.where(mask)
            coords = jnp.stack([coords[0] + i_start, coords[1] + j_start], axis=1)
            if coords.shape[0] > 0:
                rng_key, subkey = random.split(rng_key)
                if 'stone' in resources:
                    selected = random.choice(subkey, coords.shape[0], shape=(min(10, coords.shape[0]),), replace=False)
                    is_stone_regen = is_stone_regen.at[coords[selected, 0], coords[selected, 1]].set(True)
                rng_key, subkey = random.split(rng_key)
                if 'wood' in resources:
                    selected = random.choice(subkey, coords.shape[0], shape=(min(10, coords.shape[0]),), replace=False)
                    is_wood_regen = is_wood_regen.at[coords[selected, 0], coords[selected, 1]].set(True)

        return grid, is_stone_regen, is_wood_regen, rng_key

    def _init_agents(self, rng_key, grid):
        """Initialize agents with random positions and attributes."""
        agents = []
        occupied = []
        build_skills = jnp.array([10, 15, 20, 25], dtype=jnp.float32)

        for i in range(self.num_agents):
            while True:
                rng_key, subkey = random.split(rng_key)
                pos = random.randint(subkey, (2,), 0, jnp.array(self.grid_size))
                pos_tuple = (pos[0].item(), pos[1].item())
                if (grid[pos[0], pos[1]] == self.EMPTY and
                    pos_tuple not in occupied):
                    occupied.append(pos_tuple)
                    break
            agents.append({
                'pos': pos,
                'inventory': {'stone': 0, 'wood': 0, 'coin': 0.0},
                'build_skill': build_skills[i],
                'labor': 0.0,
                'orders': [],
                'coin_start': 0.0,
                'prev_utility': 0.0
            })
        return agents, rng_key

    def _process_agent_action(self, agent_id, agent, action, grid, rng_key):
        """Process an agent's action: move, build, or trade."""
        new_orders = []
        if action == 0:  # NO-OP
            return agent, grid, new_orders, rng_key

        pos = agent['pos']
        if 1 <= action <= 4:  # Move (up, down, left, right)
            dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][action - 1]
            new_pos = (pos[0] + dx, pos[1] + dy)
            if (0 <= new_pos[0] < self.grid_size[0] and 0 <= new_pos[1] < self.grid_size[1] and
                grid[new_pos[0], new_pos[1]] not in [self.WATER, self.HOUSE]):
                agent['pos'] = jnp.array(new_pos)
                agent['labor'] += 0.21
                if grid[new_pos[0], new_pos[1]] in [self.STONE, self.WOOD]:
                    resource = 'stone' if grid[new_pos[0], new_pos[1]] == self.STONE else 'wood'
                    agent['inventory'][resource] += 1
                    grid = grid.at[new_pos[0], new_pos[1]].set(self.EMPTY)
                    agent['labor'] += 0.21
        elif action == 5:  # Build
            if (agent['inventory']['stone'] >= 1 and agent['inventory']['wood'] >= 1 and
                grid[pos[0], pos[1]] == self.EMPTY):
                grid = grid.at[pos[0], pos[1]].set(self.HOUSE)
                agent['inventory']['stone'] -= 1
                agent['inventory']['wood'] -= 1
                agent['inventory']['coin'] += agent['build_skill']
                agent['labor'] += 2.1
        elif 6 <= action <= 49:  # Trade
            trade_idx = action - 6
            trade_type = trade_idx // 11
            price = trade_idx % 11
            resource = 'stone' if trade_type in [0, 1] else 'wood'
            order_type = 'bid' if trade_type % 2 == 0 else 'ask'
            if ((order_type == 'bid' and agent['inventory']['coin'] >= price) or
                (order_type == 'ask' and agent['inventory'][resource] >= 1)):
                order = {'agent_id': agent_id, 'type': order_type, 'resource': resource,
                         'price': price, 'timestamp': self.state['timestep']}
                agent['orders'].append(order)  # Track the order in the agent’s list
                new_orders.append(order)
                agent['labor'] += 0.05

        return agent, grid, new_orders, rng_key

    def _update_market(self, market, new_orders, agents, timestep):
        """Update the market by matching and executing trades."""
        # Remove expired orders
        for resource in ['stone', 'wood']:
            for key in ['bids', 'asks']:
                market[resource][key] = [o for o in market[resource][key]
                                        if timestep - o['timestamp'] <= 50]

        # Process new orders
        rng_key, subkey = random.split(self.rng_key)
        indices = random.permutation(subkey, len(new_orders))
        for idx in indices:
            order = new_orders[idx]
            resource = order['resource']
            if order['type'] == 'bid':
                asks = sorted(market[resource]['asks'], key=lambda x: (x['price'], x['timestamp']))
                for ask in asks[:]:
                    if ask['price'] <= order['price']:
                        trade_price = ask['price'] if ask['timestamp'] < order['timestamp'] else order['price']
                        buyer = agents[order['agent_id']]  # Use the preset agent_id
                        seller = agents[ask['agent_id']]
                        buyer['inventory']['coin'] -= trade_price
                        buyer['inventory'][resource] += 1
                        seller['inventory']['coin'] += trade_price
                        seller['inventory'][resource] -= 1
                        market[resource]['asks'].remove(ask)
                        break
                else:
                    market[resource]['bids'].append(order)
            else:  # 'ask'
                bids = sorted(market[resource]['bids'], key=lambda x: (-x['price'], x['timestamp']))
                for bid in bids[:]:
                    if bid['price'] >= order['price']:
                        trade_price = bid['price'] if bid['timestamp'] < order['timestamp'] else order['price']
                        buyer = agents[bid['agent_id']]
                        seller = agents[order['agent_id']]  # Use the preset agent_id
                        buyer['inventory']['coin'] -= trade_price
                        buyer['inventory'][resource] += 1
                        seller['inventory']['coin'] += trade_price
                        seller['inventory'][resource] -= 1
                        market[resource]['bids'].remove(bid)
                        break
                else:
                    market[resource]['asks'].append(order)
        return market, agents

    def _respawn_resources(self, grid, is_stone_regen, is_wood_regen, rng_key):
        """Respawn resources on regeneration cells with probability 0.01."""
        for resource, mask, value in [('stone', is_stone_regen, self.STONE),
                                      ('wood', is_wood_regen, self.WOOD)]:
            regen_cells = jnp.where(mask & (grid == self.EMPTY))
            if regen_cells[0].size > 0:
                rng_key, subkey = random.split(rng_key)
                spawn = random.uniform(subkey, (regen_cells[0].size,)) < 0.01
                grid = grid.at[regen_cells[0][spawn], regen_cells[1][spawn]].set(value)
        return grid, rng_key

    def _apply_taxes_and_redistribution(self, agents, tax_rates):
        """Apply taxes and redistribute wealth at the end of a tax period."""
        incomes = jnp.array([jnp.maximum(0, a['inventory']['coin'] - a['coin_start']) for a in agents])
        taxes = jnp.array([self._compute_tax(income, tax_rates) for income in incomes])
        total_tax = taxes.sum()
        redistribution = total_tax / self.num_agents
        for i, agent in enumerate(agents):
            agent['inventory']['coin'] += -taxes[i] + redistribution
            agent['coin_start'] = agent['inventory']['coin']
        return agents, incomes

    def _compute_tax(self, income, tax_rates):
        """Compute tax for a given income based on tax brackets and rates."""
        brackets = jnp.array([0, 9, 39, 84, 160, 204, 510, jnp.inf])
        tax = 0.0
        for i in range(len(brackets) - 1):
            low, high = brackets[i], brackets[i + 1]
            if income > low:
                taxable = jnp.minimum(income, high) - low
                tax += tax_rates[i] * taxable
            if income <= high:
                break
        return tax

    def _get_agent_obs(self, agent_id, agents, grid, market, tax_rates, timestep, prev_sorted_incomes):
        """Generate observation for an agent."""
        agent = agents[agent_id]
        x, y = agent['pos']
        half = 5
        spatial = jnp.full((11, 11), -1, dtype=jnp.int32)
        i_start, i_end = max(0, x - half), min(self.grid_size[0], x + half + 1)
        j_start, j_end = max(0, y - half), min(self.grid_size[1], y + half + 1)
        spatial = spatial.at[i_start - (x - half):11 - (x + half + 1 - i_end),
                             j_start - (y - half):11 - (y + half + 1 - j_end)].set(
            grid[i_start:i_end, j_start:j_end])
        for a in agents:
            if (a['pos'][0] >= i_start and a['pos'][0] < i_end and
                a['pos'][1] >= j_start and a['pos'][1] < j_end):
                spatial = spatial.at[a['pos'][0] - (x - half), a['pos'][1] - (y - half)].set(self.AGENT)

        inventory = agent['inventory'].copy()
        market_obs = self._get_market_obs(agent_id, market, agents)
        income = jnp.maximum(0, agent['inventory']['coin'] - agent['coin_start'])
        bracket_idx = jnp.searchsorted(jnp.array([0, 9, 39, 84, 160, 204, 510]), income, side='right')
        marginal_rate = tax_rates[bracket_idx - 1] if bracket_idx > 0 else 0
        tax_info = {
            'current_tax_rates': tax_rates.tolist(),
            'time_in_period': timestep % self.tax_period,
            'prev_incomes': prev_sorted_incomes.tolist(),
            'marginal_rate': marginal_rate
        }
        return {'spatial': spatial, 'inventory': inventory, 'build_skill': agent['build_skill'],
                'market': market_obs, 'tax_info': tax_info}

    def _get_market_obs(self, agent_id, market, agents):
        """Get market observation for an agent."""
        market_obs = {}
        for resource in ['stone', 'wood']:
            own_bids = [0] * 11
            own_asks = [0] * 11
            others_bids = [0] * 11
            others_asks = [0] * 11
            for bid in market[resource]['bids']:
                if bid['agent_id'] == agent_id:
                    own_bids[bid['price']] += 1
                else:
                    others_bids[bid['price']] += 1
            for ask in market[resource]['asks']:
                if ask['agent_id'] == agent_id:
                    own_asks[ask['price']] += 1
                else:
                    others_asks[ask['price']] += 1
            market_obs[resource] = {'own_bids': own_bids, 'own_asks': own_asks,
                                   'others_bids': others_bids, 'others_asks': others_asks}
        return market_obs

    def _get_planner_obs(self, agents, market, tax_rates, timestep, prev_incomes):
        """Generate observation for the planner."""
        inventories = [a['inventory'].copy() for a in agents]
        market_copy = {r: {'bids': [o.copy() for o in market[r]['bids']],
                          'asks': [o.copy() for o in market[r]['asks']]} for r in ['stone', 'wood']}
        tax_info = {
            'current_tax_rates': tax_rates.tolist(),
            'time_in_period': timestep % self.tax_period,
            'prev_incomes': prev_incomes.tolist()
        }
        return {'inventories': inventories, 'market': market_copy, 'tax_info': tax_info}

    def _compute_agent_reward(self, agent):
        """Compute reward as the change in utility for an agent."""
        eta = 0.23
        C_t = jnp.maximum(0, agent['inventory']['coin'])
        L_t = agent['labor']
        u_t = (C_t ** (1 - eta) - 1) / (1 - eta) - L_t
        reward = u_t - agent['prev_utility']
        agent['prev_utility'] = u_t
        return agent, reward

    def _compute_planner_reward(self, agents, prev_swf):
        """Compute planner reward as change in social welfare (equality * productivity)."""
        C_t = jnp.array([jnp.maximum(0, a['inventory']['coin']) for a in agents])
        prod = C_t.sum()
        sorted_C = jnp.sort(C_t)
        n = self.num_agents
        gini = (jnp.abs(sorted_C[:, None] - sorted_C[None, :]).sum() / (n * prod)) if prod > 0 else 0
        eq = 1 - gini
        swf_t = eq * prod
        reward = swf_t - prev_swf
        return reward, swf_t

    def _apply_planner_action(self, planner_action):
        planner_action = jnp.array(planner_action, dtype=jnp.float32)
        return jnp.minimum(jnp.maximum(0, planner_action), 20) * 0.05

    def step(self, agent_actions, planner_action=None):
        """Advance the simulation by one timestep."""
        state = self.state
        rng_key = self.rng_key
        agents = state['agents']
        grid = state['grid']
        market = state['market']
        tax_rates = state['tax_rates']
        timestep = state['timestep']
        prev_swf = state['prev_swf']
        prev_incomes = state['prev_incomes']
        prev_sorted_incomes = state['prev_sorted_incomes']

        if timestep % self.tax_period == 0 and planner_action is not None:
            tax_rates = self._apply_planner_action(planner_action)

        new_orders = []
        for i, action in enumerate(agent_actions):
            agent, grid, orders, rng_key = self._process_agent_action(i, agents[i], action, grid, rng_key)
            agents[i] = agent
            new_orders.extend(orders)

        market, agents = self._update_market(market, new_orders, agents, timestep)
        grid, rng_key = self._respawn_resources(grid, state['is_stone_regen'], state['is_wood_regen'], rng_key)
        if timestep % self.tax_period == self.tax_period - 1:
            agents, prev_incomes = self._apply_taxes_and_redistribution(agents, tax_rates)
            prev_sorted_incomes = jnp.sort(prev_incomes)

        agent_obs = [self._get_agent_obs(i, agents, grid, market, tax_rates, timestep, prev_sorted_incomes)
                     for i in range(self.num_agents)]
        planner_obs = self._get_planner_obs(agents, market, tax_rates, timestep, prev_incomes)
        agents_rewards = []
        for i in range(self.num_agents):
            agents[i], reward = self._compute_agent_reward(agents[i])
            agents_rewards.append(reward)
        planner_reward, prev_swf = self._compute_planner_reward(agents, prev_swf)

        timestep += 1
        done = timestep >= 1000

        self.state = {
            'timestep': timestep,
            'prev_swf': prev_swf,
            'grid': grid,
            'is_stone_regen': state['is_stone_regen'],
            'is_wood_regen': state['is_wood_regen'],
            'agents': agents,
            'market': market,
            'tax_rates': tax_rates,
            'prev_incomes': prev_incomes,
            'prev_sorted_incomes': prev_sorted_incomes
        }
        self.rng_key = rng_key

        return agent_obs, planner_obs, agents_rewards, planner_reward, done

    def reset(self):
        """Reset the environment to initial state."""
        grid, is_stone_regen, is_wood_regen, rng_key = self._setup_grid(self.rng_key)
        agents, rng_key = self._init_agents(rng_key, grid)
        self.rng_key = rng_key
        state = {
            'timestep': 0,
            'prev_swf': 0.0,
            'grid': grid,
            'is_stone_regen': is_stone_regen,
            'is_wood_regen': is_wood_regen,
            'agents': agents,
            'market': {'stone': {'bids': [], 'asks': []}, 'wood': {'bids': [], 'asks': []}},
            'tax_rates': jnp.zeros(7),
            'prev_incomes': jnp.zeros(self.num_agents),
            'prev_sorted_incomes': jnp.zeros(self.num_agents)
        }
        self.state = state
    
        # Compute initial observations
        agent_obs = [self._get_agent_obs(i, state['agents'], state['grid'], state['market'], 
                                         state['tax_rates'], state['timestep'], state['prev_sorted_incomes'])
                     for i in range(self.num_agents)]
        planner_obs = self._get_planner_obs(state['agents'], state['market'], state['tax_rates'], 
                                            state['timestep'], state['prev_incomes'])
    
        return agent_obs, planner_obs

    def get_metrics(self):
        """Compute and return metrics for logging."""
        state = self.state
        C_t = jnp.array([jnp.maximum(0, a['inventory']['coin']) for a in state['agents']])
        prod = C_t.sum()
        sorted_C = jnp.sort(C_t)
        n = self.num_agents
        gini = (jnp.abs(sorted_C[:, None] - sorted_C[None, :]).sum() / (n * prod)) if prod > 0 else 0
        equality = 1 - gini
        social_welfare = equality * prod
        utilities = [a['prev_utility'] for a in state['agents']]
        coins = [a['inventory']['coin'] for a in state['agents']]
        labors = [a['labor'] for a in state['agents']]
        build_skills = [a['build_skill'] for a in state['agents']]
        tax_rates = state['tax_rates'].tolist()
        incomes = [jnp.maximum(0, a['inventory']['coin'] - a['coin_start']) for a in state['agents']]
        total_trades = sum(len(m['bids']) + len(m['asks']) for m in state['market'].values())
        return {
            'utilities': utilities,
            'coins': coins,
            'labors': labors,
            'build_skills': build_skills,
            'tax_rates': tax_rates,
            'equality': equality.item(),
            'productivity': prod.item(),
            'social_welfare': social_welfare.item(),
            'incomes': incomes,
            'total_trades': total_trades
        }

if __name__ == "__main__":
    env = EconomicEnv()
    state = env.reset()
    agent_actions = [0] * env.num_agents  # NO-OP for all agents
    planner_action = [0] * 7  # Zero tax rates
    obs, planner_obs, rewards, planner_reward, done = env.step(agent_actions, planner_action)
    print("Agent observations:", obs[3]['spatial'])
    print("Planner reward:", planner_reward)