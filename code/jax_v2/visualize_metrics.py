import wandb
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Initialize wandb API
api = wandb.Api()
project_name = "TaxRL"
group_name = "your_group_name_here"  # Replace with your wandb group name from args.wandb_group

# Fetch all runs in the group
runs = api.runs(f"{project_name}", {"group": group_name})
eval_runs = [run for run in runs if "eval" in run.tags]
train_runs = [run for run in runs if "eval" not in run.tags]

# Configuration
num_agents = 4
num_resources = 2  # Default from experiment.py

# --- Training Losses ---
loss_keys = ["total_loss", "actor_loss", "value_loss", "entropy"]
loss_data = {key: [] for key in loss_keys}

for run in train_runs:
    history = run.history(keys=loss_keys)
    for key in loss_keys:
        if key in history:
            loss_data[key].append(history[key].values)

# Assuming all runs have the same number of iterations
loss_arrays = {key: np.stack(data, axis=0) for key, data in loss_data.items() if data}
iterations = np.arange(loss_arrays["total_loss"].shape[1]) if loss_arrays else np.array([])

for key in loss_arrays:
    mean = np.nanmean(loss_arrays[key], axis=0)  # Use nanmean to handle NaNs
    std = np.nanstd(loss_arrays[key], axis=0)
    ci = 1.96 * std / np.sqrt(len(train_runs))  # 95% CI
    
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, mean, label=f"{key} Mean")
    plt.fill_between(iterations, mean - ci, mean + ci, alpha=0.2, label="95% CI")
    plt.title(f"{key.capitalize()} over Training Iterations")
    plt.xlabel("Iterations")
    plt.ylabel(key.capitalize())
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{key}_plot.png")
    plt.close()

# --- Evaluation Metrics ---
# Collect data from evaluation runs
equality_data = []
productivity_data = []
utility_data = []  # (runs, steps, num_agents)
coin_data = []     # (runs, steps, num_agents)
trade_price_data = []  # (runs, steps, num_resources)

for run in eval_runs:
    history = run.history()
    if "equality" in history:
        equality_data.append(history["equality"].values)
    if "productivity" in history:
        productivity_data.append(history["productivity"].values)
    
    # Agent utilities and coins
    utilities = np.stack(
        [history[f"population_utility/{i}"].values for i in range(num_agents)
         if f"population_utility/{i}" in history],
        axis=-1
    )
    coins = np.stack(
        [history[f"coin/{i}"].values for i in range(num_agents)
         if f"coin/{i}" in history],
        axis=-1
    )
    utility_data.append(utilities)
    coin_data.append(coins)
    
    # Trade prices
    trade_prices = np.stack(
        [history[f"trade_price_history/{i}"].values for i in range(num_resources)
         if f"trade_price_history/{i}" in history],
        axis=-1
    )
    trade_price_data.append(trade_prices)

# Stack data across all runs, handling potential empty lists
if equality_data:
    equality_data = np.stack(equality_data, axis=0)  # (n_runs, n_steps)
if productivity_data:
    productivity_data = np.stack(productivity_data, axis=0)
if utility_data:
    utility_data = np.stack(utility_data, axis=0)  # (n_runs, n_steps, num_agents)
if coin_data:
    coin_data = np.stack(coin_data, axis=0)
if trade_price_data:
    trade_price_data = np.stack(trade_price_data, axis=0)  # (n_runs, n_steps, num_resources)

n_runs = len(eval_runs)
n_steps = equality_data.shape[1] if equality_data else 0
steps = np.arange(n_steps) if n_steps > 0 else np.array([])

# Compute social welfare
social_welfare_data = equality_data * productivity_data if equality_data.size and productivity_data.size else np.array([])

# Helper function to plot scalar metrics
def plot_scalar_metric(data, title, filename, ylabel):
    if data.size == 0:
        print(f"No data for {title}, skipping plot.")
        return
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    ci = 1.96 * std / np.sqrt(n_runs)
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, mean, label="Mean")
    plt.fill_between(steps, mean - ci, mean + ci, alpha=0.2, label="95% CI")
    plt.title(title)
    plt.xlabel("Steps")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()

# Plot scalar metrics
plot_scalar_metric(equality_data, "Equality over Time", "equality_plot.png", "Equality (1 - Gini)")
plot_scalar_metric(productivity_data, "Productivity over Time", "productivity_plot.png", "Productivity")
plot_scalar_metric(social_welfare_data, "Social Welfare over Time", "social_welfare_plot.png", "Social Welfare")

# Plot agent-specific metrics
def plot_agent_metric(data, title, filename, ylabel):
    if data.size == 0:
        print(f"No data for {title}, skipping plot.")
        return
    plt.figure(figsize=(12, 8))
    for agent_id in range(num_agents):
        mean = np.nanmean(data[:, :, agent_id], axis=0)
        std = np.nanstd(data[:, :, agent_id], axis=0)
        ci = 1.96 * std / np.sqrt(n_runs)
        plt.plot(steps, mean, label=f"Agent {agent_id}")
        plt.fill_between(steps, mean - ci, mean + ci, alpha=0.2)
    plt.title(title)
    plt.xlabel("Steps")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()

plot_agent_metric(utility_data, "Agent Utilities over Time", "utilities_plot.png", "Utility")
plot_agent_metric(coin_data, "Agent Coins over Time", "coins_plot.png", "Coins")

# Plot trade (average over resources)
if trade_price_data.size:
    trade_avg = np.nanmean(trade_price_data, axis=-1)  # Average over resources
    plot_scalar_metric(trade_avg, "Average Trade Price over Time", "trade_plot.png", "Average Trade Price")
else:
    print("No trade price data, skipping plot.")

print("Plots saved: total_loss_plot.png, actor_loss_plot.png, value_loss_plot.png, entropy_plot.png, "
      "equality_plot.png, productivity_plot.png, social_welfare_plot.png, utilities_plot.png, "
      "coins_plot.png, trade_plot.png")