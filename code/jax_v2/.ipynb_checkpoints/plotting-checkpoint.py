import numpy as np
import matplotlib.pyplot as plt

def dicts_to_array(list_of_dicts):
    num_seeds = len(list_of_dicts)
    agent_ids = sorted(list_of_dicts[0].keys())
    num_agents = len(agent_ids)
    num_runs = list_of_dicts[0][agent_ids[0]].shape[0]
    arr = np.zeros((num_seeds, num_runs, num_agents), dtype=float)
    for i, d in enumerate(list_of_dicts):
        for j, aid in enumerate(agent_ids):
            arr[i, :, j] = np.array(d[aid])
    return arr, agent_ids

def plot_with_ci(data, xlabel, ylabel, title, legend_labels=None):
    print(f"Plotting {title} with shape: {data.shape}")
    mean = data.mean(axis=0)
    ci = 1.96 * data.std(axis=0) / np.sqrt(data.shape[0])
    x = np.arange(mean.shape[0])

    plt.figure()
    if mean.ndim == 1:
        plt.plot(x, mean, lw=2)
        plt.fill_between(x, mean - ci, mean + ci, alpha=0.3)
    else:
        for m in range(mean.shape[1]):
            label = legend_labels[m] if legend_labels else f"Series {m}"
            plt.plot(x, mean[:, m], lw=1.5, label=label)
            plt.fill_between(x, mean[:, m] - ci[:, m], mean[:, m] + ci[:, m], alpha=0.2)
        plt.legend()
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()

# ---- Main ----
try:
    # 1) Load your saved results
    metrics_list = np.load('metrics_list.npy', allow_pickle=True)
    eval_logs_list = np.load('eval_logs_list.npy', allow_pickle=True)
    print("Loaded metrics_list with length:", len(metrics_list))
    print("Loaded eval_logs_list with length:", len(eval_logs_list))

    print(metrics_list) # --> None
    print(eval_logs_list[0].keys())

    # 2) Equality
    equality_runs = np.stack([np.array(log['equality']) for log in eval_logs_list], axis=0)
    plot_with_ci(equality_runs, 'Episode', 'Equality', 'Equality over Episodes')

    # 3) Productivity
    prod_runs = np.stack([np.array(log['productivity']) for log in eval_logs_list], axis=0)
    plot_with_ci(prod_runs, 'Episode', 'Productivity', 'Productivity over Episodes')

    # 4) Agent Utilities

    # print(log['population_utility'] for log in eval_logs_list)
    # print(eval_logs_list.keys())
    
    # utils_dicts, agent_ids = dicts_to_array([log['population_utility'] for log in eval_logs_list])
    # plot_with_ci(utils_dicts, 'Episode', 'Utility', 'Agent Utilities', [f'Agent {i}' for i in agent_ids])

    # 5) Social Welfare = Equality * Productivity
    social_runs = equality_runs * prod_runs
    plot_with_ci(social_runs, 'Episode', 'Social Welfare', 'Social Welfare over Episodes')

    # 6) Coins per Agent
    # coins_dicts, _ = dicts_to_array([log['coin'] for log in eval_logs_list])
    # plot_with_ci(coins_dicts, 'Episode', 'Coins', 'Agent Coins over Episodes', [f'Agent {i}' for i in agent_ids])

    # 7) Trades per Episode
    trade_hist_runs = np.stack([np.array(log['trade_price_history']) for log in eval_logs_list], axis=0)
    trade_counts = (trade_hist_runs > 0).sum(axis=2)
    plot_with_ci(trade_counts, 'Episode', 'Number of Trades', 'Trades per Episode')

    # 8) PPO Total Loss over Iterations
    loss_info_runs = np.stack([m['loss_info'] for m in metrics_list], axis=0)
    total_loss = loss_info_runs[:, :, :, 0].mean(axis=2)
    plot_with_ci(total_loss, 'Iteration', 'Total Loss', 'PPO Total Loss over Iterations')

except Exception as e:
    print(f"Error occurred: {e}")
    raise