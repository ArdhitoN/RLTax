import torch
import torch.nn as nn
import numpy as np

class CustomLinear(nn.Linear):
    """Custom linear layer with optional orthogonal initialization."""
    def __init__(self, orth_init, orth_scale, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if orth_init:
            nn.init.orthogonal_(self.weight, gain=orth_scale)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

class ActorNetwork(nn.Module):
    """Actor network for discrete action spaces."""
    def __init__(self, in_shape, hidden_features: list, num_actions, orthogonal_init=True):
        super().__init__()
        layers = []
        layers.append(CustomLinear(orthogonal_init, np.sqrt(2), in_shape, hidden_features[0]))
        for i in range(len(hidden_features) - 1):
            layers.append(CustomLinear(orthogonal_init, np.sqrt(2), hidden_features[i], hidden_features[i + 1]))
        layers.append(CustomLinear(orthogonal_init, 0.01, hidden_features[-1], num_actions))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        if isinstance(x, dict):
            action_mask = x["action_mask"]
            x = x["observation"]
        else:
            action_mask = None
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        logits = self.layers[-1](x)
        if action_mask is not None:
            logit_mask = torch.ones_like(logits) * -1e8
            logits = logits + logit_mask * (1 - action_mask)
        return logits

class ActorNetworkMultiDiscrete(nn.Module):
    """Actor network for multi-discrete action spaces."""
    def __init__(self, in_shape, hidden_features, actions_nvec, orthogonal_init=True):
        super().__init__()
        layers = [CustomLinear(orthogonal_init, np.sqrt(2), in_shape, hidden_features[0])]
        for i in range(len(hidden_features) - 1):
            layers.append(CustomLinear(orthogonal_init, np.sqrt(2), hidden_features[i], hidden_features[i + 1]))
        self.layers = nn.ModuleList(layers)
        self.output_heads = nn.ModuleList([
            CustomLinear(orthogonal_init, np.sqrt(2), hidden_features[-1], action)
            for action in actions_nvec
        ])

    def forward(self, x):
        if isinstance(x, dict):
            action_mask = x["action_mask"]
            x = x["observation"]
        else:
            action_mask = None
        for layer in self.layers:
            x = torch.tanh(layer(x))
        logits = torch.stack([head(x) for head in self.output_heads], dim=1)
        if action_mask is not None:
            logit_mask = torch.ones_like(logits) * -1e8
            logits = logits + logit_mask * (1 - action_mask)
        return logits

class ValueNetwork(nn.Module):
    """Value (critic) network with a single output."""
    def __init__(self, in_shape, hidden_layers: list, orthogonal_init=True):
        super().__init__()
        layers = [CustomLinear(orthogonal_init, np.sqrt(2), in_shape, hidden_layers[0])]
        for i in range(len(hidden_layers) - 1):
            layers.append(CustomLinear(orthogonal_init, np.sqrt(2), hidden_layers[i], hidden_layers[i + 1]))
        layers.append(CustomLinear(orthogonal_init, 0.01, hidden_layers[-1], 1))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        if isinstance(x, dict):
            x = x["observation"]
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x).squeeze(-1)