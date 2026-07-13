import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.

        stats = []

        # No gradient calculation during forward pass
        with torch.no_grad():
            # Visit every layer
            for layer in model.children():

                # Forward pass through one layer
                x = layer(x)

                # Process only Linear layers
                if isinstance(layer, nn.Linear):
                    mean_value = x.mean().item()
                    mean_value = round(mean_value, 4)
                    std_value = x.std().item()
                    std_value = round(std_value, 4)

                    if x.dim() >= 2: 
                        dead = (x <= 0).all(dim=0)
                        dead = dead.float()
                        dead_fraction = dead.mean().item()
                    else:
                        dead = (x <= 0).float()
                        dead_fraction = dead.mean().item()
                    
                    dead_fraction = round(dead_fraction, 4)

                    layer_stats = {
                        "mean": mean_value,
                        "std": std_value,
                        "dead_fraction": dead_fraction
                    }

                    stats.append(layer_stats)
        return stats

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        
        # Remove previous gradients
        model.zero_grad()

        # Forward pass
        output = model(x)

        # Loss
        loss_function = nn.MSELoss()

        loss = loss_function(output, y)

        # Backpropagation
        loss.backward()

        stats = []

        for layer in model.children():
            if isinstance(layer, nn.Linear):

                grad = layer.weight.grad

                mean_value = round(grad.mean().item(), 4)

                std_value = round(grad.std().item(), 4)

                norm_value = round(torch.norm(grad).item(), 4) # L2 norm of the gradient.

                layer_stats = {
                    "mean": mean_value,
                    "std": std_value,
                    "norm": norm_value
                }

                stats.append(layer_stats)
        return stats




    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        # Check dead neurons
        for s in activation_stats:

            if s["dead_fraction"] > 0.5:
                return "dead_neurons"

        # Check exploding gradients
        for s in gradient_stats:

            if s["norm"] > 1000:
                return "exploding_gradients"

        # Check vanishing gradients
        if len(gradient_stats) > 0:

            if gradient_stats[-1]["norm"] < 1e-5:
                return "vanishing_gradients"

        # Check activation statistics
        for s in activation_stats:

            if s["std"] < 0.1:
                return "vanishing_gradients"

            if s["std"] > 10.0:
                return "exploding_gradients"

        return "healthy"
