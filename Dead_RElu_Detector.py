import torch
import torch.nn as nn
from typing import List


class Solution:

    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        # Forward pass through the model.
        # After each ReLU layer, compute the fraction of neurons that are dead.
        # A neuron is dead if it outputs 0 for ALL samples in the batch.
        # Return a list of dead fractions (one per ReLU layer), rounded to 4 decimals.
        dead_fractions = []

        with torch.no_grad():
            for layer in model.children():
                x = layer(x)
                if isinstance(layer, nn.ReLU):
                    # A neuron is dead if it outputs 0 for ALL samples in the batch
                    dead = (x == 0)

                    # Check column-wise
                    dead = dead.all(dim=0)

                    # Convert True/False to 1/0
                    dead = dead.float()

                    # Percentage of dead neurons
                    dead_fraction = dead.mean().item()

                    dead_fraction = round(dead_fraction, 4)

                    dead_fractions.append(dead_fraction)
        return dead_fractions


    def suggest_fix(self, dead_fractions: List[float]) -> str:
        # Given dead fractions per ReLU layer, suggest a fix.
        # Check in this order:
        # 1. 'use_leaky_relu' if any layer has dead fraction > 0.5
        # 2. 'reinitialize' if the first layer has dead fraction > 0.3
        # 3. 'reduce_learning_rate' if dead fraction strictly increases
        #    with depth AND the last layer's fraction > 0.1
        # 4. 'healthy' if max dead fraction < 0.1
        # 5. 'healthy' otherwise

        # No ReLU layers
        if len(dead_fractions) == 0:

            return "healthy"

        #Find largest dead_fraction
        max_fraction = max(dead_fractions)

        #Too many dead neurons
        if max_fraction > 0.5:

            return "use_leaky_relu"
        
        # First layer has many dead neurons
        if dead_fractions[0] > 0.3:

            return "reinitialize"
        
        # Check whether dead neurons increase with depth
        if len(dead_fractions) >= 2:
            increasing = True
            for i in range(len(dead_fractions) - 1):
                if dead_fractions[i] >= dead_fractions[i + 1]:

                    increasing = False

                    break
            if increasing and dead_fractions[-1] > 0.1:

                return "reduce_learning_rate"
        
        # Network is healthy
        if max_fraction < 0.1:

            return "healthy"

        return "healthy"
