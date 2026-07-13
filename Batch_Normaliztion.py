import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(
        self,
        x: List[List[float]],
        gamma: List[float],
        beta: List[float],
        running_mean: List[float],
        running_var: List[float],
        momentum: float,
        eps: float,
        training: bool,
    ) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)

        running_mean = np.array(running_mean, dtype=np.float64)
        running_var = np.array(running_var, dtype=np.float64)

        if training:
            # Mean of each feature (column)
            batch_mean = np.mean(x, axis=0)

            # Variance of each feature
            batch_var = np.var(x, axis=0)

            # Normalize
            x_hat = (x - batch_mean) / np.sqrt(batch_var + eps)

            # Update running mean
            running_mean = (1 - momentum) * running_mean + momentum * batch_mean

            # Update running variance
            running_var = (1 - momentum) * running_var + momentum * batch_var
        else:
            # Use stored statistics during testing
            x_hat = (x - running_mean) / np.sqrt(running_var + eps)
        
        out = x_hat * gamma + beta
        out = np.round(out, decimals=4)
        running_mean = np.round(running_mean, decimals=4)
        running_var = np.round(running_var, decimals=4)

        return (
            out.tolist(),
            running_mean.tolist(),
            running_var.tolist()
        )
