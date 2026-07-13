import torch
import torch.nn as nn
from torchtyping import TensorType

class SingleHeadAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)
        # Create three linear projections (Key, Query, Value) with bias=False
        # Instantiation order matters for reproducible weights: key, query, value
        
        # Generate Key vectors
        self.key_gen = nn.Linear(
            embedding_dim,
            attention_dim,
            bias=False
        )

        # Generate Query vectors
        self.query_gen = nn.Linear(
            embedding_dim,
            attention_dim,
            bias=False
        )

        # Generate Value vectors
        self.value_gen = nn.Linear(
            embedding_dim,
            attention_dim,
            bias=False
        )

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # 1. Project input through K, Q, V linear layers
        # 2. Compute attention scores: (Q @ K^T) / sqrt(attention_dim)
        # 3. Apply causal mask: use torch.tril(torch.ones(...)) to build lower-triangular matrix,
        #    then masked_fill positions where mask == 0 with float('-inf')
        # 4. Apply softmax(dim=2) to masked scores
        # 5. Return (scores @ V) rounded to 4 decimal places

        # ------------ Generate Q, K, V ------------

        k = self.key_gen(embedded)

        q = self.query_gen(embedded)

        v = self.value_gen(embedded)

        # ------------ Compute Attention Scores ------------

        k_transpose = torch.transpose(
            k,
            1,
            2
        )

        scores = q @ k_transpose
        attention_dim = k.shape[2]

        scores = scores / (attention_dim ** 0.5)

        # ------------ Create Causal Mask ------------

        context_length = k.shape[1]

        lower_triangle = torch.tril(
            torch.ones(
                context_length,
                context_length
            )
        )

        mask = (lower_triangle == 0)

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )
        # ------------ Softmax ------------

        scores = nn.functional.softmax(
            scores,
            dim=2
        )
        # ------------ Weighted Sum ------------

        output = scores @ v

        output = torch.round(
            output,
            decimals=4
        )

        return output
