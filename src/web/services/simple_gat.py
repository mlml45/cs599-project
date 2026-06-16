"""Lightweight GAT layers implemented with pure PyTorch.

This keeps the project self-contained on CPU-only environments where
`torch_geometric` is unavailable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_softmax(logits: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    heads = logits.size(1)
    expanded_index = index.unsqueeze(-1).expand(-1, heads)

    max_per_node = torch.full(
        (num_nodes, heads), float("-inf"), device=logits.device, dtype=logits.dtype
    )
    max_per_node.scatter_reduce_(0, expanded_index, logits, reduce="amax", include_self=True)

    shifted = logits - max_per_node[index]
    exp = torch.exp(shifted)

    denom = torch.zeros((num_nodes, heads), device=logits.device, dtype=logits.dtype)
    denom.index_add_(0, index, exp)
    return exp / (denom[index] + 1e-12)


class EdgeAwareGATLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        edge_dim: int = 1,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.dropout = dropout
        self.negative_slope = negative_slope

        self.lin = nn.Linear(in_channels, out_channels * heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_edge = nn.Parameter(torch.empty(1, heads, out_channels))
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(heads * out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.xavier_uniform_(self.att_edge)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        num_nodes = x.size(0)
        src, dst = edge_index

        h = self.lin(x).view(num_nodes, self.heads, self.out_channels)
        h_src = h[src]
        h_dst = h[dst]

        logits = (h_src * self.att_src).sum(dim=-1) + (h_dst * self.att_dst).sum(dim=-1)
        if edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            edge_h = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            logits = logits + (edge_h * self.att_edge).sum(dim=-1)

        logits = F.leaky_relu(logits, negative_slope=self.negative_slope)
        alpha = _segment_softmax(logits, dst, num_nodes)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        messages = h_src * alpha.unsqueeze(-1)
        out = torch.zeros_like(h)
        out.index_add_(0, dst, messages)
        out = out.reshape(num_nodes, self.heads * self.out_channels)
        out = out + self.bias
        if return_attention:
            return out, alpha
        return out


class PretrainedGAT(nn.Module):
    def __init__(self, in_channels: int = 19, hidden: int = 64,
                 heads1: int = 4, heads2: int = 2, dropout: float = 0.3):
        super().__init__()
        self.conv1 = EdgeAwareGATLayer(in_channels, hidden, heads=heads1, edge_dim=1, dropout=dropout)
        self.conv2 = EdgeAwareGATLayer(hidden * heads1, hidden // 2, heads=heads2, edge_dim=1, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear((hidden // 2) * heads2 + in_channels, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.conv1(x, edge_index, edge_attr))
        h = F.elu(self.conv2(h, edge_index, edge_attr))
        h = self.dropout(h)
        h = torch.cat([h, x], dim=-1)
        return self.readout(h).squeeze(-1)

    def forward_with_explanations(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h1_raw, alpha1 = self.conv1(x, edge_index, edge_attr, return_attention=True)
        h1 = F.elu(h1_raw)
        h2_raw, alpha2 = self.conv2(h1, edge_index, edge_attr, return_attention=True)
        h2 = F.elu(h2_raw)
        h2 = self.dropout(h2)
        combined = torch.cat([h2, x], dim=-1)
        scores = self.readout(combined).squeeze(-1)

        readout_weight = self.readout.weight.squeeze(0)
        hidden_dim = h2.size(1)
        hidden_weight = readout_weight[:hidden_dim]
        feature_weight = readout_weight[hidden_dim:]

        graph_signal = (h2 * hidden_weight.unsqueeze(0)).sum(dim=-1)
        feature_signal = (x * feature_weight.unsqueeze(0)).sum(dim=-1)

        return {
            "scores": scores,
            "graph_embedding": h2,
            "combined": combined,
            "graph_signal": graph_signal,
            "feature_signal": feature_signal,
            "feature_weight": feature_weight,
            "layer1_attention": alpha1,
            "layer2_attention": alpha2,
        }
