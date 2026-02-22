"""
src/models/dmpnn.py
====================
Brain 1: Attention-Guided Directed Message Passing Neural Network (DMPNN)
Based on: ATLAS-DMPNN paper

Why DMPNN over standard GNN?
- Standard GNNs: treat all atoms equally
- DMPNN + Attention: focuses on functional groups (hydroxyl, benzene rings)
  that drive toxicity — mimicking how a chemist reads a molecule
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool
    from torch_geometric.utils import add_self_loops, degree
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("[WARNING] PyTorch Geometric not installed.")


# ─────────────────────────────────────────────
# ATTENTION MECHANISM
# ─────────────────────────────────────────────

class BondAttention(nn.Module):
    """
    Attention mechanism over bonds.
    Allows the model to 'focus' on chemically important bonds.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edge_features: [num_edges, hidden_dim]
        Returns:
            attention_weights: [num_edges, 1]
        """
        return torch.sigmoid(self.attention(edge_features))


# ─────────────────────────────────────────────
# DMPNN LAYER
# ─────────────────────────────────────────────

class DMPNNLayer(nn.Module if not TORCH_GEOMETRIC_AVAILABLE else MessagePassing):
    """
    Single layer of Directed Message Passing Neural Network.
    Messages are passed along directed bond edges (i→j distinct from j→i).
    """
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, dropout: float = 0.1):
        if TORCH_GEOMETRIC_AVAILABLE:
            super().__init__(aggr='add')
        else:
            super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # Message function: combines source atom + bond features
        self.message_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Update function: updates atom state from aggregated messages
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Attention over bonds
        self.bond_attention = BondAttention(hidden_dim)

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        """
        Args:
            x: Node features [N, node_dim]
            edge_index: Graph connectivity [2, E]
            edge_attr: Edge features [E, edge_dim]
        Returns:
            Updated node features [N, hidden_dim]
        """
        if TORCH_GEOMETRIC_AVAILABLE:
            return self.propagate(edge_index, x=x, edge_attr=edge_attr)
        else:
            # Fallback: simple aggregation without PyG
            return self._simple_forward(x, edge_index, edge_attr)

    def message(self, x_j, edge_attr):
        """Compute messages: source_atom + bond → message."""
        msg_input = torch.cat([x_j, edge_attr], dim=-1)
        messages = self.message_mlp(msg_input)
        attention = self.bond_attention(messages)
        return messages * attention  # Attention-weighted messages

    def update(self, aggr_out, x):
        """Update atom features: atom + aggregated_messages → new_atom."""
        update_input = torch.cat([x, aggr_out], dim=-1)
        return self.layer_norm(self.update_mlp(update_input))

    def _simple_forward(self, x, edge_index, edge_attr):
        """Simple fallback without PyG."""
        N = x.size(0)
        agg = torch.zeros(N, self.hidden_dim, device=x.device)
        src, dst = edge_index[0], edge_index[1]

        msg_input = torch.cat([x[src], edge_attr], dim=-1)
        messages = self.message_mlp(msg_input)
        attention = self.bond_attention(messages)
        weighted_msg = messages * attention

        agg.index_add_(0, dst, weighted_msg)
        update_input = torch.cat([x, agg], dim=-1)
        return self.layer_norm(self.update_mlp(update_input))


# ─────────────────────────────────────────────
# FULL DMPNN MODEL
# ─────────────────────────────────────────────

class AttentionDMPNN(nn.Module):
    """
    Full Attention-Guided DMPNN for molecular property prediction.
    
    Architecture:
      Input → Embedding → N×DMPNN Layers → Global Pool → MLP → Output
    """

    def __init__(
        self,
        node_dim: int = 150,      # Atom feature size
        edge_dim: int = 14,       # Bond feature size
        hidden_dim: int = 256,    # Hidden representation size
        num_layers: int = 4,      # Number of message passing steps
        output_dim: int = 1,      # Prediction targets
        dropout: float = 0.1,
        pooling: str = 'mean',    # 'mean' or 'sum'
    ):
        super().__init__()
        self.num_layers = num_layers
        self.pooling = pooling

        # Input projection
        self.node_embedding = nn.Linear(node_dim, hidden_dim)
        self.edge_embedding = nn.Linear(edge_dim, hidden_dim // 2)

        # DMPNN layers
        self.layers = nn.ModuleList([
            DMPNNLayer(
                node_dim=hidden_dim if i > 0 else hidden_dim,
                edge_dim=hidden_dim // 2,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            for i in range(num_layers)
        ])

        # Skip connections
        self.skip_projection = nn.Linear(hidden_dim, hidden_dim)

        # Readout MLP
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, data):
        """
        Args:
            data: PyG Data object with x, edge_index, edge_attr, batch
        Returns:
            graph_embedding: [batch_size, hidden_dim]  (for fusion)
            output: [batch_size, output_dim]           (for prediction)
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Project inputs
        x = F.relu(self.node_embedding(x))
        edge_attr = F.relu(self.edge_embedding(edge_attr))

        # Iterative message passing with skip connections
        for i, layer in enumerate(self.layers):
            x_new = layer(x, edge_index, edge_attr)
            if i > 0:  # Skip connection after first layer
                x = x + self.skip_projection(x_new)
            else:
                x = x_new

        # Global pooling (graph-level representation)
        if TORCH_GEOMETRIC_AVAILABLE:
            batch = data.batch if hasattr(data, 'batch') and data.batch is not None \
                   else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            if self.pooling == 'mean':
                graph_embedding = global_mean_pool(x, batch)
            else:
                graph_embedding = global_add_pool(x, batch)
        else:
            graph_embedding = x.mean(dim=0, keepdim=True)

        # Final prediction
        output = self.readout(graph_embedding)
        return graph_embedding, output

    def get_atom_attention_weights(self, data):
        """Extract per-atom attention weights for explainability."""
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = F.relu(self.node_embedding(x))
        edge_attr = F.relu(self.edge_embedding(edge_attr))

        attention_scores = []
        for layer in self.layers:
            if hasattr(layer, 'bond_attention'):
                # Get edge features at this layer
                src = edge_index[0]
                msg_input = torch.cat([x[src], edge_attr], dim=-1)
                messages = layer.message_mlp(msg_input)
                attn = layer.bond_attention(messages).squeeze(-1)
                attention_scores.append(attn.detach())
            x = layer(x, edge_index, edge_attr)

        return attention_scores  # One score per bond, per layer


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing AttentionDMPNN...")

    # Build a dummy molecule graph
    N, E = 10, 20  # 10 atoms, 20 directed edges
    data_mock = type('Data', (), {
        'x': torch.randn(N, 150),
        'edge_index': torch.randint(0, N, (2, E)),
        'edge_attr': torch.randn(E, 7),
        'batch': torch.zeros(N, dtype=torch.long),
    })()

    model = AttentionDMPNN(
        node_dim=150,
        edge_dim=7,
        hidden_dim=128,
        num_layers=3,
        output_dim=1,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    embedding, pred = model(data_mock)
    print(f"Graph embedding: {embedding.shape}")
    print(f"Prediction: {pred.shape}")
    print("✓ DMPNN test passed!")
