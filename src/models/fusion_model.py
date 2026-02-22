"""
src/models/fusion_model.py
============================
Step 3: Multi-Granularity Fusion — MMFF-DDI
(Multi-Modal Feature Fusion for Drug-Drug Interaction)

How it works:
  1. Drug A + Drug B each processed by DMPNN (View B) + Transformer (View A)
  2. Sub-structures (motifs) extracted from each drug
  3. Cross-drug attention detects enzyme-level CLASHES
     e.g., Drug A inhibits CYP3A4 that Drug B needs → flagged as HIGH risk
  4. Fusion: Graph + Sequence embeddings combined → DDI risk prediction

Why explainable?
  The model can highlight WHICH motif in Drug A clashed with WHICH motif in Drug B
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
# MOTIF / SUBSTRUCTURE EXTRACTOR
# ─────────────────────────────────────────────

class MotifExtractor(nn.Module):
    """
    Extracts chemically meaningful substructures (motifs) from atom embeddings.
    
    Motifs represent functional groups like:
    - CYP450-inhibiting moieties (e.g., imidazole rings)
    - Reactive electrophiles (Michael acceptors)
    - Blood-Brain Barrier-crossing lipophilic groups
    """

    def __init__(self, node_dim: int, num_motifs: int = 16, motif_dim: int = 64):
        super().__init__()
        self.num_motifs = num_motifs

        # Soft assignment of atoms to motifs (learnable)
        self.motif_assignment = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, num_motifs),
            nn.Softmax(dim=-1),  # Each atom softly belongs to motifs
        )

        # Motif feature aggregation
        self.motif_projection = nn.Linear(node_dim, motif_dim)

    def forward(self, atom_embeddings: torch.Tensor, batch: torch.Tensor = None):
        """
        Args:
            atom_embeddings: Per-atom features [N, node_dim]
            batch: Batch indices [N] (which molecule each atom belongs to)
        Returns:
            motif_embeddings: [batch_size, num_motifs, motif_dim]
        """
        # Soft assignment: which motif does each atom contribute to?
        assignment = self.motif_assignment(atom_embeddings)  # [N, num_motifs]

        # Project atom embeddings to motif space
        atom_motif = self.motif_projection(atom_embeddings)  # [N, motif_dim]

        if batch is None:
            batch = torch.zeros(atom_embeddings.size(0), dtype=torch.long,
                               device=atom_embeddings.device)

        batch_size = batch.max().item() + 1
        motif_embeddings = torch.zeros(
            batch_size, self.num_motifs, atom_motif.size(-1),
            device=atom_embeddings.device
        )

        for mol_idx in range(batch_size):
            mask = (batch == mol_idx)
            mol_atoms = atom_motif[mask]          # [n_atoms, motif_dim]
            mol_assign = assignment[mask]          # [n_atoms, num_motifs]

            # Weighted aggregation: motif = sum(weight * atom_embedding)
            motif_embed = mol_assign.T @ mol_atoms  # [num_motifs, motif_dim]
            motif_embeddings[mol_idx] = motif_embed

        return motif_embeddings  # [batch_size, num_motifs, motif_dim]


# ─────────────────────────────────────────────
# CROSS-DRUG ATTENTION (DDI Core)
# ─────────────────────────────────────────────

class CrossDrugAttention(nn.Module):
    """
    Cross-attention between Drug A and Drug B motifs.
    
    Why: A dangerous DDI occurs when Sub-structure X in Drug A
    BLOCKS the liver enzyme (e.g., CYP3A4) that Drug B needs.
    Cross-attention learns to detect these pairwise clashes.
    
    Mechanism: Drug A's motifs attend to Drug B's motifs (and vice versa)
    """

    def __init__(self, motif_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.motif_dim = motif_dim
        self.num_heads = num_heads
        self.head_dim = motif_dim // num_heads

        # Q, K, V projections
        self.q_proj = nn.Linear(motif_dim, motif_dim)
        self.k_proj = nn.Linear(motif_dim, motif_dim)
        self.v_proj = nn.Linear(motif_dim, motif_dim)
        self.out_proj = nn.Linear(motif_dim, motif_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, drug_a: torch.Tensor, drug_b: torch.Tensor):
        """
        Args:
            drug_a: Drug A motifs [batch, num_motifs, motif_dim]
            drug_b: Drug B motifs [batch, num_motifs, motif_dim]
        Returns:
            interaction_a: Drug A features informed by Drug B [batch, num_motifs, motif_dim]
            interaction_b: Drug B features informed by Drug A [batch, num_motifs, motif_dim]
            attention_weights: [batch, num_heads, num_motifs_a, num_motifs_b]
        """
        B, M, D = drug_a.shape

        # Drug A queries Drug B (A attends to B to find clashes)
        Q = self.q_proj(drug_a).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(drug_b).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(drug_b).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        interaction_a = torch.matmul(attn_weights, V)
        interaction_a = interaction_a.transpose(1, 2).contiguous().view(B, M, D)
        interaction_a = self.out_proj(interaction_a)

        # Drug B queries Drug A (symmetric)
        Q2 = self.q_proj(drug_b).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        K2 = self.k_proj(drug_a).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        V2 = self.v_proj(drug_a).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores2 = torch.matmul(Q2, K2.transpose(-2, -1)) / self.scale
        attn_weights2 = F.softmax(attn_scores2, dim=-1)
        interaction_b = torch.matmul(attn_weights2, V2)
        interaction_b = interaction_b.transpose(1, 2).contiguous().view(B, M, D)
        interaction_b = self.out_proj(interaction_b)

        return interaction_a, interaction_b, attn_weights


# ─────────────────────────────────────────────
# MULTIMODAL FUSION LAYER
# ─────────────────────────────────────────────

class FusionLayer(nn.Module):
    """
    Fuses Graph embedding (DMPNN) + Sequence embedding (Transformer).
    
    Graph: captures LOCAL chemical structure (bond patterns)
    Sequence: captures GLOBAL chemical grammar (long-range dependencies)
    Fusion: FULL chemical intelligence
    """

    def __init__(self, graph_dim: int, seq_dim: int, fused_dim: int, dropout: float = 0.1):
        super().__init__()

        # Gated fusion: learn how much to trust each view
        self.graph_gate = nn.Sequential(
            nn.Linear(graph_dim + seq_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.seq_gate = nn.Sequential(
            nn.Linear(graph_dim + seq_dim, fused_dim),
            nn.Sigmoid(),
        )

        # Projection to fused space
        self.graph_proj = nn.Linear(graph_dim, fused_dim)
        self.seq_proj = nn.Linear(seq_dim, fused_dim)

        self.norm = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_emb: torch.Tensor, seq_emb: torch.Tensor):
        """
        Args:
            graph_emb: DMPNN output [batch, graph_dim]
            seq_emb: Transformer output [batch, seq_dim]
        Returns:
            fused: [batch, fused_dim]
        """
        combined = torch.cat([graph_emb, seq_emb], dim=-1)

        # Gated combination
        g_gate = self.graph_gate(combined)
        s_gate = self.seq_gate(combined)

        g_proj = self.graph_proj(graph_emb)
        s_proj = self.seq_proj(seq_emb)

        fused = g_gate * g_proj + s_gate * s_proj
        return self.norm(self.dropout(fused))


# ─────────────────────────────────────────────
# FULL DDI PREDICTION MODEL
# ─────────────────────────────────────────────

class MMFFDDIModel(nn.Module):
    """
    Multi-Modal Feature Fusion DDI (MMFF-DDI) Model
    
    Pipeline:
      (Drug A SMILES, Drug B SMILES)
        → Graph encoder (DMPNN) + Sequence encoder (Transformer) for each drug
        → Motif extraction
        → Cross-drug attention (detect enzyme clash)
        → Fusion: Graph ⊕ Sequence
        → DDI Risk classification: LOW / MEDIUM / HIGH
    """

    def __init__(
        self,
        graph_dim: int = 256,
        seq_dim: int = 256,
        fused_dim: int = 256,
        num_motifs: int = 16,
        motif_dim: int = 64,
        num_cross_heads: int = 4,
        num_classes: int = 3,   # LOW, MEDIUM, HIGH
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Motif extractors for each drug
        self.motif_extractor_a = MotifExtractor(graph_dim, num_motifs, motif_dim)
        self.motif_extractor_b = MotifExtractor(graph_dim, num_motifs, motif_dim)

        # Cross-drug attention
        self.cross_attention = CrossDrugAttention(motif_dim, num_cross_heads, dropout)

        # Sequence fusion
        self.fusion_a = FusionLayer(graph_dim, seq_dim, fused_dim, dropout)
        self.fusion_b = FusionLayer(graph_dim, seq_dim, fused_dim, dropout)

        # Interaction representation
        interaction_dim = fused_dim * 2 + num_motifs * motif_dim * 2
        self.interaction_mlp = nn.Sequential(
            nn.Linear(interaction_dim, fused_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, num_classes),
        )

    def forward(
        self,
        graph_emb_a: torch.Tensor,   # DMPNN embedding of Drug A
        graph_emb_b: torch.Tensor,   # DMPNN embedding of Drug B
        seq_emb_a: torch.Tensor,     # Transformer embedding of Drug A
        seq_emb_b: torch.Tensor,     # Transformer embedding of Drug B
        atom_emb_a: torch.Tensor = None,  # Per-atom embeddings for motif extraction
        atom_emb_b: torch.Tensor = None,
        batch_a: torch.Tensor = None,
        batch_b: torch.Tensor = None,
    ):
        """
        Returns:
            logits: [batch, num_classes] — DDI risk level
            explanation: dict with attention maps for explainability
        """
        # Fuse graph + sequence for each drug
        fused_a = self.fusion_a(graph_emb_a, seq_emb_a)  # [B, fused_dim]
        fused_b = self.fusion_b(graph_emb_b, seq_emb_b)  # [B, fused_dim]

        # Motif extraction (if atom embeddings available)
        if atom_emb_a is not None and atom_emb_b is not None:
            motifs_a = self.motif_extractor_a(atom_emb_a, batch_a)  # [B, M, motif_dim]
            motifs_b = self.motif_extractor_b(atom_emb_b, batch_b)  # [B, M, motif_dim]

            # Cross-drug attention: find clashing motifs
            interact_a, interact_b, attn_weights = self.cross_attention(motifs_a, motifs_b)

            # Flatten motif interactions
            motif_flat_a = interact_a.view(interact_a.size(0), -1)
            motif_flat_b = interact_b.view(interact_b.size(0), -1)

            # Combine everything
            combined = torch.cat([fused_a, fused_b, motif_flat_a, motif_flat_b], dim=-1)
        else:
            # Without atom embeddings, use simple concatenation
            attn_weights = None
            combined = torch.cat([
                fused_a, fused_b,
                torch.zeros(fused_a.size(0), self.motif_extractor_a.num_motifs * 64 * 2,
                           device=fused_a.device)
            ], dim=-1)

        # Interaction MLP
        interaction = self.interaction_mlp(combined)

        # Classification
        logits = self.classifier(interaction)

        explanation = {
            'cross_attention_weights': attn_weights,  # [B, heads, M_a, M_b]
            'fused_drug_a': fused_a,
            'fused_drug_b': fused_b,
        }

        return logits, explanation

    def predict_risk(self, logits: torch.Tensor) -> list:
        """Convert logits to risk labels."""
        labels = ['LOW', 'MEDIUM', 'HIGH']
        probs = F.softmax(logits, dim=-1)
        pred_ids = probs.argmax(dim=-1)
        return [labels[i] for i in pred_ids.tolist()], probs


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing MMFF-DDI Model...")

    B = 4  # Batch size
    model = MMFFDDIModel(graph_dim=128, seq_dim=128, fused_dim=128, num_motifs=8, motif_dim=32)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Dummy embeddings (as if DMPNN + Transformer already ran)
    graph_a = torch.randn(B, 128)
    graph_b = torch.randn(B, 128)
    seq_a   = torch.randn(B, 128)
    seq_b   = torch.randn(B, 128)

    logits, explanation = model(graph_a, graph_b, seq_a, seq_b)
    print(f"Logits shape: {logits.shape}")
    risk_labels, probs = model.predict_risk(logits)
    print(f"Risk labels: {risk_labels}")
    print(f"Probabilities:\n{probs.detach()}")
    print("✓ MMFF-DDI test passed!")
