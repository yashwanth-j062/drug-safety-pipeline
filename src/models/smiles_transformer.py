"""
src/models/smiles_transformer.py
==================================
Brain 2: SMILES Transformer (Language Model for Chemical Grammar)
Based on: HuggingFace Transformer Encoder

Why Transformer over GNN alone?
- GNNs capture LOCAL atomic interactions
- Transformers find GLOBAL, long-range dependencies
- e.g., A halogen on ring carbon 1 affecting reactivity at carbon 12
  — impossible for a local graph to detect, easy for self-attention
"""

import re
import torch
import torch.nn as nn
import math

try:
    from transformers import AutoTokenizer, AutoModel, RobertaModel, RobertaConfig
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("[WARNING] HuggingFace Transformers not installed. Run: pip install transformers")


# ─────────────────────────────────────────────
# SMILES VOCABULARY
# ─────────────────────────────────────────────

# Core SMILES vocabulary (covers 95%+ of drug-like molecules)
SMILES_VOCAB = [
    '[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]',  # Special tokens
    # Atoms
    'C', 'c', 'N', 'n', 'O', 'o', 'S', 's', 'P', 'p',
    'F', 'Cl', 'Br', 'I', 'B', 'b',
    # Bonds
    '=', '#', '-', ':', '/', '\\', '.', '~',
    # Brackets & charges
    '[', ']', '+', '-', 'H', '@', '@@',
    # Rings & branches
    '(', ')', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    # Common atom descriptors in brackets
    '[NH]', '[NH2]', '[NH3+]', '[OH]', '[O-]', '[N+]', '[S+]',
    '[C@@H]', '[C@H]', '[C@@]', '[C@]',
    # Numbers for ring closures
    '%10', '%11', '%12',
]

PAD_TOKEN = '[PAD]'
CLS_TOKEN = '[CLS]'
SEP_TOKEN = '[SEP]'
UNK_TOKEN = '[UNK]'


class SMILESTokenizer:
    """
    Simple regex-based SMILES tokenizer.
    Tokenizes SMILES into chemically meaningful units.
    """

    SMILES_REGEX = r"(\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]|[^a-zA-Z])"

    def __init__(self, vocab: list = None, max_length: int = 256):
        self.vocab = vocab or SMILES_VOCAB
        self.max_length = max_length
        self.token2id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id2token = {idx: token for token, idx in self.token2id.items()}
        self.pad_id = self.token2id.get(PAD_TOKEN, 0)
        self.cls_id = self.token2id.get(CLS_TOKEN, 2)
        self.sep_id = self.token2id.get(SEP_TOKEN, 3)
        self.unk_id = self.token2id.get(UNK_TOKEN, 1)

    def tokenize(self, smiles: str) -> list:
        """Tokenize a SMILES string into a list of token strings."""
        tokens = re.findall(self.SMILES_REGEX, smiles)
        return [CLS_TOKEN] + tokens + [SEP_TOKEN]

    def encode(self, smiles: str, pad: bool = True) -> dict:
        """
        Encode SMILES to token IDs.
        Returns: {'input_ids': tensor, 'attention_mask': tensor}
        """
        tokens = self.tokenize(smiles)
        ids = [self.token2id.get(t, self.unk_id) for t in tokens]

        if pad:
            if len(ids) < self.max_length:
                attention_mask = [1] * len(ids) + [0] * (self.max_length - len(ids))
                ids = ids + [self.pad_id] * (self.max_length - len(ids))
            else:
                ids = ids[:self.max_length]
                attention_mask = [1] * self.max_length
        else:
            attention_mask = [1] * len(ids)

        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }

    def decode(self, ids: list) -> str:
        """Decode token IDs back to SMILES string."""
        tokens = [self.id2token.get(i, UNK_TOKEN) for i in ids]
        # Remove special tokens
        tokens = [t for t in tokens if t not in [PAD_TOKEN, CLS_TOKEN, SEP_TOKEN]]
        return ''.join(tokens)

    @property
    def vocab_size(self):
        return len(self.vocab)


# ─────────────────────────────────────────────
# POSITIONAL ENCODING
# ─────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for Transformer."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────
# SMILES TRANSFORMER MODEL
# ─────────────────────────────────────────────

class SMILESTransformer(nn.Module):
    """
    Transformer Encoder for reading SMILES strings as chemical sentences.
    
    Architecture:
      SMILES → Tokenize → Embedding + Pos.Enc → Transformer Encoder → [CLS] embedding → MLP
    
    Key Idea:
      Self-attention captures long-range atom relationships.
      e.g., The CYP3A4-inhibiting nitrogen at position 5 affects the
            reactive carbonyl at position 23 — self-attention sees this directly.
    """

    def __init__(
        self,
        vocab_size: int = 100,
        d_model: int = 256,          # Embedding dimension
        nhead: int = 8,              # Attention heads
        num_layers: int = 4,         # Transformer encoder layers
        dim_feedforward: int = 512,  # FFN hidden dimension
        max_length: int = 256,       # Max SMILES length
        output_dim: int = 1,         # Prediction output
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_length = max_length

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        # Positional encoding
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_length, dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Output head
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: 1 for real tokens, 0 for padding [batch, seq_len]
        Returns:
            cls_embedding: [batch, d_model]   (for fusion)
            output: [batch, output_dim]       (for prediction)
        """
        # Convert attention mask to key padding mask (True = ignore)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)

        # Embed + positional encoding
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # [CLS] token representation (first token)
        cls_embedding = x[:, 0, :]

        # Prediction
        output = self.output_head(cls_embedding)
        return cls_embedding, output

    def get_attention_maps(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        Extract self-attention maps for explainability.
        Returns: attention maps per layer showing which tokens attend to which.
        """
        self.eval()
        attention_maps = []
        
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        for layer in self.transformer.layers:
            # Hook to extract attention weights
            with torch.no_grad():
                attn_output, attn_weights = layer.self_attn(
                    x, x, x,
                    key_padding_mask=key_padding_mask,
                    need_weights=True,
                    average_attn_weights=True,
                )
                attention_maps.append(attn_weights.detach())
            x = layer(x, src_key_padding_mask=key_padding_mask)

        return attention_maps  # [num_layers, batch, seq_len, seq_len]


# ─────────────────────────────────────────────
# ChemBERTa WRAPPER (Optional: Use Pretrained Model)
# ─────────────────────────────────────────────

class ChemBERTaEncoder(nn.Module):
    """
    Wrapper around ChemBERTa (pretrained SMILES Transformer from HuggingFace).
    ChemBERTa was pretrained on 77M SMILES from PubChem — far richer than training from scratch.
    
    Use this for higher accuracy with less data.
    """

    MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"

    def __init__(self, output_dim: int = 1, freeze_backbone: bool = False, hidden_dim: int = 256):
        super().__init__()
        if not HF_AVAILABLE:
            raise ImportError("HuggingFace Transformers required: pip install transformers")

        print(f"[INFO] Loading ChemBERTa: {self.MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.encoder = AutoModel.from_pretrained(self.MODEL_NAME)

        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Projection head
        self.projection = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode_smiles(self, smiles_list: list, device: str = 'cpu') -> dict:
        """Tokenize a list of SMILES strings using ChemBERTa tokenizer."""
        return self.tokenizer(
            smiles_list,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
        ).to(device)

    def forward(self, input_ids, attention_mask):
        """
        Returns:
            cls_embedding: [batch, hidden_size]
            output: [batch, output_dim]
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        output = self.projection(cls_embedding)
        return cls_embedding, output


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing SMILESTransformer...")

    tokenizer = SMILESTokenizer(max_length=128)
    test_smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin

    encoded = tokenizer.encode(test_smiles)
    print(f"SMILES: {test_smiles}")
    print(f"Tokens: {tokenizer.tokenize(test_smiles)}")
    print(f"Input IDs shape: {encoded['input_ids'].shape}")

    model = SMILESTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        output_dim=1,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    input_ids = encoded['input_ids'].unsqueeze(0)
    attention_mask = encoded['attention_mask'].unsqueeze(0)
    embedding, pred = model(input_ids, attention_mask)
    print(f"CLS embedding: {embedding.shape}")
    print(f"Prediction: {pred.shape}")
    print("✓ Transformer test passed!")
