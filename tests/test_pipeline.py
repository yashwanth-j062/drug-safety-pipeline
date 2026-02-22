"""
tests/test_pipeline.py
========================
Unit tests for the Drug Safety Pipeline.
Run with: python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest
import torch
import numpy as np


# ─────────────────────────────────────────────
# TEST: SMILES TOKENIZER
# ─────────────────────────────────────────────

class TestSMILESTokenizer(unittest.TestCase):
    """Tests for SMILES tokenization (View A)."""

    def setUp(self):
        from src.models.smiles_transformer import SMILESTokenizer
        self.tokenizer = SMILESTokenizer(max_length=128)
        self.aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        self.warfarin = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"

    def test_tokenize_basic(self):
        tokens = self.tokenizer.tokenize(self.aspirin)
        self.assertIn('[CLS]', tokens[0])
        self.assertIn('[SEP]', tokens[-1])
        self.assertGreater(len(tokens), 2)

    def test_encode_shape(self):
        encoded = self.tokenizer.encode(self.aspirin)
        self.assertEqual(encoded['input_ids'].shape[0], 128)
        self.assertEqual(encoded['attention_mask'].shape[0], 128)

    def test_attention_mask_valid(self):
        encoded = self.tokenizer.encode(self.aspirin)
        mask = encoded['attention_mask']
        # Mask should be 1 for real tokens, 0 for padding
        self.assertIn(1, mask.tolist())
        self.assertIn(0, mask.tolist())

    def test_different_drugs_different_tokens(self):
        t1 = self.tokenizer.tokenize(self.aspirin)
        t2 = self.tokenizer.tokenize(self.warfarin)
        self.assertNotEqual(t1, t2)


# ─────────────────────────────────────────────
# TEST: TRANSFORMER MODEL
# ─────────────────────────────────────────────

class TestSMILESTransformer(unittest.TestCase):
    """Tests for the SMILES Transformer (Brain 2)."""

    def setUp(self):
        from src.models.smiles_transformer import SMILESTransformer, SMILESTokenizer
        self.tokenizer = SMILESTokenizer(max_length=64)
        self.model = SMILESTransformer(
            vocab_size=self.tokenizer.vocab_size,
            d_model=64, nhead=2, num_layers=1, output_dim=2
        )
        self.model.eval()

    def test_forward_shape(self):
        B = 3
        input_ids = torch.randint(0, self.tokenizer.vocab_size, (B, 64))
        attention_mask = torch.ones(B, 64)
        with torch.no_grad():
            embedding, output = self.model(input_ids, attention_mask)
        self.assertEqual(embedding.shape, (B, 64))
        self.assertEqual(output.shape, (B, 2))

    def test_no_nan_in_output(self):
        B = 2
        input_ids = torch.randint(1, 50, (B, 64))
        mask = torch.ones(B, 64)
        with torch.no_grad():
            emb, out = self.model(input_ids, mask)
        self.assertFalse(torch.isnan(emb).any(), "NaN in embedding")
        self.assertFalse(torch.isnan(out).any(), "NaN in output")


# ─────────────────────────────────────────────
# TEST: DMPNN MODEL
# ─────────────────────────────────────────────

class TestDMPNN(unittest.TestCase):
    """Tests for Attention-Guided DMPNN (Brain 1)."""

    def setUp(self):
        from src.models.dmpnn import AttentionDMPNN
        self.model = AttentionDMPNN(
            node_dim=50, edge_dim=7, hidden_dim=64,
            num_layers=2, output_dim=1
        )
        self.model.eval()

    def test_forward_pass(self):
        N, E = 8, 14
        data = type('Data', (), {
            'x': torch.randn(N, 50),
            'edge_index': torch.randint(0, N, (2, E)),
            'edge_attr': torch.randn(E, 7),
            'batch': torch.zeros(N, dtype=torch.long),
        })()
        with torch.no_grad():
            emb, pred = self.model(data)
        self.assertEqual(emb.shape[-1], 64)
        self.assertEqual(pred.shape[-1], 1)

    def test_parameter_count(self):
        params = sum(p.numel() for p in self.model.parameters())
        self.assertGreater(params, 1000, "Model too small")
        self.assertLess(params, 50_000_000, "Model too large")


# ─────────────────────────────────────────────
# TEST: FUSION MODEL (DDI)
# ─────────────────────────────────────────────

class TestMMFFDDI(unittest.TestCase):
    """Tests for MMFF-DDI fusion model."""

    def setUp(self):
        from src.models.fusion_model import MMFFDDIModel
        self.model = MMFFDDIModel(
            graph_dim=64, seq_dim=64, fused_dim=64,
            num_motifs=4, motif_dim=16, num_classes=3
        )
        self.model.eval()

    def test_ddi_forward(self):
        B = 4
        ga = torch.randn(B, 64)
        gb = torch.randn(B, 64)
        sa = torch.randn(B, 64)
        sb = torch.randn(B, 64)
        with torch.no_grad():
            logits, explanation = self.model(ga, gb, sa, sb)
        self.assertEqual(logits.shape, (B, 3))

    def test_risk_prediction(self):
        B = 6
        logits = torch.randn(B, 3)
        labels, probs = self.model.predict_risk(logits)
        self.assertEqual(len(labels), B)
        self.assertTrue(all(l in ['LOW', 'MEDIUM', 'HIGH'] for l in labels))
        self.assertAlmostEqual(probs[0].sum().item(), 1.0, places=4)

    def test_no_nan(self):
        B = 2
        logits, _ = self.model(
            torch.randn(B, 64), torch.randn(B, 64),
            torch.randn(B, 64), torch.randn(B, 64)
        )
        self.assertFalse(torch.isnan(logits).any())


# ─────────────────────────────────────────────
# TEST: ADMET PIPELINE
# ─────────────────────────────────────────────

class TestADMETPipeline(unittest.TestCase):
    """Tests for ADMET AutoML pipeline."""

    def setUp(self):
        from src.training.admet_automl import ADMETAutoMLPipeline
        self.pipeline = ADMETAutoMLPipeline()
        self.aspirin = "CC(=O)Oc1ccccc1C(=O)O"

    def test_predict_returns_dict(self):
        results = self.pipeline.predict_admet(self.aspirin)
        self.assertIsInstance(results, dict)
        self.assertGreater(len(results), 0)

    def test_scorecard_structure(self):
        results = self.pipeline.predict_admet(self.aspirin)
        scorecard = self.pipeline.generate_safety_scorecard(results)
        self.assertIn('overall_status', scorecard)
        self.assertIn(scorecard['overall_status'], ['PASS', 'WARN', 'FAIL'])
        self.assertIn('danger_count', scorecard)
        self.assertIn('categories', scorecard)

    def test_admet_categories_present(self):
        results = self.pipeline.predict_admet(self.aspirin)
        scorecard = self.pipeline.generate_safety_scorecard(results)
        categories = list(scorecard['categories'].keys())
        for expected_cat in ['Absorption', 'Distribution', 'Metabolism', 'Excretion', 'Toxicity']:
            self.assertIn(expected_cat, categories)


# ─────────────────────────────────────────────
# INTEGRATION TEST
# ─────────────────────────────────────────────

class TestIntegration(unittest.TestCase):
    """End-to-end integration tests."""

    def test_full_pipeline_aspirin_warfarin(self):
        """Test the classic dangerous combination: Aspirin + Warfarin."""
        from src.training.admet_automl import ADMETAutoMLPipeline

        aspirin  = "CC(=O)Oc1ccccc1C(=O)O"
        warfarin = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"

        pipeline = ADMETAutoMLPipeline()

        # ADMET for both
        admet_asp = pipeline.predict_admet(aspirin)
        admet_war = pipeline.predict_admet(warfarin)

        self.assertIsInstance(admet_asp, dict)
        self.assertIsInstance(admet_war, dict)

        scorecard_asp = pipeline.generate_safety_scorecard(admet_asp)
        scorecard_war = pipeline.generate_safety_scorecard(admet_war)

        print(f"\n[Integration] Aspirin ADMET: {scorecard_asp['overall_status']}")
        print(f"[Integration] Warfarin ADMET: {scorecard_war['overall_status']}")


# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Running Drug Safety Pipeline Test Suite...")
    unittest.main(verbosity=2)
