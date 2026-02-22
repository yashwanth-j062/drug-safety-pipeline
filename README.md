# Team 4: AI-Powered Drug Safety & Development
## Predicting ADMET Properties & Drug-Drug Interactions with Multi-Modal Deep Learning

---

## Problem Statement
The drug development lifecycle takes 12+ years and billions of dollars. Current systems are **reactive** — dangerous drug combinations and ADRs are discovered only after real-world patient exposure. With 4.5 million possible drug pairs, lab testing is impossible.

## Our Solution: Multi-Modal Drug Safety Pipeline
An AI-powered Virtual Lab that:
- **Predicts ADMET properties** (Absorption, Distribution, Metabolism, Excretion, Toxicity) early in discovery
- **Detects Drug-Drug Interactions (DDI)** before clinical exposure
- **Uses multi-modal representations**: 1D SMILES + 2D Graphs + 3D Geometry
- **Explains risk** via molecular substructure visualization

---

## Project Structure
```
drug-safety-pipeline/
├── data/
│   ├── raw/              # TDC, DrugBank, Tox21, ChEMBL, ogbl-ddi
│   └── processed/        # SMILES → Graphs & 3D (.pt files)
├── src/
│   ├── preprocessing/    # SMILES → Graph/3D scripts
│   ├── models/           # GNNs & Transformers
│   ├── training/         # Training & AutoML scripts
│   └── app/              # Streamlit Web Application
├── models/               # Saved models (.pth, .pkl)
├── notebooks/            # Jupyter experiments
├── tests/                # Unit tests
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Setup Guide

### Step 1: Clone the Repository
```bash
git clone https://github.com/team4/drug-safety-pipeline.git
cd drug-safety-pipeline
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate     # Linux/Mac
venv\Scripts\activate        # Windows
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Dashboard
```bash
streamlit run src/app/streamlit_app.py
```

---

## Pipeline Overview

| Step | Component | Technology |
|------|-----------|------------|
| 1 | Data Preprocessing | RDKit, DeepChem |
| 2 | Graph Feature Extraction | DMPNN + Attention (PyG) |
| 3 | Sequence Feature Extraction | SMILES Transformer (HuggingFace) |
| 4 | DDI Prediction | MMFF-DDI Fusion |
| 5 | ADMET Prediction | AutoGluon AutoML |
| 6 | Dashboard | Streamlit |

---

## Datasets

| Dataset | Purpose |
|---------|---------|
| DrugBank | DDI labels + pharmacological data |
| TDC | ADMET benchmarks |
| Tox21 | Toxicity screening |
| ChEMBL | Bioactivity training data |
| ogbl-ddi | GNN-based DDI graph dataset |

---

## Team 4 Edge
- **Domain Expertise**: Deep ADMET knowledge
- **Technical Innovation**: Multi-modal fusion (SMILES + Graphs + 3D)
- **Explainability**: Risky substructures highlighted visually
- **Impact**: Solves 4.5M combination problem in seconds
- **Professional Delivery**: Clean repo + interactive dashboard
