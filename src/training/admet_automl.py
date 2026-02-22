"""
src/training/admet_automl.py
==============================
Step 4: ADMET ML Pipeline — AutoML Safety Filtering

Uses AutoGluon to automatically select the best model from:
  - XGBoost
  - Random Forest
  - LightGBM
  - Deep Neural Networks
  - Ensemble (best of all)

For each ADMET target:
  A — Absorption: Oral bioavailability (Caco-2 permeability, HIA)
  D — Distribution: Blood-Brain Barrier penetration (BBB)
  M — Metabolism: CYP450 enzyme inhibition (CYP3A4, CYP2D6, CYP2C9)
  E — Excretion: Half-life, clearance rate
  T — Toxicity: hERG cardiotoxicity, DILI (liver injury), Ames mutagenicity
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle

# Optional: AutoGluon
try:
    from autogluon.tabular import TabularDataset, TabularPredictor
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False
    print("[WARNING] AutoGluon not installed. Run: pip install autogluon.tabular")

# Optional: RDKit for descriptors
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


# ─────────────────────────────────────────────
# ADMET TASK DEFINITIONS
# ─────────────────────────────────────────────

ADMET_TASKS = {
    # A - Absorption
    'caco2_permeability': {
        'category': 'Absorption',
        'description': 'Caco-2 cell permeability (GI absorption)',
        'task_type': 'regression',
        'tdc_name': 'Caco2_Wang',
        'threshold': None,
        'unit': 'cm/s (log)',
        'danger_zone': 'Below -6: poor absorption',
    },
    'bioavailability_ma': {
        'category': 'Absorption',
        'description': 'Human oral bioavailability (F%)',
        'task_type': 'classification',
        'tdc_name': 'Bioavailability_Ma',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '0: not bioavailable',
    },
    'hia_hou': {
        'category': 'Absorption',
        'description': 'Human intestinal absorption',
        'task_type': 'classification',
        'tdc_name': 'HIA_Hou',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '0: poor GI absorption',
    },

    # D - Distribution
    'bbb_martins': {
        'category': 'Distribution',
        'description': 'Blood-Brain Barrier penetration',
        'task_type': 'classification',
        'tdc_name': 'BBB_Martins',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1 (for non-CNS drugs): stroke risk',
    },
    'ppbr_az': {
        'category': 'Distribution',
        'description': 'Plasma Protein Binding Rate',
        'task_type': 'regression',
        'tdc_name': 'PPBR_AZ',
        'threshold': None,
        'unit': '%',
        'danger_zone': '>99%: drug unavailable in blood',
    },
    'vd_lombardo': {
        'category': 'Distribution',
        'description': 'Volume of Distribution',
        'task_type': 'regression',
        'tdc_name': 'VDss_Lombardo',
        'threshold': None,
        'unit': 'L/kg (log)',
        'danger_zone': '<0.06: confined to blood; >20: accumulation',
    },

    # M - Metabolism (CYP450 Enzymes)
    'cyp3a4_inhibition': {
        'category': 'Metabolism',
        'description': 'CYP3A4 enzyme inhibition',
        'task_type': 'classification',
        'tdc_name': 'CYP3A4_Substrate_CarbonMangels',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: causes DDI by blocking CYP3A4',
    },
    'cyp2d6_inhibition': {
        'category': 'Metabolism',
        'description': 'CYP2D6 enzyme inhibition',
        'task_type': 'classification',
        'tdc_name': 'CYP2D6_Substrate_CarbonMangels',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: dangerous DDI potential',
    },
    'cyp2c9_inhibition': {
        'category': 'Metabolism',
        'description': 'CYP2C9 enzyme inhibition',
        'task_type': 'classification',
        'tdc_name': 'CYP2C9_Substrate_CarbonMangels',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: warfarin & blood thinner interactions',
    },

    # E - Excretion
    'half_life_obach': {
        'category': 'Excretion',
        'description': 'Drug half-life (elimination rate)',
        'task_type': 'regression',
        'tdc_name': 'Half_Life_Obach',
        'threshold': None,
        'unit': 'hours (log)',
        'danger_zone': '>24h: accumulation risk in renal impairment',
    },
    'clearance_hepatic': {
        'category': 'Excretion',
        'description': 'Hepatic clearance rate',
        'task_type': 'regression',
        'tdc_name': 'Clearance_Hepatocyte_AZ',
        'threshold': None,
        'unit': 'mL/min/kg (log)',
        'danger_zone': '<5: drug stays too long (accumulation)',
    },

    # T - Toxicity
    'herg_blockers': {
        'category': 'Toxicity',
        'description': 'hERG potassium channel blockade (cardiotoxicity)',
        'task_type': 'classification',
        'tdc_name': 'hERG',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: CARDIOTOXIC — heart arrhythmia risk',
    },
    'dili': {
        'category': 'Toxicity',
        'description': 'Drug-Induced Liver Injury (hepatotoxicity)',
        'task_type': 'classification',
        'tdc_name': 'DILI',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: HEPATOTOXIC — liver damage',
    },
    'ames_mutagenicity': {
        'category': 'Toxicity',
        'description': 'Ames mutagenicity test (DNA damage)',
        'task_type': 'classification',
        'tdc_name': 'AMES',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: MUTAGENIC — cancer risk',
    },
    'ld50_zhu': {
        'category': 'Toxicity',
        'description': 'Acute oral toxicity (LD50)',
        'task_type': 'regression',
        'tdc_name': 'LD50_Zhu',
        'threshold': None,
        'unit': 'log(mol/kg)',
        'danger_zone': '<2: acutely toxic',
    },
    'skin_reaction': {
        'category': 'Toxicity',
        'description': 'Skin sensitization potential',
        'task_type': 'classification',
        'tdc_name': 'Skin_Reaction',
        'threshold': 0.5,
        'unit': 'Binary (0/1)',
        'danger_zone': '1: skin sensitizer',
    },
}


# ─────────────────────────────────────────────
# MOLECULAR DESCRIPTOR COMPUTATION
# ─────────────────────────────────────────────

def compute_rdkit_descriptors(smiles_list: list) -> pd.DataFrame:
    """
    Compute 200+ RDKit molecular descriptors for each SMILES.
    These features feed the AutoML ADMET predictor.
    """
    if not RDKIT_AVAILABLE:
        print("[ERROR] RDKit required for descriptor computation.")
        return pd.DataFrame()

    descriptor_names = [desc[0] for desc in Descriptors.descList]
    records = []

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            records.append({name: np.nan for name in descriptor_names})
            continue

        desc_vals = {}
        for name, func in Descriptors.descList:
            try:
                desc_vals[name] = func(mol)
            except Exception:
                desc_vals[name] = np.nan

        # Add fingerprint bits as extra features (Morgan FP)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=512)
        for i, bit in enumerate(fp):
            desc_vals[f'Morgan_FP_{i}'] = bit

        records.append(desc_vals)

    df = pd.DataFrame(records)

    # Clean: drop columns with >50% NaN, fill remaining with median
    df = df.dropna(axis=1, thresh=len(df) // 2)
    df = df.fillna(df.median())
    return df


# ─────────────────────────────────────────────
# ADMET AUTOML TRAINER
# ─────────────────────────────────────────────

class ADMETAutoMLPipeline:
    """
    AutoML-based ADMET prediction pipeline.
    
    For each ADMET property:
      1. Compute RDKit descriptors from SMILES
      2. Train AutoGluon (tests XGBoost, RF, LightGBM, NN)
      3. AutoGluon picks best model + ensembles
      4. Save model for inference
    """

    def __init__(self, save_dir: str = "models/admet"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.predictors = {}  # task_name → predictor

    def train_task(
        self,
        task_name: str,
        smiles_train: list,
        labels_train: list,
        time_limit: int = 120,  # seconds per model
    ):
        """Train AutoML model for a single ADMET task."""
        if not AUTOGLUON_AVAILABLE:
            print("[ERROR] AutoGluon required. pip install autogluon.tabular")
            return None

        task_info = ADMET_TASKS.get(task_name, {})
        print(f"\n[TRAINING] {task_name} ({task_info.get('category', 'Unknown')})")
        print(f"  Description: {task_info.get('description', '')}")
        print(f"  Samples: {len(smiles_train)}")

        # Compute descriptors
        print("  Computing molecular descriptors...")
        X = compute_rdkit_descriptors(smiles_train)
        y = pd.Series(labels_train, name='label')

        # Prepare dataset
        train_df = X.copy()
        train_df['label'] = y.values

        # AutoML training
        task_type = task_info.get('task_type', 'classification')
        eval_metric = 'roc_auc' if task_type == 'classification' else 'rmse'

        predictor = TabularPredictor(
            label='label',
            eval_metric=eval_metric,
            path=str(self.save_dir / task_name),
            verbosity=1,
        )
        predictor.fit(
            train_data=TabularDataset(train_df),
            time_limit=time_limit,
            presets='best_quality',
        )

        self.predictors[task_name] = predictor
        print(f"  ✓ Best model: {predictor.get_model_best()}")
        return predictor

    def predict_admet(self, smiles: str) -> dict:
        """
        Run full ADMET prediction for a single drug.
        Returns a safety scorecard dict.
        """
        if not RDKIT_AVAILABLE:
            return self._mock_admet_prediction(smiles)

        # Compute descriptors
        X = compute_rdkit_descriptors([smiles])

        results = {}
        for task_name, task_info in ADMET_TASKS.items():
            predictor = self.predictors.get(task_name)
            if predictor is None:
                # Use rule-based estimate if no trained model
                results[task_name] = self._rule_based_estimate(smiles, task_name)
                continue

            try:
                pred = predictor.predict(X)
                prob = None
                if task_info['task_type'] == 'classification':
                    try:
                        prob_df = predictor.predict_proba(X)
                        prob = float(prob_df.iloc[0, 1])
                    except Exception:
                        pass

                results[task_name] = {
                    'prediction': float(pred.iloc[0]),
                    'probability': prob,
                    'category': task_info['category'],
                    'description': task_info['description'],
                    'unit': task_info['unit'],
                    'danger_zone': task_info['danger_zone'],
                    'is_dangerous': self._is_dangerous(float(pred.iloc[0]), task_name),
                }
            except Exception as e:
                results[task_name] = {'error': str(e)}

        return results

    def _rule_based_estimate(self, smiles: str, task_name: str) -> dict:
        """
        Lipinski / Veber rules-based ADMET estimate when no trained model exists.
        Used as demo fallback.
        """
        task_info = ADMET_TASKS.get(task_name, {})
        mol = Chem.MolFromSmiles(smiles) if RDKIT_AVAILABLE else None

        if mol is None:
            return {'prediction': None, 'error': 'Invalid SMILES'}

        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)

        # Lipinski Rule of 5 for absorption
        ro5_pass = (mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)

        estimates = {
            'caco2_permeability': {'prediction': -5.5 if ro5_pass else -7.0},
            'bioavailability_ma': {'prediction': 1 if ro5_pass else 0},
            'hia_hou': {'prediction': 1 if tpsa < 140 else 0},
            'bbb_martins': {'prediction': 1 if (logp > 1 and mw < 450 and tpsa < 90) else 0},
            'ppbr_az': {'prediction': 80.0 if logp > 3 else 60.0},
            'vd_lombardo': {'prediction': 1.0},
            'cyp3a4_inhibition': {'prediction': 0},
            'cyp2d6_inhibition': {'prediction': 0},
            'cyp2c9_inhibition': {'prediction': 0},
            'half_life_obach': {'prediction': 2.0},
            'clearance_hepatic': {'prediction': 20.0},
            'herg_blockers': {'prediction': 1 if (logp > 3.5 and mw > 400) else 0},
            'dili': {'prediction': 0},
            'ames_mutagenicity': {'prediction': 0},
            'ld50_zhu': {'prediction': 2.5},
            'skin_reaction': {'prediction': 0},
        }

        base = estimates.get(task_name, {'prediction': None})
        base.update({
            'category': task_info.get('category', ''),
            'description': task_info.get('description', ''),
            'unit': task_info.get('unit', ''),
            'danger_zone': task_info.get('danger_zone', ''),
            'is_dangerous': self._is_dangerous(base.get('prediction', 0), task_name),
            'source': 'rule-based estimate (no trained model)',
        })
        return base

    def _is_dangerous(self, prediction, task_name: str) -> bool:
        """Flag dangerous ADMET predictions."""
        danger_thresholds = {
            'caco2_permeability': lambda x: x < -6,
            'bioavailability_ma': lambda x: x == 0,
            'hia_hou': lambda x: x == 0,
            'bbb_martins': lambda x: x == 1,   # Bad for non-CNS drugs
            'ppbr_az': lambda x: x > 99,
            'cyp3a4_inhibition': lambda x: x == 1,
            'cyp2d6_inhibition': lambda x: x == 1,
            'cyp2c9_inhibition': lambda x: x == 1,
            'half_life_obach': lambda x: x > 24,
            'herg_blockers': lambda x: x == 1,
            'dili': lambda x: x == 1,
            'ames_mutagenicity': lambda x: x == 1,
            'skin_reaction': lambda x: x == 1,
        }
        func = danger_thresholds.get(task_name)
        if func is None or prediction is None:
            return False
        try:
            return bool(func(prediction))
        except Exception:
            return False

    def _mock_admet_prediction(self, smiles: str) -> dict:
        """Mock prediction for demo purposes (no RDKit/AutoGluon)."""
        import random
        random.seed(hash(smiles) % 1000)
        results = {}
        for task_name, task_info in ADMET_TASKS.items():
            pred = random.uniform(0, 1) if task_info['task_type'] == 'classification' else random.uniform(0, 10)
            results[task_name] = {
                'prediction': round(pred, 3),
                'category': task_info['category'],
                'description': task_info['description'],
                'unit': task_info['unit'],
                'danger_zone': task_info['danger_zone'],
                'is_dangerous': random.random() < 0.2,
                'source': 'mock prediction (demo mode)',
            }
        return results

    def generate_safety_scorecard(self, admet_results: dict) -> dict:
        """
        Convert ADMET results to a color-coded safety scorecard.
        Returns: scorecard with PASS/WARN/FAIL for each category.
        """
        categories = ['Absorption', 'Distribution', 'Metabolism', 'Excretion', 'Toxicity']
        scorecard = {cat: {'status': 'PASS', 'tasks': []} for cat in categories}

        danger_count = 0
        for task_name, result in admet_results.items():
            if 'error' in result:
                continue
            cat = result.get('category', 'Unknown')
            is_dangerous = result.get('is_dangerous', False)
            if is_dangerous:
                danger_count += 1
                if scorecard[cat]['status'] == 'PASS':
                    scorecard[cat]['status'] = 'WARN'

            scorecard.get(cat, {}).get('tasks', []).append({
                'name': task_name,
                'description': result.get('description', ''),
                'prediction': result.get('prediction'),
                'is_dangerous': is_dangerous,
                'danger_zone': result.get('danger_zone', ''),
            })

        # Overall risk
        overall = 'PASS'
        if danger_count >= 3:
            overall = 'FAIL'
        elif danger_count >= 1:
            overall = 'WARN'

        return {
            'overall_status': overall,
            'danger_count': danger_count,
            'categories': scorecard,
        }

    def save(self):
        """Save pipeline state."""
        with open(self.save_dir / 'pipeline_info.json', 'w') as f:
            json.dump({'trained_tasks': list(self.predictors.keys())}, f, indent=2)
        print(f"[INFO] Pipeline info saved to {self.save_dir}")

    def load_task(self, task_name: str):
        """Load a previously trained AutoGluon predictor."""
        if not AUTOGLUON_AVAILABLE:
            return
        task_path = self.save_dir / task_name
        if task_path.exists():
            self.predictors[task_name] = TabularPredictor.load(str(task_path))
            print(f"[INFO] Loaded predictor for: {task_name}")


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing ADMET Pipeline...")

    pipeline = ADMETAutoMLPipeline()

    # Test with Aspirin and Warfarin
    test_drugs = {
        "Aspirin":  "CC(=O)Oc1ccccc1C(=O)O",
        "Warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    }

    for name, smiles in test_drugs.items():
        print(f"\n{'='*50}")
        print(f"ADMET Analysis: {name}")
        results = pipeline.predict_admet(smiles)
        scorecard = pipeline.generate_safety_scorecard(results)
        print(f"Overall Status: {scorecard['overall_status']}")
        print(f"Danger Flags:   {scorecard['danger_count']}")
        for cat, info in scorecard['categories'].items():
            print(f"  {cat}: {info['status']}")
