"""Fingerprint order and split boundaries for the published regressor."""
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .model import ROOT, digest

DATA = ROOT / "Data"
EXTERNAL = DATA / "32_Conjugate_Polymer.txt"
EXTERNAL_SHA = "adba0e11d5c08d7793e1eb70807ff92b70fa7ab13e7828c4c3ef4a0c5ec54bbf"
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=3)


@lru_cache
def feature_order():
    files = {"Corr_df.pkl": "4c2cacfe8f76a830c48f6a5b3a1dab1162fe0bbd05b8295225c6959534dc5664",
             "Zero_Sum.pkl": "8edf68fa8debe5220312d7667236789418242bbbbf2c1857842ed6c3f88d8783"}
    for name, expected in files.items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Unexpected fingerprint metadata in {name}")
    # Reproduce X[Zero_Sum[Zero_Sum < 6400].index] from Polymer_Tg.py in that order.
    corr = pd.read_pickle(DATA / "Corr_df.pkl").set_index("index")[0]
    zeros = pd.read_pickle(DATA / "Zero_Sum.pkl")
    keys = corr.loc[zeros[zeros < 6400].index].tolist()
    if len(keys) != 124 or len(set(keys)) != 124:
        raise ValueError("Expected 124 distinct ordered Morgan count features")
    return keys


def featurize(smiles):
    canonical, features = [], []
    for row, value in enumerate(smiles, 1):
        mol = Chem.MolFromSmiles(str(value))
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid polymer SMILES in row {row}")
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canonical.append(Chem.MolToSmiles(mol))
        counts = MORGAN.GetSparseCountFingerprint(mol).GetNonzeroElements()
        features.append([counts.get(key, 0) for key in feature_order()])
    return canonical, np.asarray(features, dtype=np.float32)


def external_columns(columns):
    if digest(EXTERNAL) != EXTERNAL_SHA:
        raise ValueError("The external set differs from the published 32-polymer file")
    frame = pd.read_csv(EXTERNAL, sep="\t", usecols=columns)
    if len(frame) != 32:
        raise ValueError("Expected all 32 external polymers")
    return frame


def experimental_training(path):
    # Explicit schema requires an experimental target and a measurement source per row.
    cols = ["Smiles", "experimental_Tg_C", "measurement_source"]
    frame = pd.read_csv(path, usecols=cols)
    sources = frame["measurement_source"].astype("string").str.strip()
    if frame.empty or sources.isna().any() or sources.eq("").any():
        raise ValueError("Every training measurement requires provenance")
    smiles, x = featurize(frame["Smiles"])
    ids, reserved = featurize(external_columns(["Smiles"])["Smiles"])
    held_out_features = {row.tobytes() for row in reserved}
    if set(smiles).intersection(ids) or any(row.tobytes() in held_out_features for row in x):
        raise ValueError("Training data overlaps a held-out structure or its model input")
    y = pd.to_numeric(frame["experimental_Tg_C"], errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(y).all():
        raise ValueError("Training measurements must be finite")
    return x, y
