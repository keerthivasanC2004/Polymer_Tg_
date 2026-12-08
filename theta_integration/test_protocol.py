"""Regression checks for the feature order and the held-out split."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from .data import DATA, experimental_training, external_columns, featurize


class FingerprintProtocolTests(unittest.TestCase):
    def test_features_match_distributed_pi1m_matrix(self):
        smiles = pd.read_csv(DATA / "PI1M.csv", nrows=24)["SMILES"]
        stored = pd.read_pickle(DATA / "MY_finger_df_dataset3_0.pkl")
        _, features = featurize(smiles)
        np.testing.assert_array_equal(features, stored.iloc[:len(smiles)].to_numpy())

    def test_rejects_external_polymer_with_alternate_smiles(self):
        original = external_columns(["Smiles"])["Smiles"].iloc[0]
        alternate = Chem.MolToSmiles(Chem.MolFromSmiles(original), doRandom=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "overlap.csv"
            # A label is unnecessary for this rejection. The structure alone disqualifies it.
            pd.DataFrame({"Smiles": [alternate], "measurement_source": ["split test"],
                          "experimental_Tg_C": [None]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "overlaps a held-out"):
                experimental_training(path)

    def test_prediction_columns_cannot_supply_training_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.csv"
            path.write_text("SMILES,Lasso,DNN\n")
            with self.assertRaisesRegex(ValueError, "Usecols"):
                experimental_training(path)


if __name__ == "__main__":
    unittest.main()
