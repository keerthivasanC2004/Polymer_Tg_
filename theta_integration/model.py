"""The fingerprint regressor and its original checkpoint."""
from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Model/DNN_Fingerprint_model"
SOURCE_SHA = "1d3d225d816ecceaef9bbb7a298aed5c641d0ae2bba6a36a7e5c7d1aa534d431"
THETA_REPO = "weightspacelabs/theta-200M"
THETA_REV = "0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5"
CONDITIONING = Path(__file__).parent / "conditioning/lape.safetensors"


class FingerprintDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(124, 8)
        self.fc2 = nn.Linear(8, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).relu()).relu())


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_keras():
    import tensorflow as tf

    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError(f"Unexpected source checkpoint at {SOURCE}")
    # Keras 3 dispatches legacy HDF5 by extension. Copy only into a temp directory.
    with tempfile.TemporaryDirectory() as temp:
        h5 = Path(temp) / "original.h5"
        shutil.copyfile(SOURCE, h5)
        return tf.keras.models.load_model(h5, compile=False)


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch installation")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)
