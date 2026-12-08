"""Convert and verify the source model before accessing any polymer records."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from safetensors.torch import load_model, save_model
import torch

from .model import FingerprintDNN, SOURCE, SOURCE_SHA, load_keras, save_json


def plot_conversion(reference, converted, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (parity, residual) = plt.subplots(1, 2, figsize=(8.2, 3.8), layout="constrained")
    bounds = [reference.min(), reference.max()]
    parity.plot(bounds, bounds, "--", color="0.5", linewidth=1)
    parity.scatter(reference, converted, s=10, alpha=.45, color="#215675")
    parity.set(xlabel="Keras prediction (°C)", ylabel="PyTorch prediction (°C)",
               title="Prediction parity", aspect="equal")
    residual.axhline(0, color="0.5", linewidth=1)
    residual.scatter(reference, (converted - reference) * 1e6, s=10, alpha=.45, color="#34705d")
    residual.set(xlabel="Keras prediction (°C)", ylabel="PyTorch minus Keras (µ°C)",
                 title="Float32 residuals")
    fig.suptitle(f"Checkpoint conversion · {len(reference)} numerical probes")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def convert(out):
    keras_model = load_keras()
    model = FingerprintDNN().eval()
    with h5py.File(SOURCE) as h5:
        spec = json.loads(h5.attrs["model_config"])
        version = h5.attrs["keras_version"]
    if (keras_model.input_shape != (None, 124) or keras_model.output_shape != (None, 1)
            or len(keras_model.layers) != 3):
        raise ValueError("Unexpected source topology")
    layers = []
    for src, dest, activation in zip(keras_model.layers, (model.fc1, model.fc2, model.fc3),
                                      ("relu", "relu", "linear"), strict=True):
        if src.__class__.__name__ != "Dense" or src.activation.__name__ != activation:
            raise ValueError(f"Unexpected layer or activation for {src.name}")
        kernel, bias = src.get_weights()
        with torch.no_grad():
            dest.weight.copy_(torch.from_numpy(kernel.T.copy()))
            dest.bias.copy_(torch.from_numpy(bias))
        layers.append({"name": src.name, "keras_kernel_shape": list(kernel.shape),
                       "bias_shape": list(bias.shape), "activation": activation})
    path = out / "original.safetensors"
    save_model(model, str(path))
    restored = FingerprintDNN().eval()
    load_model(restored, str(path), strict=True)
    rng = np.random.default_rng(2026)
    counts = rng.poisson(1.5, (512, 124))
    counts[rng.random(counts.shape) < .7] = 0
    probes = np.vstack([np.zeros((1, 124)), np.eye(124), counts]).astype("float32")
    original = keras_model(probes, training=False).numpy().ravel()
    with torch.inference_mode():
        converted = restored(torch.from_numpy(probes)).numpy().ravel()
    np.testing.assert_allclose(converted, original, rtol=1e-6, atol=1e-4)
    plot_conversion(original, converted, out / "conversion_parity.png")
    error = np.abs(converted - original)
    save_json(out / "conversion.json", {
        "source": "Model/DNN_Fingerprint_model", "source_sha256": SOURCE_SHA,
        "source_keras_version": version, "type": spec["class_name"], "layers": layers,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "verification": {"reference": "original HDF5 executed in TensorFlow/Keras",
                         "probes": "zero, 124 one-hot and 512 seeded sparse count vectors",
                         "count": len(probes), "max_abs_difference": float(error.max()),
                         "mean_abs_difference": float(error.mean()), "rtol": 1e-6, "atol": 1e-4}
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    convert(p.parse_args().output)
