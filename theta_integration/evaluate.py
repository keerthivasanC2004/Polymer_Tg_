"""Score frozen checkpoints on the experimental external set and time batch prediction."""
import argparse
import json
import platform
from importlib import metadata
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
import torch

from .data import EXTERNAL_SHA, external_columns, featurize
from .model import FingerprintDNN, load_keras, save_json, select_device


def measure(forward):
    for _ in range(20):
        forward()
    durations = []
    for _ in range(101):
        start = perf_counter_ns()
        values = forward()  # Includes a synchronous host read of all predictions.
        durations.append((perf_counter_ns() - start) / 1e6)
    return values.ravel(), dict(zip(["batch_ms_p10", "batch_ms_median", "batch_ms_p90"],
                                    np.percentile(durations, [10, 50, 90]).tolist(), strict=True))


def plot(frame, models, path):
    labels = {"keras": "Original Keras DNN", "reconstructed": "Theta reconstruction",
              "refined": "Theta · weight refinement", "supervised": "Theta · supervised"}
    panels = [key for key in models if key in labels]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.4),
                             layout="constrained", sharex=True, sharey=True)
    true = frame["experimental_Tg_C"].to_numpy()
    values = np.concatenate([true, *(frame[key + "_Tg_C"].values for key in panels)])
    margin = (values.max() - values.min()) * .05
    bounds = [values.min() - margin, values.max() + margin]
    colors = ["#215675", "#a84f10", "#34705d", "#733f82"]
    for ax, key, color in zip(axes, panels, colors):
        ax.plot(bounds, bounds, "--", color="0.5", linewidth=1)
        ax.scatter(true, frame[key + "_Tg_C"], color=color, alpha=.75, s=25)
        ax.set(title=labels[key], xlim=bounds, ylim=bounds, aspect="equal",
               xlabel="Experimental Tg (°C)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted Tg (°C)")
    fig.suptitle("External test set · 32 conjugated polymers")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate(out, requested):
    reconstruction = json.loads((out / "reconstruction.json").read_text())
    names = ["original", "reconstructed", "refined"]
    if reconstruction["supervised"]["status"] == "completed":
        names.append("supervised")
    device = select_device(requested)
    models = {}
    for name in names:
        model = FingerprintDNN().eval()
        load_model(model, str(out / f"{name}.safetensors"), strict=True)
        models[name] = model.to(device)
    # Freeze model choices before reading any test target.
    with tf.device("/CPU:0"):
        keras = load_keras()
    frame = external_columns(["Smiles", "Tg"]).rename(columns={"Tg": "experimental_Tg_C"})
    _, x = featurize(frame["Smiles"])
    y = frame["experimental_Tg_C"].to_numpy(dtype="float64")
    data = torch.from_numpy(x).to(device)
    with tf.device("/CPU:0"):
        inputs = tf.convert_to_tensor(x)
        values, runtime = measure(lambda: keras(inputs, training=False).numpy())
    predictions = {"keras": values}
    timings = {"keras": runtime}
    with torch.inference_mode():
        for name, model in models.items():
            predictions[name], timings[name] = measure(lambda: model(data).cpu().numpy())
    np.testing.assert_allclose(predictions["original"], predictions["keras"], rtol=1e-6, atol=1e-4)
    metrics = {}
    for key, pred in predictions.items():
        pred = pred.astype(np.float64)
        frame[key + "_Tg_C"] = pred
        metrics[key] = {"mae_C": mean_absolute_error(y, pred),
                        "rmse_C": float(np.sqrt(mean_squared_error(y, pred))),
                        "r2": r2_score(y, pred), "device": "cpu" if key == "keras" else str(device),
                        **timings[key]}
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    save_json(out / "metrics.json", {
        "dataset": "Data/32_Conjugate_Polymer.txt", "dataset_sha256": EXTERNAL_SHA,
        "n": len(y), "experimental_column": "Tg", "units": "degree Celsius",
        "external_keras_torch_max_abs_C": float(np.max(np.abs(predictions["original"] - values))),
        "timing_protocol": {"batch_size": len(x), "warmups": 20, "timed_calls": 101,
                            "scope": "eager inference on prepared input through synchronous CPU output"},
        "versions": {p: metadata.version(p) for p in
                     ("keras", "torch", "rdkit", "numpy", "pandas", "scikit-learn", "matplotlib",
                      "diffusers", "transformers", "huggingface-hub", "safetensors", "h5py")},
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "cpu": cpu, "torch_threads": torch.get_num_threads(), "metrics": metrics
    })
    frame.to_csv(out / "external_predictions.csv", index=False)
    plot(frame, predictions, out / "external_parity.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    evaluate(args.output, args.device)
