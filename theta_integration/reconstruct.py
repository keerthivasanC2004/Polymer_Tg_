"""Encode the original DNN and optimize only its Theta latents."""
import argparse
import json
from importlib import metadata
from pathlib import Path
from time import perf_counter

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, load_model, save_file
import torch
from theta import EncodedModel, ThetaConfig, WeightSpacePipeline

from .data import experimental_training
from .model import (CONDITIONING, THETA_REPO, THETA_REV, FingerprintDNN, digest,
                    save_json, select_device)

MODEL_SHA = "b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc"


def timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def optimize(z, steps, lr, objective):
    latent = z.detach().clone().requires_grad_()
    adam = torch.optim.Adam([latent], lr=lr)
    trace = []
    for step in range(steps):
        adam.zero_grad(set_to_none=True)
        loss = objective(latent)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite latent objective at step {step}")
        loss.backward()
        if not torch.isfinite(latent.grad).all():
            raise FloatingPointError(f"Nonfinite latent gradient at step {step}")
        adam.step()
        trace.append(loss.detach().item())
        print(f"Step {step + 1}/{steps}, objective {trace[-1]:.6g}", flush=True)
    return latent.detach(), trace


def reconstruct(args):
    device = select_device(args.device)
    torch.manual_seed(2026)
    if args.refine_steps < 1 or args.supervised_steps < 1:
        raise ValueError("Step counts must be positive")
    training = experimental_training(args.train_csv) if args.train_csv else None
    out = args.output
    original = FingerprintDNN().eval().requires_grad_(False)
    load_model(original, str(out / "original.safetensors"))
    location = args.theta_dir or Path(snapshot_download(
        THETA_REPO, revision=THETA_REV,
        allow_patterns=["model/*", "preprocessing/lape_config.json"]))
    if digest(location / "model/model.safetensors") != MODEL_SHA:
        raise ValueError("Unexpected Theta model weights")
    t0 = timestamp(device)
    # The released ThetaConfig requires both fields, including with Transformers 4.x.
    config = ThetaConfig(**json.loads((location / "model/config.json").read_text()))
    pipe = WeightSpacePipeline.from_pretrained(location, config=config).to(device)
    pipe.model.eval().requires_grad_(False)
    lape = load_file(str(CONDITIONING))
    if set(lape) != set(original.state_dict()) or any(
        v.shape != (512,) or not torch.isfinite(v).all() or v.norm() == 0
        for v in lape.values()
    ):
        raise ValueError("Expected six nonzero finite architecture-specific LAPE prefixes")
    times = {"load_pipeline_s": timestamp(device) - t0}
    start = timestamp(device)
    encoded = pipe.encode(original, lape=lape)
    windows = pipe.prepare_state(encoded.state_dict, lape=lape)
    # 20 valid tokens fit in one released 2048-token window for this architecture.
    (window,) = windows
    z = torch.stack(encoded.latents).to(device).clone()
    times["encode_s"] = timestamp(device) - start
    positions = window.pos.unsqueeze(0)
    signals = {key: value.unsqueeze(0) for key, value in window.signals.items()}
    target = window.tokens[window.mask]
    weight_energy = target.square().sum()
    weights_report = {}

    def decode_tokens(latent):
        # The upstream differentiable decoder returns CPU tokens even when running on CUDA.
        return pipe.model.decode(latent, positions, signals=signals)[0]

    def objective(latent):
        return (decode_tokens(latent)[window.mask] - target).square().sum() / weight_energy

    def save_variant(name, latent):
        start = timestamp(device)
        latent = latent.detach().cpu().contiguous()
        state = pipe.decode(EncodedModel(latents=list(latent.unbind()),
                                         state_dict=encoded.state_dict), lape=lape).state_dict
        times[f"decode_{name}_s"] = timestamp(device) - start
        if any(not torch.isfinite(v).all() for v in state.values()):
            raise FloatingPointError(f"Nonfinite decoded weights in {name}")
        save_file(dict(state), str(out / f"{name}.safetensors"))
        save_file({"latents": latent}, str(out / f"{name}_latents.safetensors"))
        delta = torch.cat([(state[k] - ref).flatten() for k, ref in encoded.state_dict.items()])
        weights_report[name] = {"relative_squared_error": (delta.square().sum() / weight_energy).item(),
                                "weight_rmse": delta.square().mean().sqrt().item()}

    save_variant("reconstructed", z)
    print("Starting weight-only refinement", flush=True)
    start = timestamp(device)
    z, trace = optimize(z, args.refine_steps, 0.05, objective)
    times["refinement_s"] = timestamp(device) - start
    save_variant("refined", z)
    supervised = {"status": "skipped", "reason": "No independent experimental training CSV supplied"}
    if training is not None:
        x, y = (torch.from_numpy(a).to(device) for a in training)
        original.to(device)

        def task_loss(latent):
            state = pipe.tokenizer.detokenize(decode_tokens(latent), window.mask,
                                              window.pos, encoded.state_dict)
            params = {k: v.to(device) for k, v in state.items()}
            pred = torch.func.functional_call(original, params, (x,), strict=True).flatten()
            return torch.nn.functional.mse_loss(pred, y)

        start = timestamp(device)
        z, train_trace = optimize(z, args.supervised_steps, 0.001, task_loss)
        times["supervised_s"] = timestamp(device) - start
        save_variant("supervised", z)
        supervised = {"status": "completed", "training_sha256": digest(args.train_csv),
                      "n": len(y), "learning_rate": .001, "steps": args.supervised_steps,
                      "training_mse_C2_before_each_step": train_trace}
    save_json(out / "reconstruction.json", {
        "theta": THETA_REPO, "revision": THETA_REV, "model_sha256": MODEL_SHA,
        "lape_sha256": digest(CONDITIONING), "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__, "wsl-theta": metadata.version("wsl-theta"),
        "cuda_available": torch.cuda.is_available(), "threads": torch.get_num_threads(),
        "latent_shape": list(z.shape), "valid_tokens": int(window.mask.any(1).sum()),
        "refinement": {"steps": args.refine_steps, "learning_rate": .05,
                       "relative_squared_error_before_each_step": trace},
        "supervised": supervised, "weights": weights_report, "timing": times
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theta-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--refine-steps", type=int, default=10)
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--supervised-steps", type=int, default=10)
    reconstruct(parser.parse_args())
