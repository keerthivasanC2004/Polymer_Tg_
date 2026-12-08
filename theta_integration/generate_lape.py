"""Regenerate custom LAPE locally using the original Qwen producer."""
import argparse
from pathlib import Path

from safetensors.torch import save_file
import torch
from transformers import AutoModel, AutoTokenizer
from theta.lape import LAPE_CONFIG, LAYER_PROMPT, layer_string

from .model import FingerprintDNN, select_device


@torch.inference_mode()
def generate(output, device):
    producer = LAPE_CONFIG["tokenizer_id"]
    revision = LAPE_CONFIG["tokenizer_revision"]
    keys = FingerprintDNN().state_dict()
    prompts = [LAYER_PROMPT + layer_string(k, tuple(v.shape)) for k, v in keys.items()]
    tokenizer = AutoTokenizer.from_pretrained(producer, revision=revision, padding_side="right")
    model = AutoModel.from_pretrained(producer, revision=revision, dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to(device).eval()
    batch = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    hidden = model(**batch, use_cache=False).last_hidden_state
    last_token = batch.attention_mask.sum(dim=1) - 1
    prefix = hidden[torch.arange(len(keys), device=device), last_token, :512].float()
    vectors = torch.nn.functional.normalize(prefix, dim=-1).cpu().contiguous()
    save_file(dict(zip(keys, vectors.unbind(), strict=True)), str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    generate(args.output, select_device(args.device))
