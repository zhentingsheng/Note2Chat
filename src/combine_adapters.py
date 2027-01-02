"""Combine the SFT and DPO LoRA adapters into one adapter for Qwen2.5-7B-Instruct.

The DPO adapter is trained on top of a base model into which the SFT adapter has
already been merged, so it cannot be applied to the original base model alone.
The two updates add up:

    W = W_base + s_sft * B_sft A_sft + s_dpo * B_dpo A_dpo
      = W_base + [s_sft * B_sft, s_dpo * B_dpo] [A_sft; A_dpo]

so stacking them along the rank dimension gives a single, exactly equivalent
adapter of rank r_sft + r_dpo (scaling 1) that loads on the original base model.

Usage:
    python src/combine_adapters.py \
        --sft_adapter adapters/<sft_adapter> \
        --dpo_adapter adapters/<dpo_adapter>/output \
        --output adapters/Note2Chat-ST
"""
import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file

UNSUPPORTED = ("use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern")


def load_adapter(path):
    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    used = [key for key in UNSUPPORTED if config.get(key)]
    if used or config.get("bias", "none") != "none":
        raise ValueError(f"{path}: unsupported LoRA options {used or ['bias']}")
    return config, load_file(os.path.join(path, "adapter_model.safetensors"))


def combine(sft_path, dpo_path, output_path, base_model):
    sft_config, sft = load_adapter(sft_path)
    dpo_config, dpo = load_adapter(dpo_path)
    if sft.keys() != dpo.keys():
        raise ValueError("The two adapters do not cover the same modules")

    sft_scale = sft_config["lora_alpha"] / sft_config["r"]
    dpo_scale = dpo_config["lora_alpha"] / dpo_config["r"]

    combined = {}
    for key in sft:
        a, b = sft[key].float(), dpo[key].float()
        if "lora_A" in key:
            combined[key] = torch.cat([a, b], dim=0).contiguous()
        elif "lora_B" in key:
            combined[key] = torch.cat([a * sft_scale, b * dpo_scale], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected tensor {key}")

    rank = sft_config["r"] + dpo_config["r"]
    config = {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": sorted(sft_config["target_modules"]),
        "task_type": "CAUSAL_LM",
    }

    os.makedirs(output_path, exist_ok=True)
    save_file(combined, os.path.join(output_path, "adapter_model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(output_path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved rank-{rank} adapter ({len(combined)} tensors) to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine SFT and DPO LoRA adapters")
    parser.add_argument("--sft_adapter", required=True)
    parser.add_argument("--dpo_adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()
    combine(args.sft_adapter, args.dpo_adapter, args.output, args.base_model)
