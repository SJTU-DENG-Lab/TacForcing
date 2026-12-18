import argparse
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open

from tacforcing.config import TASKS

VIT = "hpt_tokenizer/GelSightMini_image_224_224_3.safetensors"
TRUNK = "hpt_tokenizer/shared_image_chunk_encoder.safetensors"


def download(task):
    name = "put_bottle" if task == "put_bottle_in_shelf" else task
    directory = f"FTP1_UniVTAC_{name}_expert_gsmall_ftp1/19999"
    root = snapshot_download(
        repo_id="MJJJJ1064/ftp1_univtac_finetune",
        revision="620ac69b4fffd2341300cfef1b1d224d56710ed3",
        allow_patterns=[f"{directory}/{file}" for file in (VIT, TRUNK, "model.safetensors")],
    )
    return Path(root) / directory


def layer(weights, source, key, target, norm=False):
    weight = source.get_tensor(f"{key}.weight")
    weights[target + ("_scale" if norm else "_kernel")] = weight if norm else weight.T
    weights[target + "_bias"] = source.get_tensor(f"{key}.bias")


def blocks(weights, source, key, target, depth):
    for i in range(depth):
        for field in ("norm1", "norm2", "attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
            layer(
                weights,
                source,
                f"{key}.blocks.{i}.{field}",
                f"{target}_block_{i}_{field.replace('.', '_')}",
                field.startswith("norm"),
            )


def convert(root, output):
    weights = {}
    with safe_open(str(root / VIT), framework="numpy") as vit:
        weights["patch_embed_kernel"] = vit.get_tensor("vit_encoder.patch_embed.proj.weight").transpose(
            2, 3, 1, 0
        )
        weights["patch_embed_bias"] = vit.get_tensor("vit_encoder.patch_embed.proj.bias")
        for name in ("cls_token", "pos_embed"):
            weights[name] = vit.get_tensor(f"vit_encoder.{name}")
        blocks(weights, vit, "vit_encoder", "t3", 3)
    with safe_open(str(root / TRUNK), framework="numpy") as trunk:
        blocks(weights, trunk, "shared_chunk_encoder", "trunk", 9)
        layer(weights, trunk, "shared_chunk_encoder.norm", "trunk_norm", True)
        layer(weights, trunk, "image_proj", "image_proj")
    with safe_open(str(root / "model.safetensors"), framework="numpy") as model:
        weights["func_area_emb"] = model.get_tensor("hpt_tactile_encoder.func_area_idx_embedding.weight")[:2]
        for index, target in ((0, "unified_ln"), (1, "unified_fc1"), (3, "unified_fc2")):
            layer(weights, model, f"hpt_tactile_encoder.unified_proj.{index}", target, index == 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        np.savez(handle, **weights)


def main():
    parser = argparse.ArgumentParser(description="Extract the task-specific FTP encoder.")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("ckpts/ftp"))
    args = parser.parse_args()
    convert(args.source or download(args.task), args.output / args.task / "ftp_tactile_jax.npz")


if __name__ == "__main__":
    main()
