#!/usr/bin/env python3
"""Export multiple two-stage DeTransformer ONNX partitions in one run.

The script loads the PyTorch checkpoint once, then exports one Stage 0/Stage 1
pair for every requested split layer. Model files use the naming convention:

    split_05_stage0.onnx
    split_05_stage1.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch

import export_detransformer_stages_onnx_fixed as exporter


def parse_splits(raw: str, total_layers: int) -> List[int]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0 or value >= total_layers:
            raise ValueError(
                f"Every split must be in [1, {total_layers - 1}], got {value}."
            )
        values.append(value)
    values = sorted(set(values))
    if not values:
        raise ValueError("No split points were provided.")
    return values


def export_one(
    full_model,
    config,
    split: int,
    output_dir: Path,
    sequence_length: int,
    opset: int,
) -> dict:
    stage0_path = output_dir / f"split_{split:02d}_stage0.onnx"
    stage1_path = output_dir / f"split_{split:02d}_stage1.onnx"

    stage0 = exporter.Stage0Wrapper(full_model, split).eval()
    stage1 = exporter.Stage1Wrapper(full_model, split).eval()

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (1, sequence_length),
        dtype=torch.long,
    )
    token_type_ids = torch.zeros_like(input_ids)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        hidden_states = stage0(input_ids, token_type_ids, attention_mask)
        reference_mlm, reference_nsp = stage1(hidden_states, attention_mask)

    hidden_states_for_export = hidden_states.detach().clone()
    attention_mask_for_export = attention_mask.detach().clone()

    exporter.export_onnx(
        stage0,
        (input_ids, token_type_ids, attention_mask),
        stage0_path,
        ["input_ids", "token_type_ids", "attention_mask"],
        ["hidden_states"],
        {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "hidden_states": {0: "batch_size", 1: "sequence_length"},
        },
        opset,
    )

    exporter.export_onnx(
        stage1,
        (hidden_states_for_export, attention_mask_for_export),
        stage1_path,
        ["hidden_states", "attention_mask"],
        ["prediction_scores", "nsp_scores"],
        {
            "hidden_states": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "prediction_scores": {0: "batch_size", 1: "sequence_length"},
            "nsp_scores": {0: "batch_size"},
        },
        opset,
    )

    return {
        "split_layer": split,
        "stage0_model": stage0_path.name,
        "stage1_model": stage1_path.name,
        "stage0_bytes": stage0_path.stat().st_size,
        "stage1_bytes": stage1_path.stat().st_size,
        "hidden_shape": list(hidden_states.shape),
        "mlm_shape": list(reference_mlm.shape),
        "nsp_shape": list(reference_nsp.shape),
        "block_boundary": split % 3 == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/candidates"))
    parser.add_argument(
        "--splits",
        default="5,6,7,8,9",
        help="Comma-separated encoder split layers.",
    )
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.sequence_length <= 0 or args.sequence_length > 512:
        raise ValueError("sequence-length must be in [1, 512].")
    if args.checkpoint.is_dir():
        raise IsADirectoryError(
            f"--checkpoint must point to a .pt checkpoint file, not a directory: "
            f"{args.checkpoint}"
        )
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.config.is_file():
        raise FileNotFoundError(f"Config not found: {args.config}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config, full_model = exporter.load_model(args.config, args.checkpoint)
    total_layers = len(full_model.bert.encoder.layers)
    splits = parse_splits(args.splits, total_layers)

    manifest = {
        "model": "DeTransformer/DeBertForPreTraining",
        "total_encoder_layers": total_layers,
        "sequence_length_used_for_export": args.sequence_length,
        "opset": args.opset,
        "candidates": [],
    }

    for split in splits:
        print(f"Exporting split {split}/{total_layers}...", flush=True)
        result = export_one(
            full_model=full_model,
            config=config,
            split=split,
            output_dir=args.output_dir,
            sequence_length=args.sequence_length,
            opset=args.opset,
        )
        manifest["candidates"].append(result)
        print(
            f"  Stage0={result['stage0_bytes'] / 1024**2:.1f} MiB, "
            f"Stage1={result['stage1_bytes'] / 1024**2:.1f} MiB",
            flush=True,
        )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Candidate export completed. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
