#!/usr/bin/env python3
"""Export a two-stage DeTransformer ONNX partition.

Stage 0: embeddings + encoder layers [0, split_layer)
Stage 1: encoder layers [split_layer, 12) + pooler + MLM/NSP heads
"""

import argparse
import inspect
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn

import modeling_split_cpu as modeling


def clean_state_dict(state_dict):
    return {
        name[7:] if name.startswith("module.") else name: tensor
        for name, tensor in state_dict.items()
    }


def load_model(config_path: Path, checkpoint_path: Path):
    config = modeling.DeBertConfig.from_json_file(str(config_path))
    model = modeling.DeBertForPreTraining(
        config,
        sequence_output_is_dense=False,
    )
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if "model" not in checkpoint:
        raise KeyError("The checkpoint does not contain a 'model' entry.")

    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=True)
    model.to("cpu")
    model.eval()
    return config, model


def make_extended_attention_mask(attention_mask: torch.Tensor, dtype: torch.dtype):
    extended = attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=dtype)
    return (1.0 - extended) * -10000.0


def run_encoder_layers(
    hidden_states,
    attention_mask: torch.Tensor,
    layers: Iterable[nn.Module],
    division: int,
):
    for layer in layers:
        if isinstance(layer, modeling.BertLayer):
            hidden_states = torch.cat(hidden_states, dim=-1)
            hidden_states = layer(hidden_states, attention_mask)
            hidden_states = list(torch.chunk(hidden_states, division, dim=-1))
        else:
            hidden_states = layer(hidden_states, attention_mask)
    return hidden_states


class Stage0Wrapper(nn.Module):
    def __init__(self, full_model, split_layer: int):
        super().__init__()
        self.embeddings = full_model.bert.embeddings
        self.layers = nn.ModuleList(
            list(full_model.bert.encoder.layers[:split_layer])
        )
        self.division = full_model.bert.debert_division

    def forward(self, input_ids, token_type_ids, attention_mask):
        extended_mask = make_extended_attention_mask(
            attention_mask,
            self.embeddings.word_embeddings.weight.dtype,
        )
        embedding_output = self.embeddings(input_ids, token_type_ids)
        hidden_states = list(
            torch.chunk(embedding_output, self.division, dim=-1)
        )
        hidden_states = [tensor.transpose(0, 1) for tensor in hidden_states]
        hidden_states = run_encoder_layers(
            hidden_states,
            extended_mask,
            self.layers,
            self.division,
        )
        hidden_states = [
            tensor.transpose(0, 1).contiguous()
            for tensor in hidden_states
        ]
        return torch.cat(hidden_states, dim=-1)


class Stage1Wrapper(nn.Module):
    def __init__(self, full_model, split_layer: int):
        super().__init__()
        self.layers = nn.ModuleList(
            list(full_model.bert.encoder.layers[split_layer:])
        )
        self.pooler = full_model.bert.pooler
        self.cls = full_model.cls
        self.division = full_model.bert.debert_division
        self.mask_dtype = full_model.bert.embeddings.word_embeddings.weight.dtype

    def forward(self, hidden_states, attention_mask):
        extended_mask = make_extended_attention_mask(
            attention_mask,
            self.mask_dtype,
        )
        hidden_states = hidden_states.transpose(0, 1)
        hidden_states = list(
            torch.chunk(hidden_states, self.division, dim=-1)
        )
        hidden_states = run_encoder_layers(
            hidden_states,
            extended_mask,
            self.layers,
            self.division,
        )
        hidden_states = [
            tensor.transpose(0, 1).contiguous()
            for tensor in hidden_states
        ]
        sequence_output = torch.cat(hidden_states, dim=-1)
        pooled_output = self.pooler(sequence_output)
        prediction_scores, nsp_scores = self.cls(
            sequence_output,
            pooled_output,
            None,
        )
        return prediction_scores, nsp_scores


def export_onnx(module, inputs: Sequence[torch.Tensor], output_path: Path,
                input_names, output_names, dynamic_axes, opset: int):
    kwargs = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset,
        "do_constant_folding": True,
        "export_params": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, tuple(inputs), str(output_path), **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("debert_4blocks_3072.json"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints_DeBert_4_blocks_3072_size_ckpt_7038.pt"),
    )
    parser.add_argument("--stage0", type=Path, default=Path("detransformer_stage0.onnx"))
    parser.add_argument("--stage1", type=Path, default=Path("detransformer_stage1.onnx"))
    parser.add_argument("--split_layer", type=int, default=6)
    parser.add_argument("--sequence_length", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    config, model = load_model(args.config, args.checkpoint)
    total_layers = len(model.bert.encoder.layers)
    if args.split_layer <= 0 or args.split_layer >= total_layers:
        raise ValueError(
            f"split_layer must be in [1, {total_layers - 1}], got {args.split_layer}."
        )

    # A block-boundary split is recommended for this D-D-B structure.
    if args.split_layer % 3 != 0:
        print(
            "Warning: split_layer is not at a complete D-D-B block boundary. "
            "The export is still valid, but the boundary is less convenient."
        )

    stage0 = Stage0Wrapper(model, args.split_layer).eval()
    stage1 = Stage1Wrapper(model, args.split_layer).eval()

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (1, args.sequence_length),
        dtype=torch.long,
    )
    token_type_ids = torch.zeros_like(input_ids)
    attention_mask = torch.ones_like(input_ids)

    # Use no_grad rather than inference_mode here. Tensors created inside
    # inference_mode are special inference tensors and cannot be reused as
    # tracing inputs by the legacy ONNX exporter, which may enable autograd
    # internally while tracing Stage 1.
    with torch.no_grad():
        hidden_states = stage0(input_ids, token_type_ids, attention_mask)
        reference_mlm, reference_nsp = stage1(hidden_states, attention_mask)

    # Materialize ordinary detached tensors for ONNX tracing. This keeps the
    # Stage 1 example inputs independent from the reference forward graph.
    hidden_states_for_export = hidden_states.detach().clone()
    attention_mask_for_export = attention_mask.detach().clone()

    export_onnx(
        stage0,
        (input_ids, token_type_ids, attention_mask),
        args.stage0,
        ["input_ids", "token_type_ids", "attention_mask"],
        ["hidden_states"],
        {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "hidden_states": {0: "batch_size", 1: "sequence_length"},
        },
        args.opset,
    )

    export_onnx(
        stage1,
        (hidden_states_for_export, attention_mask_for_export),
        args.stage1,
        ["hidden_states", "attention_mask"],
        ["prediction_scores", "nsp_scores"],
        {
            "hidden_states": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "prediction_scores": {0: "batch_size", 1: "sequence_length"},
            "nsp_scores": {0: "batch_size"},
        },
        args.opset,
    )

    print(f"Stage 0 export completed: {args.stage0}")
    print(f"Stage 0 size: {args.stage0.stat().st_size / 1024**2:.1f} MB")
    print(f"Stage 0 output shape: {tuple(hidden_states.shape)}")
    print(f"Stage 1 export completed: {args.stage1}")
    print(f"Stage 1 size: {args.stage1.stat().st_size / 1024**2:.1f} MB")
    print(f"Reference MLM shape: {tuple(reference_mlm.shape)}")
    print(f"Reference NSP shape: {tuple(reference_nsp.shape)}")


if __name__ == "__main__":
    main()
