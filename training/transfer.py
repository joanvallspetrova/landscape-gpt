"""Expand the Full GPT into the Large GPT before fine-tuning."""

import torch


@torch.no_grad()
def expand_full_model(model, source):
    """Double the width and add layers while preserving the original logits."""
    for name in ("tokens", "rows", "columns"):
        getattr(model, name).weight.copy_(source[f"{name}.weight"].repeat(1, 2))
    source_layers = sum(
        1 for key in source if key.startswith("blocks.") and key.endswith(".attention_norm.weight")
    )
    for index, block in enumerate(model.blocks):
        if index >= source_layers:
            # A zero output makes each new residual block an identity at initialization.
            block.attention.out.weight.zero_()
            block.ff_out.weight.zero_()
            continue
        prefix = f"blocks.{index}."
        for name in ("attention_norm", "ff_norm"):
            getattr(block, name).weight.copy_(source[f"{prefix}{name}.weight"].repeat(2))
        for name, layer, groups in (
            ("attention.qkv", block.attention.qkv, 3),
            ("attention.out", block.attention.out, 1),
            ("gate_and_value", block.gate_and_value, 2),
            ("ff_out", block.ff_out, 1),
        ):
            # Repeat within Q, K, V and within gate/value, so their order stays intact.
            # The input now arrives twice, so halve each duplicated input weight.
            matrices = source[f"{prefix}{name}.weight"].chunk(groups, dim=0)
            layer.weight.copy_(torch.cat([matrix.repeat(2, 2) / 2 for matrix in matrices]))
    # Tied embeddings double the final dot product. Cancel that here.
    model.norm.weight.copy_(source["norm.weight"].repeat(2) / 2)
