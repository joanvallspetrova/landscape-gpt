"""A learned image tokenizer and a GPT that predicts its tokens."""

import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Preset:
    size: int
    image_width: int
    width: int
    heads: int
    layers: int
    tokenizer_steps: int
    gpt_steps: int
    tokenizer_batch: int
    gpt_batch: int
    gpt_accumulation: int
    tokenizer_accumulation: int = 1


PRESETS = {
    "mini": Preset(
        size=32, image_width=32, width=128, heads=4, layers=4,
        tokenizer_steps=600, gpt_steps=1200,
        tokenizer_batch=16, gpt_batch=16, gpt_accumulation=1,
    ),
    "full": Preset(
        size=96, image_width=64, width=384, heads=6, layers=10,
        tokenizer_steps=8000, gpt_steps=16000,
        tokenizer_batch=12, gpt_batch=4, gpt_accumulation=4,
    ),
    "large": Preset(
        size=192, image_width=64, width=768, heads=12, layers=14,
        tokenizer_steps=8000, gpt_steps=6000,
        tokenizer_batch=8, gpt_batch=1, gpt_accumulation=2,
    ),
}
IMAGE_SIZES = (32, 64, 96, 128, 160, 192)
COMPLETION_DIRECTIONS = ("right", "bottom")


def preset_for(name, size):
    if type(size) is not int or size not in IMAGE_SIZES:
        raise ValueError(f"Unsupported image size: {size}. Choose one of {IMAGE_SIZES}.")
    base = PRESETS[name]

    def microbatch(batch):
        # Reduce the images held in memory as image area grows. A divisor
        # keeps the number of images in each optimizer update consistent.
        limit = min(batch, max(1, batch * base.size**2 // size**2))
        return max(count for count in range(1, limit + 1) if batch % count == 0)

    tokenizer_batch, gpt_batch = microbatch(base.tokenizer_batch), microbatch(base.gpt_batch)
    return replace(
        base, size=size, tokenizer_batch=tokenizer_batch, gpt_batch=gpt_batch,
        tokenizer_accumulation=base.tokenizer_batch // tokenizer_batch,
        gpt_accumulation=base.gpt_batch * base.gpt_accumulation // gpt_batch,
    )


def checkpoint_size(identity):
    # Older checkpoints used the preset's original fixed image size.
    return identity.get("size", PRESETS[identity["preset"]].size)


def checkpoint_direction(identity):
    return identity.get("direction", "bottom")


def completion_order(images, direction):
    # Changing the spatial scan order puts left before right, while keeping
    # the same tokenizer shapes and causal GPT sequence.
    return images.transpose(-2, -1) if direction == "right" else images


class ResidualConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, image):
        return image + self.net(image)


class ImageTokenizer(nn.Module):
    """Compress RGB to one discrete token per 4×4 area and decode it back."""

    levels = (7, 7, 5, 5)
    vocab_size = math.prod(levels)
    stride = 4

    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, stride=2, padding=1), ResidualConv(width),
            nn.Conv2d(width, width, 4, stride=2, padding=1),
            ResidualConv(width), ResidualConv(width),
            nn.Conv2d(width, len(self.levels), 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(len(self.levels), width, 3, padding=1),
            ResidualConv(width), ResidualConv(width),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(width, width, 3, padding=1),
            ResidualConv(width),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1),
            nn.Sigmoid(),
        )
        self.register_buffer("radii", torch.tensor([n // 2 for n in self.levels])[None, :, None, None])
        self.register_buffer("radices", torch.tensor(self.levels)[None, :, None, None])
        self.register_buffer("strides", torch.tensor([math.prod(self.levels[:i]) for i in range(len(self.levels))])[None, :, None, None])

    def quantize(self, image):
        latent = self.encoder(image).float()
        bounded = latent.tanh() * self.radii
        rounded = bounded.round()
        # Rounding is used in the forward pass. The straight-through gradient
        # lets the encoder learn which continuous features to put near each bin.
        discrete = bounded + (rounded - bounded).detach()
        digits = rounded.detach().long() + self.radii
        ids = (digits * self.strides).sum(dim=1)
        return discrete / self.radii, ids

    def forward(self, image):
        quantized, ids = self.quantize(image)
        return self.decoder(quantized), ids

    def decode_ids(self, ids):
        # Undo mixed-radix encoding, like recovering digits from an integer.
        digits = (ids[:, None] // self.strides) % self.radices
        return self.decoder((digits - self.radii).float() / self.radii)

    def encode_image(self, image, direction="bottom"):
        # Encode each half independently. Otherwise a receptive field near the
        # middle could leak information about the hidden half into the prompt.
        visible, missing = completion_order(image, direction).chunk(2, dim=2)
        return torch.cat((self.quantize(visible)[1], self.quantize(missing)[1]), dim=1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, past=None, cache=False):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_width).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        # During training/prefill each position sees its prefix. During cached
        # decoding there is just one query and all stored keys are already past.
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        return self.out(attended.transpose(1, 2).reshape(batch, length, width)), (k, v) if cache else None


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        hidden = 8 * width // 3
        self.attention_norm = nn.RMSNorm(width)
        self.attention = Attention(width, heads)
        self.ff_norm = nn.RMSNorm(width)
        self.gate_and_value = nn.Linear(width, 2 * hidden, bias=False)
        self.ff_out = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, past=None, cache=False):
        attention, state = self.attention(self.attention_norm(x), past, cache)
        x = x + self.dropout(attention)
        gate, value = self.gate_and_value(self.ff_norm(x)).chunk(2, dim=-1)
        x = x + self.dropout(self.ff_out(F.silu(gate) * value))
        return x, state


class LandscapeGPT(nn.Module):
    def __init__(self, preset):
        super().__init__()
        self.side = preset.size // ImageTokenizer.stride
        self.bos = ImageTokenizer.vocab_size
        self.tokens = nn.Embedding(self.bos + 1, preset.width)
        self.rows = nn.Embedding(self.side, preset.width)
        self.columns = nn.Embedding(self.side, preset.width)
        self.blocks = nn.ModuleList(Block(preset.width, preset.heads) for _ in range(preset.layers))
        self.norm = nn.RMSNorm(preset.width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # The residual path gets smaller initial updates as depth increases.
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, std=0.02 / math.sqrt(2 * preset.layers))
            nn.init.normal_(block.ff_out.weight, std=0.02 / math.sqrt(2 * preset.layers))

    def forward(self, ids, past=None, cache=False):
        if past is not None and ids.shape[1] != 1:
            raise ValueError("Cached decoding accepts one new token at a time.")
        start = 0 if past is None else past[0][0].shape[-2]
        positions = torch.arange(start, start + ids.shape[1], device=ids.device)
        x = self.tokens(ids) + self.rows(positions // self.side) + self.columns(positions % self.side)
        states = []
        for index, block in enumerate(self.blocks):
            x, state = block(x, None if past is None else past[index], cache)
            states.append(state)
        # Share the input and output embedding. BOS can be read but never predicted.
        return F.linear(self.norm(x), self.tokens.weight[:-1]), states if cache else None

    def completion_loss(self, targets):
        bos = targets.new_full((targets.shape[0], 1), self.bos)
        inputs = torch.cat((bos, targets[:, :-1]), dim=1)
        logits, _ = self(inputs)
        # Train on the same task as the demo. Earlier positions provide context,
        # while the loss scores predictions for the hidden half.
        hidden = targets.shape[1] // 2
        logits = logits[:, hidden:].reshape(-1, self.bos)
        expected = targets[:, hidden:].reshape(-1)
        return F.cross_entropy(logits, expected), (logits.detach().argmax(dim=-1) == expected).float().mean()

    @torch.inference_mode()
    def sample(self, prefix, temperature, top_k, generator):
        bos = prefix.new_full((prefix.shape[0], 1), self.bos)
        logits, past = self(torch.cat((bos, prefix), dim=1), cache=True)
        remaining = self.side ** 2 - prefix.shape[1]
        completion = []
        for step in range(remaining):
            values, ids = (logits[:, -1].float() / temperature).topk(top_k, dim=-1)
            selected = values.softmax(dim=-1).multinomial(1, generator=generator)
            token = ids.gather(-1, selected)
            completion.append(token)
            if step + 1 < remaining:
                logits, past = self(token, past=past, cache=True)
        return torch.cat(completion, dim=1)
