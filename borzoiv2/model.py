"""BorzoiV2: a Borzoi/Flashzoi-style sequence-to-function network with one output head per species dataset.

Input: one-hot DNA, shape [B, 4, 524288], channel order A, C, G, T (N = all zeros), from the genome assembly of the
head you read out (`genome` column of the track table).
Output: the head's tracks at 32 bp resolution, either the central 6144 bins (196,608 bp, the training crop) or the
full 16352-bin window (523,264 bp, used for gene-level scoring).

Architecture, in order:
  conv_dna          Conv(4 -> 768, k=15) + max-pool 2
  res_tower         5 stages of [ConvBlock(k=5) (+ max-pool 2 in stages 1-4), residual ConvBlock]
                    768 -> 960 -> 1152 -> 1344 -> 1536 channels, 32 bp per position
  unet1             max-pool 2 + ConvBlock(k=5), 64 bp
  transformer       max-pool 2 -> 4096 tokens of 128 bp, 8 pre-norm blocks, RoPE;
                    blocks 1-4 standard attention, blocks 5-8 differential attention
  U-net decoder     two upsampling steps with skip connections back to 32 bp
  shared head       ConvBlock(1536 -> 1920) + GELU
  output heads      one 1x1 conv per species dataset, in fp32: `human_head`, `mouse_head`, `ms_heads.<name>`;
                    softplus, except the human Fiber-seq rows (fraction accessible), which use a sigmoid

All norms are GroupNorm(32) and all non-depthwise convolutions are weight-standardized (BiT style, with a learned
per-channel gain). Module and parameter names follow borzoi-pytorch and the training checkpoints, so their weights
load unchanged (the heads are cut to their supervised rows).

Precision: every number we report was computed on a GPU under bf16 autocast, which is also how the models were
trained. The attention uses the flash SDPA kernel whenever the inputs are fp16/bf16 on CUDA; other settings fall
back to PyTorch's default SDPA dispatch.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention import SDPBackend, sdpa_kernel

# Output head name -> key in `ms_heads` for the multispecies heads whose name would clash ("mouse" is Borzoi's
# original mouse head; the additional mouse dataset is "mouse_ms").
_MS_KEY = {"mouse_ms": "mouse"}


@dataclass
class BorzoiV2Config:
    seq_len: int = 524_288
    bin_size: int = 32
    center_bins: int = 6144          # training crop; also the bins the head norm takes its statistics from
    full_bins: int = 16_352          # whole window minus 16 bins on each side
    stem_channels: int = 768
    tower_channels: tuple = (768, 960, 1152, 1344, 1536)
    dim: int = 1536
    depth: int = 8
    heads: int = 8
    diff_attention_layers: tuple = (5, 6, 7, 8)   # 1-based block indices
    head_channels: int = 1920
    output_heads: dict = field(default_factory=lambda: {"human": 4316})   # head name -> number of tracks
    gn_groups: int = 32
    gn_eps: float = 1e-3
    ws_eps: float = 1e-6
    rotary_dim: int = 128
    rotary_base: float = 20_000.0
    dropout: float = 0.1
    attn_dropout: float = 0.05
    extra: dict = field(default_factory=dict)     # provenance; not used by the model

    @classmethod
    def from_json(cls, path) -> "BorzoiV2Config":
        raw = json.loads(Path(path).read_text())
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        for key in ("tower_channels", "diff_attention_layers"):
            if key in known:
                known[key] = tuple(known[key])
        known.setdefault("extra", {}).update({k: v for k, v in raw.items() if k not in cls.__dataclass_fields__})
        return cls(**known)

    def to_json(self, path) -> None:
        d = asdict(self)
        extra = d.pop("extra")
        Path(path).write_text(json.dumps({**d, **extra}, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------
# Convolutions
# ---------------------------------------------------------------------------------------------

class WSConv1d(nn.Conv1d):
    """Conv1d with scaled weight standardization: each output filter is centred, scaled to unit
    variance times 1/fan_in, and multiplied by a learned gain (`ws_gain`)."""

    def __init__(self, *args, ws_eps: float = 1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        self.ws_eps = ws_eps
        self.ws_gain = nn.Parameter(torch.ones(self.out_channels))

    def forward(self, x):
        fan_in = self.weight[0].numel()
        var, mean = torch.var_mean(self.weight, dim=(1, 2), keepdim=True, unbiased=False)
        w = (self.weight - mean) * torch.rsqrt(var * fan_in + self.ws_eps)
        w = w * self.ws_gain.view(-1, 1, 1)
        return F.conv1d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


def _gelu():
    return nn.GELU(approximate="tanh")


class ConvBlock(nn.Module):
    """GroupNorm -> GELU -> WS conv, optionally followed by max-pool 2."""

    def __init__(self, cin, cout, kernel_size, cfg: BorzoiV2Config, pool=False):
        super().__init__()
        self.norm = nn.GroupNorm(cfg.gn_groups, cin, eps=cfg.gn_eps)
        self.activation = _gelu()
        self.conv_layer = WSConv1d(cin, cout, kernel_size, padding="same", ws_eps=cfg.ws_eps)
        self.pool = pool

    def forward(self, x):
        x = self.conv_layer(self.activation(self.norm(x)))
        return F.max_pool1d(x, kernel_size=2) if self.pool else x


class ResidualConvBlock(nn.Module):
    """x + layer_scale * conv(gelu(norm(x)))."""

    def __init__(self, channels, cfg: BorzoiV2Config, kernel_size=5):
        super().__init__()
        self.norm = nn.GroupNorm(cfg.gn_groups, channels, eps=cfg.gn_eps)
        self.activation = _gelu()
        self.conv_layer = WSConv1d(channels, channels, kernel_size, padding="same", ws_eps=cfg.ws_eps)
        self.layer_scale = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        h = self.conv_layer(self.activation(self.norm(x)))
        return x + self.layer_scale.view(1, -1, 1) * h


class SeparableBlock(nn.Module):
    """Depthwise conv (k=3, plain) -> pointwise WS conv; no norm, no activation."""

    def __init__(self, channels, cfg: BorzoiV2Config):
        super().__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv1d(channels, channels, 3, groups=channels, padding="same", bias=False),
            WSConv1d(channels, channels, 1, ws_eps=cfg.ws_eps),
        )

    def forward(self, x):
        return self.conv_layer(x)


class ConvDna(nn.Module):
    def __init__(self, cfg: BorzoiV2Config):
        super().__init__()
        self.conv_layer = WSConv1d(4, cfg.stem_channels, 15, padding="same", ws_eps=cfg.ws_eps)

    def forward(self, x):
        return F.max_pool1d(self.conv_layer(x), kernel_size=2)


# ---------------------------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------------------------

class RotaryEmbedding(nn.Module):
    """Non-interleaved RoPE on the first `dim` channels of each head (GPT-NeoX layout)."""

    def __init__(self, dim=128, base=20_000.0):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache = None

    def cos_sin(self, n, device, dtype):
        key = (n, device, dtype)
        if self._cache is None or self._cache[0] != key:
            t = torch.arange(n, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
            self._cache = (key, torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype))
        return self._cache[1], self._cache[2]

    def rotate(self, x):
        """x: [b, n, h, d] -> same shape, first `dim` channels rotated."""
        cos, sin = self.cos_sin(x.shape[1], x.device, x.dtype)
        r = self.dim
        cos = torch.cat([cos, cos], dim=-1)[:, None, :]
        sin = torch.cat([sin, sin], dim=-1)[:, None, :]
        x1, x2 = x[..., :r].chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return torch.cat([x[..., :r] * cos + rotated * sin, x[..., r:]], dim=-1)


def _sdpa(q, k, v, dropout_p=0.0, enable_gqa=False):
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, enable_gqa=enable_gqa)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, enable_gqa=enable_gqa)


class Attention(nn.Module):
    """Multi-head attention with RoPE; 8 query heads share 4 key/value heads (head dim 192)."""

    def __init__(self, cfg: BorzoiV2Config):
        super().__init__()
        self.dim, self.heads = cfg.dim, cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.dropout_p = cfg.attn_dropout
        self.rotary_emb = RotaryEmbedding(cfg.rotary_dim, cfg.rotary_base)
        self.mha = nn.ModuleDict({"Wqkv": nn.Linear(cfg.dim, 2 * cfg.dim),
                                  "out_proj": nn.Linear(cfg.dim, cfg.dim)})

    def forward(self, x):
        qkv = self.mha["Wqkv"](x)
        q, kv = qkv[..., :self.dim], qkv[..., self.dim:]
        q = rearrange(q, "b n (h d) -> b n h d", d=self.head_dim)
        kv = rearrange(kv, "b n (two h d) -> b n two h d", two=2, d=self.head_dim)
        q = self.rotary_emb.rotate(q)
        kv = torch.stack([self.rotary_emb.rotate(kv[:, :, 0]), kv[:, :, 1]], dim=2)
        k, v = kv[:, :, 0], kv[:, :, 1]
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))
        out = _sdpa(q, k, v, self.dropout_p if self.training else 0.0, enable_gqa=True)
        return self.mha["out_proj"](rearrange(out, "b h n d -> b n (h d)"))


class DifferentialAttention(nn.Module):
    """Differential attention (Ye et al. 2024): out = (softmax(Q1K1) - lambda * softmax(Q2K2)) V.

    4 differential heads, separate K1/K2, a shared 384-wide V per head, per-head RMS norm and the
    (1 - lambda_init) rescale. The 384-wide value is computed as two 192-wide halves so the flash
    kernel can run it (the paper's FlashDiffAttn_2).
    """

    def __init__(self, cfg: BorzoiV2Config, layer_idx: int):
        super().__init__()
        self.dim = cfg.dim
        self.n_diff = cfg.heads // 2
        self.head_dim = cfg.dim // cfg.heads
        self.v_head_dim = 2 * self.head_dim
        self.q_width = self.k_width = cfg.heads * self.head_dim
        self.dropout_p = cfg.attn_dropout
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_idx - 1))
        self.eps = 1e-5
        self.mha = nn.ModuleDict({
            "Wqkv": nn.Linear(cfg.dim, self.q_width + self.k_width + self.n_diff * self.v_head_dim),
            "out_proj": nn.Linear(self.n_diff * self.v_head_dim, cfg.dim),
        })
        self.rotary_emb = RotaryEmbedding(cfg.rotary_dim, cfg.rotary_base)
        for name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            setattr(self, name, nn.Parameter(torch.zeros(self.n_diff, self.head_dim)))
        self.rms_scale = nn.Parameter(torch.ones(self.v_head_dim))

    def _lambda(self, dtype):
        l1 = torch.sum(self.lambda_q1.float() * self.lambda_k1.float(), dim=-1)
        l2 = torch.sum(self.lambda_q2.float() * self.lambda_k2.float(), dim=-1)
        lam = torch.exp(l1) - torch.exp(l2) + self.lambda_init
        return lam.to(dtype).view(1, self.n_diff, 1, 1)

    def forward(self, x):
        qkv = self.mha["Wqkv"](x)
        q = qkv[..., :self.q_width]
        k = qkv[..., self.q_width:self.q_width + self.k_width]
        v = qkv[..., self.q_width + self.k_width:]
        q = rearrange(q, "b n (h d) -> b n h d", d=self.head_dim)
        k = rearrange(k, "b n (h d) -> b n h d", d=self.head_dim)
        v = rearrange(v, "b n (h d) -> b n h d", d=self.v_head_dim)
        q, k = self.rotary_emb.rotate(q), self.rotary_emb.rotate(k)
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))

        # SDPA head 4i + 2a + c = diff head i, query half a, value half c
        q = q.repeat_interleave(2, dim=1)
        k = k.repeat_interleave(2, dim=1)
        v = (v.unflatten(-1, (2, self.head_dim)).permute(0, 1, 3, 2, 4)
              .repeat(1, 1, 2, 1, 1).flatten(1, 2))
        out = _sdpa(q, k, v, self.dropout_p if self.training else 0.0)
        out = out.unflatten(1, (self.n_diff, 2, 2)).permute(0, 1, 2, 4, 3, 5).flatten(-2)
        out = out[:, :, 0] - self._lambda(out.dtype) * out[:, :, 1]

        rms = torch.sqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(out.dtype)
        out = (out / rms) * self.rms_scale
        out = out * (1.0 - self.lambda_init)
        return self.mha["out_proj"](rearrange(out, "b h n d -> b n (h d)"))


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


def _transformer_block(attn, cfg: BorzoiV2Config):
    d, p = cfg.dim, cfg.dropout
    return nn.Sequential(
        Residual(nn.Sequential(nn.LayerNorm(d, eps=1e-3), attn, nn.Dropout(p))),
        Residual(nn.Sequential(nn.LayerNorm(d, eps=1e-3), nn.Linear(d, 2 * d), nn.Dropout(p), nn.ReLU(),
                               nn.Linear(2 * d, d), nn.Dropout(p))),
    )


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

class BorzoiV2(nn.Module):
    """Sequence -> tracks of one output head. See the module docstring for the layout.

    `forward` returns predictions on the model's squashed training scale; `predict` adds
    reverse-complement averaging and converts back to coverage (`undo_squashed_scale`).
    """

    def __init__(self, config: BorzoiV2Config | None = None, tracks: pl.DataFrame | None = None):
        super().__init__()
        cfg = self.config = config or BorzoiV2Config()
        dim = cfg.dim

        self.conv_dna = ConvDna(cfg)
        tower, cin = [], cfg.stem_channels
        for stage, cout in enumerate(cfg.tower_channels):
            tower.append(ConvBlock(cin, cout, 5, cfg, pool=stage < len(cfg.tower_channels) - 1))
            tower.append(nn.Sequential(ResidualConvBlock(cout, cfg)))
            cin = cout
        self.res_tower = nn.Sequential(*tower)
        self.unet1 = nn.Sequential(nn.Identity(), ConvBlock(cin, dim, 5, cfg))
        self.horizontal_conv0 = ConvBlock(cin, dim, 1, cfg)
        self.horizontal_conv1 = ConvBlock(dim, dim, 1, cfg)
        self.transformer = nn.Sequential(*[
            _transformer_block(DifferentialAttention(cfg, i) if i in cfg.diff_attention_layers
                               else Attention(cfg), cfg)
            for i in range(1, cfg.depth + 1)])
        self.upsampling_unet1 = nn.Sequential(ConvBlock(dim, dim, 1, cfg), nn.Upsample(scale_factor=2))
        self.separable1 = SeparableBlock(dim, cfg)
        self.upsampling_unet0 = nn.Sequential(ConvBlock(dim, dim, 1, cfg), nn.Upsample(scale_factor=2))
        self.separable0 = SeparableBlock(dim, cfg)
        self.final_joined_convs = nn.Sequential(ConvBlock(dim, cfg.head_channels, 1, cfg),
                                                nn.Dropout(cfg.dropout), _gelu())

        heads = dict(cfg.output_heads)
        self.human_head = nn.Conv1d(cfg.head_channels, heads.pop("human"), 1)
        if "mouse" in heads:
            self.mouse_head = nn.Conv1d(cfg.head_channels, heads.pop("mouse"), 1)
        if heads:
            self.ms_heads = nn.ModuleDict({_MS_KEY.get(name, name): nn.Conv1d(cfg.head_channels, n, 1)
                                           for name, n in heads.items()})
        self.set_tracks(tracks)

    # ------------------------------------------------------------------ heads and tracks

    @property
    def head_names(self) -> list[str]:
        return list(self.config.output_heads)

    def output_head(self, head: str) -> nn.Conv1d:
        if head not in self.config.output_heads:
            raise KeyError(f"unknown head {head!r}; this model has {self.head_names}")
        if head == "human":
            return self.human_head
        if head == "mouse":
            return self.mouse_head
        return self.ms_heads[_MS_KEY.get(head, head)]

    def set_tracks(self, tracks: pl.DataFrame | None):
        """Attach the track table (all heads) and derive the per-track tensors each head needs."""
        self.tracks = tracks
        self._meta = {}
        for head, n in self.config.output_heads.items():
            if tracks is None:
                t = None
            else:
                t = tracks.filter(pl.col("head") == head)
                if t["index"].to_list() != list(range(n)):
                    raise ValueError(f"track table rows for head {head!r} must be index 0..{n - 1}")
            self._meta[head] = {
                "sigmoid": torch.zeros(n, dtype=torch.bool) if t is None
                else torch.tensor((t["activation"] == "sigmoid").to_list()),
                "partner": torch.arange(n) if t is None else torch.tensor(t["strand_pair"].to_list()),
                "scale": torch.ones(n) if t is None else torch.tensor(t["scale"].to_list(), dtype=torch.float32),
                "clip_soft": torch.full((n,), float("inf")) if t is None
                else torch.tensor(t["clip_soft"].to_list(), dtype=torch.float32),
                "transform": torch.ones(n) if t is None
                else torch.tensor(t["track_transform"].to_list(), dtype=torch.float32),
                "v2": torch.zeros(n, dtype=torch.bool) if t is None else torch.tensor((t["squash"] == "v2").to_list()),
            }
        self._meta_dev = {}

    def trained_track_mask(self, head: str = "human") -> torch.Tensor:
        """Boolean mask over `head` rows whose weights moved beyond PyTorch's Kaiming-uniform Conv1d init."""
        conv = self.output_head(head)
        k = conv.weight.shape[1] ** -0.5
        w = conv.weight.detach().float().abs().amax(dim=(1, 2))
        b = conv.bias.detach().float().abs()
        return (w > k) | (b > k)

    def head_tracks(self, head: str = "human", trained_only: bool = False) -> pl.DataFrame:
        """The track table of one head; its `index` column indexes that head's output.

        Pass `trained_only=True` to exclude head rows left at untrained Kaiming-uniform init.
        """
        t = self.tracks.filter(pl.col("head") == head)
        if trained_only:
            t = t.filter(pl.Series(self.trained_track_mask(head).cpu().tolist()))
        return t

    def _m(self, head, name, device, idx=None):
        key = (head, name, device)
        if key not in self._meta_dev:
            self._meta_dev[key] = self._meta[head][name].to(device)
        v = self._meta_dev[key]
        return v if idx is None else v[idx]

    # ------------------------------------------------------------------ forward

    def trunk(self, x, full_window=False):
        """One-hot [B, 4, L] -> embeddings [B, 1536, bins] at 32 bp."""
        x = self.conv_dna(x)
        x_unet0 = self.res_tower(x)
        x_unet1 = self.unet1(F.max_pool1d(x_unet0, kernel_size=2))
        x = F.max_pool1d(x_unet1, kernel_size=2)
        x_unet1 = self.horizontal_conv1(x_unet1)
        x_unet0 = self.horizontal_conv0(x_unet0)
        x = self.transformer(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.upsampling_unet1(x)
        x += x_unet1
        x = self.separable1(x)
        x = self.upsampling_unet0(x)
        x += x_unet0
        x = self.separable0(x)
        bins = self.config.full_bins if full_window else self.config.center_bins
        trim = (x.shape[-1] - bins) // 2
        return x[..., trim:trim + bins]

    def shared_head(self, emb):
        """Embeddings [B, 1536, bins] -> head features [B, 1920, bins].

        The GroupNorm that opens it takes its statistics from each sequence's central `center_bins` bins (what it saw
        in training) and applies them to every bin, so the full-window output agrees with the central crop where the
        two overlap.
        """
        block = self.final_joined_convs[0]
        norm = block.norm
        B, C, L = emb.shape
        G = norm.num_groups
        T = min(self.config.center_bins, L)
        c0 = (L - T) // 2
        with torch.autocast(emb.device.type, enabled=False):
            centre = emb[:, :, c0:c0 + T].float().reshape(B, G, -1)
            var, mean = torch.var_mean(centre, dim=-1, unbiased=False)
            rstd = torch.rsqrt(var + norm.eps)
            mean = mean.repeat_interleave(C // G, dim=1)[:, :, None]
            rstd = rstd.repeat_interleave(C // G, dim=1)[:, :, None]
            h = (emb.float() - mean) * rstd
            h = h * norm.weight[:, None] + norm.bias[:, None]
        h = block.conv_layer(block.activation(h))
        return self.final_joined_convs[2](self.final_joined_convs[1](h))

    def head(self, h, head="human", track_idx=None):
        """Head features [B, 1920, bins] -> tracks [B, T, bins] of `head`, in fp32."""
        conv = self.output_head(head)
        with torch.autocast(h.device.type, enabled=False):
            w, b = conv.weight, conv.bias
            sig = self._m(head, "sigmoid", w.device)
            if track_idx is not None:
                idx = torch.as_tensor(track_idx, device=w.device, dtype=torch.long)
                w, b, sig = w[idx], b[idx], sig[idx]
            z = F.conv1d(h.float(), w.float(), b.float())
            return torch.where(sig.view(1, -1, 1), torch.sigmoid(z), F.softplus(z))

    def forward(self, x, head="human", full_window=False, track_idx=None):
        """One-hot [B, 4, 524288] -> [B, T, 6144] (or 16352 with `full_window`), squashed scale."""
        return self.head(self.shared_head(self.trunk(x, full_window)), head, track_idx)

    # ------------------------------------------------------------------ inference helpers

    def undo_squashed_scale(self, y, head="human", track_idx=None, exact=False):
        """Squashed training scale -> coverage, per track.

        Every target was `scale * softclip(f(x))` with f(x) = x**t for Borzoi's original tracks (`squash` 'borzoi')
        and f(x) = (1 + x)**t - 1 for the v2 and multispecies tracks (`squash` 'v2'). With `exact=False` every track
        is inverted with the Borzoi formula, which is what our benchmark numbers used; `exact=True` inverts each
        track with its own formula. The two differ only for RNA tracks with `squash` 'v2'.
        """
        dev = y.device
        idx = None if track_idx is None else torch.as_tensor(track_idx, device=dev, dtype=torch.long)
        scale = self._m(head, "scale", dev, idx).view(1, -1, 1)
        clip = self._m(head, "clip_soft", dev, idx).view(1, -1, 1)
        inv = (1.0 / self._m(head, "transform", dev, idx)).view(1, -1, 1)
        y = y.float() / scale
        y = torch.where(y > clip, (y - clip) ** 2 + clip, y)
        if not exact:
            return y ** inv
        v2 = self._m(head, "v2", dev, idx).view(1, -1, 1)
        return torch.where(v2, (1.0 + y) ** inv - 1.0, y ** inv)

    @torch.no_grad()
    def predict(self, x, head="human", full_window=False, track_idx=None, rc_average=True, unsquash=True,
                exact_inverse=False):
        """Tracks [B, T, bins] of `head`, averaged over the forward and reverse-complement pass.

        On the reverse-complement pass each stranded track is read from its strand partner and the bins are
        mirrored, so both passes describe the forward strand.
        """
        n = self.config.output_heads[head]
        idx = (torch.arange(n, device=x.device) if track_idx is None
               else torch.as_tensor(track_idx, device=x.device, dtype=torch.long))
        y = self(x, head, full_window, idx)
        if rc_average:
            y_rc = self(x.flip(dims=(1, 2)), head, full_window, self._m(head, "partner", x.device, idx)).flip(-1)
            y = (y + y_rc) / 2
        return self.undo_squashed_scale(y, head, idx, exact=exact_inverse) if unsquash else y

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(cls, name_or_path, revision=None, map_location="cpu") -> "BorzoiV2":
        """Load from a local directory or a Hugging Face Hub repo id, e.g. 'johahi/borzoiV2-distilled'.

        The directory holds config.json, tracks.tsv and model.safetensors.
        """
        from safetensors.torch import load_file

        path = Path(name_or_path)
        if not path.is_dir():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(name_or_path), revision=revision))
        cfg = BorzoiV2Config.from_json(path / "config.json")
        model = cls(cfg, load_tracks(path / "tracks.tsv"))
        model.load_state_dict(load_file(str(path / "model.safetensors"), device=str(map_location)), strict=True)
        return model.eval()


TRACK_SCHEMA = {
    "head": pl.String, "index": pl.Int64, "identifier": pl.String, "description": pl.String, "assay": pl.String,
    "track_set": pl.String, "strand": pl.String, "strand_pair": pl.Int64, "scale": pl.Float64,
    "clip_soft": pl.Float64, "track_transform": pl.Float64, "squash": pl.String, "activation": pl.String,
    "genome": pl.String, "source_file": pl.String,
}


def load_tracks(path) -> pl.DataFrame:
    """The track table: one row per output track of every head, in head order."""
    return pl.read_csv(path, separator="\t", schema_overrides=TRACK_SCHEMA)
