"""PiDoRA: Principal Directional Weight-Decomposed Low-Rank Adaptation.

Reconstructed from the PiDoRA paper (companion to arXiv:2612.11733):

    W' = m * (V / ||V||_c),        V = W_res + gamma * B @ A

with column-wise magnitude ``m``, low-rank factors ``B``/``A``, and a frozen
spectral residual ``W_res``.  Initialization uses the truncated SVD
``W0 = U_p Sigma_p V_p^T + W_res`` with

    m_j = ||[W0]_{.,j}||_2,
    B0  = U_p (Sigma_p / gamma)^{1/2},
    A0  = (Sigma_p / gamma)^{1/2} V_p^T,

so ``gamma * B0 @ A0`` is the principal part and ``W' == W0`` exactly at
initialization (zero-discrepancy initialization).  Headline runs use
``gamma = alpha / r``; with ``use_rslora=True``, ``gamma = alpha / sqrt(r)``.

Q-PiDoRA stores the frozen residual in 4-bit NormalFloat (NF4) with
double-quantized block scales while ``m``, ``B`` and ``A`` stay in the base
dtype.  The NF4 codec here is a dependency-free PyTorch implementation; on a
GPU training stack the same residual can be swapped for a bitsandbytes 4-bit
tensor without changing the adapter math.

This module depends only on PyTorch so the adapter math can be unit-tested on
CPU without transformers/peft installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "NF4_LEVELS",
    "PiDoRAInit",
    "PiDoRALinear",
    "apply_pidora",
    "count_pidora_parameters",
    "merge_pidora_to_linear",
    "load_pidora_state_dict",
    "pidora_state_dict",
    "principal_svd_init",
    "quantize_nf4",
]

# NF4 codebook from the QLoRA paper (Dettmers et al., 2023).
NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class PiDoRAInit:
    """SVD initialization tensors for one linear layer (all float32)."""

    magnitude: torch.Tensor  # (in_features,)
    lora_b: torch.Tensor  # (out_features, r)
    lora_a: torch.Tensor  # (r, in_features)
    residual: torch.Tensor  # (out_features, in_features)


def _scaling(alpha: float, r: int, use_rslora: bool) -> float:
    if r <= 0:
        raise ValueError(f"rank r must be positive, got {r}")
    return alpha / math.sqrt(r) if use_rslora else alpha / r


def principal_svd_init(
    weight: torch.Tensor,
    r: int,
    gamma: float,
) -> PiDoRAInit:
    """Truncated-SVD initialization for a ``(out, in)`` weight matrix.

    Returns magnitude ``m``, factors ``B``/``A`` with
    ``gamma * B @ A == U_p Sigma_p V_p^T``, and the frozen residual
    ``W_res = W0 - U_p Sigma_p V_p^T``.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D weight, got shape {tuple(weight.shape)}")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    w = weight.detach().float()
    out_features, in_features = w.shape
    r_eff = min(r, out_features, in_features)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    u_p, s_p, vh_p = u[:, :r_eff], s[:r_eff], vh[:r_eff, :]
    # (Sigma_p / gamma)^{1/2}, applied to both factors.
    root = torch.sqrt(s_p / gamma)
    lora_b = u_p * root.unsqueeze(0)
    lora_a = root.unsqueeze(1) * vh_p
    # Pad back to the requested rank if r > min(out, in) (degenerate layers).
    if r_eff < r:
        lora_b = F.pad(lora_b, (0, r - r_eff))
        lora_a = F.pad(lora_a, (0, 0, 0, r - r_eff))
    residual = w - (u_p * s_p.unsqueeze(0)) @ vh_p
    magnitude = w.norm(dim=0)
    return PiDoRAInit(
        magnitude=magnitude,
        lora_b=lora_b,
        lora_a=lora_a,
        residual=residual,
    )


@dataclass
class _NF4Quantized:
    codes: torch.Tensor  # packed uint8, two 4-bit codes per byte
    scale_codes: torch.Tensor  # uint8 (double quant) or float scales
    scale_absmax: torch.Tensor  # per-scale-block absmax (empty if not double quant)
    num_scales: int
    numel: int
    block_size: int
    double_quant: bool


def quantize_nf4(
    weight: torch.Tensor,
    block_size: int = 64,
    double_quant: bool = True,
    scale_block_size: int = 256,
) -> _NF4Quantized:
    """Blockwise NF4 quantization with optional double-quantized scales."""
    flat = weight.detach().reshape(-1).float()
    numel = flat.numel()
    pad = (-numel) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-12)
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=flat.device)
    normalized = blocks / scales.unsqueeze(1)
    codes = torch.argmin((normalized.unsqueeze(-1) - levels).abs(), dim=-1).to(torch.uint8)
    flat_codes = codes.reshape(-1)
    if flat_codes.numel() % 2:
        flat_codes = F.pad(flat_codes, (0, 1))
    packed = (flat_codes[0::2] << 4) | flat_codes[1::2]

    num_scales = scales.numel()
    if double_quant:
        scale_pad = (-num_scales) % scale_block_size
        padded = F.pad(scales, (0, scale_pad)) if scale_pad else scales
        groups = padded.view(-1, scale_block_size)
        scale_absmax = groups.amax(dim=1).clamp_min(1e-12)
        scale_codes = torch.round(groups / scale_absmax.unsqueeze(1) * 255.0).to(torch.uint8)
        scale_codes = scale_codes.reshape(-1)[:num_scales]
    else:
        scale_absmax = torch.empty(0, dtype=torch.float32, device=flat.device)
        scale_codes = scales
    return _NF4Quantized(
        codes=packed,
        scale_codes=scale_codes,
        scale_absmax=scale_absmax,
        num_scales=num_scales,
        numel=numel,
        block_size=block_size,
        double_quant=double_quant,
    )


def _dequantize_scales(quantized: _NF4Quantized, scale_block_size: int = 256) -> torch.Tensor:
    if not quantized.double_quant:
        return quantized.scale_codes.float()
    codes = quantized.scale_codes.float()
    pad = (-quantized.num_scales) % scale_block_size
    if pad:
        codes = F.pad(codes, (0, pad))
    groups = codes.view(-1, scale_block_size)
    scales = groups / 255.0 * quantized.scale_absmax.float().unsqueeze(1)
    return scales.reshape(-1)[: quantized.num_scales]


class PiDoRALinear(nn.Module):
    """Linear layer with PiDoRA (or Q-PiDoRA) adaptation.

    Only ``lora_magnitude``, ``lora_A`` and ``lora_B`` are trainable.  The
    spectral residual is frozen (a buffer, optionally NF4-quantized).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        alpha: float = 32,
        use_rslora: bool = False,
        dropout: float = 0.0,
        quantize_residual: bool = False,
        nf4_block_size: int = 64,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = float(alpha)
        self.use_rslora = use_rslora
        self.quantize_residual = quantize_residual
        self.nf4_block_size = nf4_block_size
        self.scaling = _scaling(self.alpha, r, use_rslora)

        self.lora_magnitude = nn.Parameter(torch.ones(in_features))
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # Frozen residual storage (plain or NF4).  Buffers are registered in
        # _set_residual so state_dict round-trips keep the quantized form.
        self._residual_is_quantized = False
        self.register_buffer("base_residual", torch.zeros(out_features, in_features))

    # -- construction -----------------------------------------------------

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 16,
        alpha: float = 32,
        use_rslora: bool = False,
        dropout: float = 0.0,
        quantize_residual: bool = False,
        nf4_block_size: int = 64,
    ) -> "PiDoRALinear":
        """Build a PiDoRA layer from an existing ``nn.Linear`` (SVD init)."""
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            alpha=alpha,
            use_rslora=use_rslora,
            dropout=dropout,
            quantize_residual=quantize_residual,
            nf4_block_size=nf4_block_size,
            bias=linear.bias is not None,
        )
        init = principal_svd_init(linear.weight.data, r=r, gamma=layer.scaling)
        dtype = linear.weight.dtype
        device = linear.weight.device
        with torch.no_grad():
            layer.lora_magnitude.data = init.magnitude.to(dtype=dtype, device=device)
            layer.lora_A.data = init.lora_a.to(dtype=dtype, device=device)
            layer.lora_B.data = init.lora_b.to(dtype=dtype, device=device)
            if linear.bias is not None:
                layer.bias.data = linear.bias.data.clone()
        layer._set_residual(init.residual.to(dtype=dtype, device=device))
        return layer

    def _set_residual(self, residual: torch.Tensor) -> None:
        if not self.quantize_residual:
            self.base_residual = residual
            self._residual_is_quantized = False
            return
        quantized = quantize_nf4(residual, block_size=self.nf4_block_size)
        # Replace the plain buffer with packed NF4 buffers.
        if "base_residual" in self._buffers:
            del self._buffers["base_residual"]
        self.register_buffer("residual_codes", quantized.codes)
        self.register_buffer("residual_scale_codes", quantized.scale_codes)
        self.register_buffer("residual_scale_absmax", quantized.scale_absmax)
        self._nf4_num_scales = quantized.num_scales
        self._nf4_double_quant = quantized.double_quant
        self._residual_is_quantized = True

    # -- forward math -----------------------------------------------------

    def residual_weight(self) -> torch.Tensor:
        """Frozen spectral residual ``W_res`` in float32 (dequantized if NF4)."""
        if not self._residual_is_quantized:
            return self.base_residual.float()
        quantized = _NF4Quantized(
            codes=self.residual_codes,
            scale_codes=self.residual_scale_codes,
            scale_absmax=self.residual_scale_absmax,
            num_scales=self._nf4_num_scales,
            numel=self.out_features * self.in_features,
            block_size=self.nf4_block_size,
            double_quant=self._nf4_double_quant,
        )
        scales = _dequantize_scales(quantized)
        levels = torch.tensor(
            NF4_LEVELS, dtype=torch.float32, device=self.residual_codes.device
        )
        packed = quantized.codes
        codes = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=packed.device)
        codes[0::2] = packed >> 4
        codes[1::2] = packed & 0x0F
        codes = codes[: scales.numel() * self.nf4_block_size]
        values = levels[codes.long()]
        blocks = values.view(-1, self.nf4_block_size) * scales.unsqueeze(1)
        flat = blocks.reshape(-1)[: quantized.numel]
        return flat.view(self.out_features, self.in_features)

    def merged_weight(self) -> torch.Tensor:
        """Effective adapted weight ``W'`` (float32), as used in forward."""
        v = self.residual_weight() + self.scaling * (
            self.lora_B.float() @ self.lora_A.float()
        )
        col_norm = v.norm(dim=0, keepdim=True).clamp_min(1e-12)
        return self.lora_magnitude.float().unsqueeze(0) * (v / col_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.merged_weight().to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(self.dropout(x), weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:.4g}, "
            f"quantize_residual={self.quantize_residual}"
        )


def _parent_and_leaf(model: nn.Module, qualified_name: str) -> tuple[nn.Module, str]:
    parts = qualified_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_pidora(
    model: nn.Module,
    target_modules: tuple[str, ...] | list[str] | None = None,
    r: int = 16,
    alpha: float = 32,
    use_rslora: bool = False,
    dropout: float = 0.0,
    quantize_residual: bool = False,
) -> list[str]:
    """Replace targeted ``nn.Linear`` layers of ``model`` with PiDoRA layers.

    Freezes every parameter, then unfreezes only the PiDoRA adapter
    parameters.  Returns the qualified names of the replaced layers.
    """
    targets = set(target_modules or DEFAULT_TARGET_MODULES)
    to_replace: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, PiDoRALinear):
            continue
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            to_replace.append(name)

    for name in to_replace:
        parent, leaf = _parent_and_leaf(model, name)
        original = getattr(parent, leaf)
        setattr(
            parent,
            leaf,
            PiDoRALinear.from_linear(
                original,
                r=r,
                alpha=alpha,
                use_rslora=use_rslora,
                dropout=dropout,
                quantize_residual=quantize_residual,
            ),
        )

    for param in model.parameters():
        param.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, PiDoRALinear):
            module.lora_magnitude.requires_grad_(True)
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
    return to_replace


def merge_pidora_to_linear(model: nn.Module) -> list[str]:
    """Replace every PiDoRA layer with a plain ``nn.Linear`` (merged weight).

    The merged layer uses the effective weight ``W'`` from
    :meth:`PiDoRALinear.merged_weight`, so the resulting model is a stock
    Hugging Face model that ``AutoModelForCausalLM`` / the evaluator can load
    without knowing about PiDoRA.  Returns the replaced layer names.
    """
    to_merge = [
        name for name, module in model.named_modules() if isinstance(module, PiDoRALinear)
    ]
    for name in to_merge:
        parent, leaf = _parent_and_leaf(model, name)
        layer = getattr(parent, leaf)
        linear = nn.Linear(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            device=layer.lora_B.device,
            dtype=layer.lora_B.dtype,
        )
        with torch.no_grad():
            linear.weight.data = layer.merged_weight().to(
                dtype=layer.lora_B.dtype, device=layer.lora_B.device
            )
            if layer.bias is not None:
                linear.bias.data = layer.bias.data.clone()
        setattr(parent, leaf, linear)
    return to_merge


def count_pidora_parameters(model: nn.Module) -> dict[str, int]:
    """Trainable / frozen parameter counts for a PiDoRA-adapted model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    adapters = sum(
        m.lora_magnitude.numel() + m.lora_A.numel() + m.lora_B.numel()
        for m in model.modules()
        if isinstance(m, PiDoRALinear)
    )
    return {"trainable": trainable, "total": total, "pidora_adapter": adapters}


def pidora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Trainable PiDoRA tensors only (adapter checkpoint, no frozen residual)."""
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, PiDoRALinear):
            state[f"{name}.lora_magnitude"] = module.lora_magnitude.detach().cpu().clone()
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return state


def load_pidora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load tensors produced by :func:`pidora_state_dict` into a PiDoRA model."""
    modules = dict(model.named_modules())
    with torch.no_grad():
        for key, value in state.items():
            module_name, _, attr = key.rpartition(".")
            module = modules.get(module_name)
            if not isinstance(module, PiDoRALinear):
                raise KeyError(f"no PiDoRA layer named {module_name!r} for key {key!r}")
            param = getattr(module, attr)
            if param.shape != value.shape:
                raise ValueError(
                    f"shape mismatch for {key}: {tuple(param.shape)} vs {tuple(value.shape)}"
                )
            param.data = value.to(device=param.device, dtype=param.dtype)
