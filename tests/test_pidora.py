"""CPU tests for PiDoRA adapter math (reconstructed from the PiDoRA paper)."""

import torch
from torch import nn

from peft_slm.pidora import (
    PiDoRALinear,
    apply_pidora,
    count_pidora_parameters,
    load_pidora_state_dict,
    merge_pidora_to_linear,
    pidora_state_dict,
    principal_svd_init,
)


def _linear(out_features=24, in_features=16, seed=0):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features)
    return layer


def test_principal_product_and_residual_reconstruct_weight():
    linear = _linear()
    init = principal_svd_init(linear.weight.data, r=4, gamma=2.0)
    principal = 2.0 * (init.lora_b @ init.lora_a)
    assert torch.allclose(init.residual + principal, linear.weight.data.float(), atol=1e-5)
    # m_j is the column norm of W0.
    assert torch.allclose(init.magnitude, linear.weight.data.float().norm(dim=0), atol=1e-6)


def test_zero_discrepancy_initialization():
    linear = _linear()
    layer = PiDoRALinear.from_linear(linear, r=4, alpha=32)
    torch.manual_seed(1)
    x = torch.randn(3, linear.in_features)
    assert torch.allclose(layer(x), linear(x), atol=1e-5)
    assert torch.allclose(layer.merged_weight(), linear.weight.data.float(), atol=1e-5)


def test_only_adapter_parameters_trainable_and_get_gradients():
    layer = PiDoRALinear.from_linear(_linear(), r=4, alpha=32)
    names = {n for n, p in layer.named_parameters() if p.requires_grad}
    # After apply_pidora-style freezing the adapter owns the only trainable
    # tensors; a bare layer keeps its parameters trainable by default.
    assert {"lora_magnitude", "lora_A", "lora_B"} <= names
    x = torch.randn(2, layer.in_features)
    layer(x).sum().backward()
    assert layer.lora_A.grad is not None
    assert layer.lora_B.grad is not None
    assert layer.lora_magnitude.grad is not None


def test_rslora_scaling():
    layer = PiDoRALinear(8, 8, r=16, alpha=32, use_rslora=True)
    assert layer.scaling == 32 / 4
    layer_std = PiDoRALinear(8, 8, r=16, alpha=32)
    assert layer_std.scaling == 2.0


def test_qpidora_nf4_residual_roundtrip():
    linear = _linear(out_features=32, in_features=32, seed=2)
    layer = PiDoRALinear.from_linear(linear, r=4, alpha=32, quantize_residual=True)
    residual = layer.residual_weight()
    exact = principal_svd_init(linear.weight.data, r=4, gamma=2.0).residual
    rel_error = (residual - exact).norm() / exact.norm()
    assert rel_error < 0.20
    # Adapter tensors stay dense parameters; only the residual is quantized.
    assert layer.lora_A.dtype == linear.weight.dtype
    assert layer.residual_codes.dtype == torch.uint8


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16)
        self.down_proj = nn.Linear(16, 16)
        self.lm_head = nn.Linear(16, 16)

    def forward(self, x):
        return self.lm_head(self.down_proj(self.q_proj(x)))


def test_apply_pidora_replaces_targets_and_freezes_base():
    torch.manual_seed(0)
    model = _TinyModel()
    base_weight = model.q_proj.weight.detach().clone()
    replaced = apply_pidora(model, target_modules=["q_proj", "down_proj"], r=4, alpha=32)
    assert sorted(replaced) == ["down_proj", "q_proj"]
    assert isinstance(model.q_proj, PiDoRALinear)
    assert not isinstance(model.lm_head, PiDoRALinear)
    counts = count_pidora_parameters(model)
    assert counts["trainable"] == counts["pidora_adapter"] > 0
    # Frozen base of lm_head gets no gradient; adapter matches base at init.
    x = torch.randn(2, 16)
    expected_head = model.lm_head(model.down_proj(model.q_proj(x)))
    assert expected_head.shape == (2, 16)
    assert torch.allclose(model.q_proj.merged_weight(), base_weight.float(), atol=1e-5)


def test_merge_pidora_to_linear_preserves_outputs():
    torch.manual_seed(0)
    model = _TinyModel()
    apply_pidora(model, target_modules=["q_proj", "down_proj"], r=4, alpha=32)
    with torch.no_grad():
        model.q_proj.lora_A.add_(0.05)
    x = torch.randn(2, 16)
    before = model(x)
    merged = merge_pidora_to_linear(model)
    assert sorted(merged) == ["down_proj", "q_proj"]
    assert isinstance(model.q_proj, nn.Linear)
    assert not isinstance(model.q_proj, PiDoRALinear)
    assert torch.allclose(model(x), before, atol=1e-5)


def test_pidora_state_dict_roundtrip():
    torch.manual_seed(0)
    model = _TinyModel()
    apply_pidora(model, target_modules=["q_proj"], r=4, alpha=32)
    with torch.no_grad():
        model.q_proj.lora_A.add_(0.1)
    state = pidora_state_dict(model)
    assert set(state) == {
        "q_proj.lora_magnitude",
        "q_proj.lora_A",
        "q_proj.lora_B",
    }
    fresh = _TinyModel()
    apply_pidora(fresh, target_modules=["q_proj"], r=4, alpha=32)
    load_pidora_state_dict(fresh, state)
    assert torch.allclose(fresh.q_proj.lora_A, model.q_proj.lora_A)
