"""Tests for unstructured and structured magnitude pruning."""

import torch
from torch import nn

from edge_llm.benchmark import count_parameters
from edge_llm.models import TinyTransformerLM, TransformerConfig
from edge_llm.pruning import (
    compute_sparsity,
    global_unstructured_prune,
    make_pruning_permanent,
    prune_model,
    structured_ln_prune,
    unstructured_l1_prune,
)


def _tiny() -> TinyTransformerLM:
    return TinyTransformerLM(
        TransformerConfig(
            vocab_size=32,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            max_seq_len=16,
        )
    )


def test_l1_unstructured_hits_the_requested_fraction():
    layer = nn.Linear(20, 20, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(400, dtype=torch.float32).view(20, 20) + 1)
    unstructured_l1_prune(layer, amount=0.5)
    assert compute_sparsity(layer) == 0.5
    assert hasattr(layer, "weight_mask")
    make_pruning_permanent(layer)
    assert not hasattr(layer, "weight_mask")
    assert compute_sparsity(layer) == 0.5


def test_structured_ln_zeros_channels():
    layer = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(256, dtype=torch.float32).view(16, 16) + 1)
    structured_ln_prune(layer, amount=0.25, n=2, dim=0)
    assert abs(compute_sparsity(layer) - 0.25) < 1e-8


def test_global_prune_and_permanent_forward_match():
    torch.manual_seed(0)
    model = _tiny()
    assert compute_sparsity(model) == 0.0
    global_unstructured_prune(model, amount=0.4)
    sparsity = compute_sparsity(model)
    assert abs(sparsity - 0.4) < 1e-3
    inputs = torch.randint(0, 32, (2, 6))
    model.eval()
    with torch.no_grad():
        before, _ = model(inputs)
        make_pruning_permanent(model)
        after, _ = model(inputs)
    assert not hasattr(model.lm_head, "weight_mask")
    assert torch.allclose(before, after)
    assert abs(compute_sparsity(model) - 0.4) < 1e-3


def test_prune_model_reports_active_parameters_for_each_method():
    for method in ("global", "l1", "structured"):
        model = _tiny()
        before_active = count_parameters(model, active_only=True)
        stats = prune_model(model, amount=0.25, method=method, make_permanent=True)
        assert stats["model"] is model
        assert stats["sparsity"] > 0.2
        assert stats["active_parameters"] < before_active
        assert stats["active_parameters"] < stats["total_parameters"]
        assert count_parameters(model, active_only=False) == stats["total_parameters"]
        logits, loss = model(torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 4)))
        assert logits.shape == (2, 4, 32)
        assert torch.isfinite(loss)


def test_prune_rejects_bad_arguments():
    model = _tiny()
    try:
        prune_model(model, amount=1.2, method="global")
    except ValueError:
        pass
    else:
        raise AssertionError("expected amount validation to fail")
    try:
        prune_model(_tiny(), amount=0.1, method="mystery")
    except ValueError:
        pass
    else:
        raise AssertionError("expected method validation to fail")
    try:
        global_unstructured_prune(nn.LayerNorm(4), amount=0.1)
    except ValueError:
        return
    raise AssertionError("expected a model without linears to fail")
