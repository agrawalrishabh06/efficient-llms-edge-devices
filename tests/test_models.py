"""Tests for TinyTransformerLM and the synthetic sequence helper."""

import torch

import edge_llm
from edge_llm.models import (
    TinyTransformerLM,
    TransformerConfig,
    make_synthetic_sequences,
    set_seed,
)


def test_version_and_exports():
    assert edge_llm.__version__ == "0.1.0"
    for name in (
        "TinyTransformerLM",
        "prune_model",
        "quantize_model_int8",
        "distill_student",
        "EdgeCompressionPipeline",
        "PUBLISHED_ICMLAS_2025_ABSTRACT",
    ):
        assert hasattr(edge_llm, name)


def test_config_validation():
    TransformerConfig()
    try:
        TransformerConfig(d_model=30, n_heads=4)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("expected invalid head configuration to fail")


def test_forward_shapes_loss_and_grad():
    set_seed(0)
    config = TransformerConfig(
        vocab_size=16,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )
    model = TinyTransformerLM(config)
    inputs, targets = make_synthetic_sequences(4, 8, config.vocab_size, seed=0)
    logits, loss = model(inputs, targets)
    assert logits.shape == (4, 8, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.lm_head.weight.grad is not None


def test_causal_mask_hides_future_tokens():
    set_seed(1)
    config = TransformerConfig(
        vocab_size=20,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=16,
    )
    model = TinyTransformerLM(config).eval()
    left = torch.randint(0, config.vocab_size, (2, 8))
    right = left.clone()
    right[:, 4:] = (right[:, 4:] + 5) % config.vocab_size
    with torch.no_grad():
        logits_left, _ = model(left)
        logits_right, _ = model(right)
    assert torch.allclose(logits_left[:, :4], logits_right[:, :4], atol=1e-5)


def test_sequence_length_is_checked():
    model = TinyTransformerLM(TransformerConfig(max_seq_len=4, d_model=16, n_heads=4, d_ff=32))
    too_long = torch.zeros(1, 5, dtype=torch.long)
    try:
        model(too_long)
    except ValueError as exc:
        assert "max_seq_len" in str(exc)
    else:
        raise AssertionError("expected a sequence-length error")


def test_synthetic_sequences_are_deterministic_and_arithmetic():
    first, first_targets = make_synthetic_sequences(6, 5, 11, seed=4, pattern="arithmetic")
    second, _ = make_synthetic_sequences(6, 5, 11, seed=4, pattern="arithmetic")
    assert torch.equal(first, second)
    assert torch.all((first + 1) % 11 == first_targets)
    random_a, _ = make_synthetic_sequences(8, 4, 50, seed=1, pattern="random")
    random_b, _ = make_synthetic_sequences(8, 4, 50, seed=1, pattern="random")
    random_c, _ = make_synthetic_sequences(8, 4, 50, seed=2, pattern="random")
    assert torch.equal(random_a, random_b)
    assert not torch.equal(random_a, random_c)
    try:
        make_synthetic_sequences(1, 1, 8, pattern="nope")
    except ValueError:
        return
    raise AssertionError("expected an unknown pattern to fail")


def test_init_is_seeded():
    set_seed(7)
    first = TinyTransformerLM(TransformerConfig(d_model=16, n_heads=4, n_layers=1, d_ff=32))
    set_seed(7)
    second = TinyTransformerLM(TransformerConfig(d_model=16, n_heads=4, n_layers=1, d_ff=32))
    assert torch.equal(first.lm_head.weight, second.lm_head.weight)
