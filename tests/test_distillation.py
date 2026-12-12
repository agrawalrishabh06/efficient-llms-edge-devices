"""Tests for temperature-scaled distillation."""

import copy

import torch
from torch.nn import functional as F

from edge_llm.distillation import DistillationConfig, DistillationLoss, distill_student
from edge_llm.models import TinyTransformerLM, TransformerConfig, make_synthetic_sequences, set_seed


def _pair(seed: int = 0):
    config = TransformerConfig(
        vocab_size=16,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )
    set_seed(seed)
    teacher = TinyTransformerLM(config)
    set_seed(seed + 1)
    student = TinyTransformerLM(config)
    inputs, targets = make_synthetic_sequences(64, 8, config.vocab_size, seed=seed)
    return teacher, student, inputs, targets


def test_distillation_loss_matches_hard_and_soft_terms():
    torch.manual_seed(0)
    student_logits = torch.randn(2, 3, 5)
    teacher_logits = torch.randn(2, 3, 5)
    targets = torch.randint(0, 5, (2, 3))
    hard = DistillationLoss(temperature=3.0, alpha=0.0)
    assert torch.allclose(
        hard(student_logits, teacher_logits, targets),
        F.cross_entropy(student_logits.reshape(-1, 5), targets.reshape(-1)),
    )
    soft = DistillationLoss(temperature=3.0, alpha=1.0)
    temperature = 3.0
    expected = F.kl_div(
        F.log_softmax(student_logits.reshape(-1, 5) / temperature, dim=-1),
        F.softmax(teacher_logits.reshape(-1, 5) / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)
    assert torch.allclose(soft(student_logits, teacher_logits, targets), expected)
    identical = DistillationLoss(temperature=2.0, alpha=1.0)
    assert identical(student_logits, student_logits, targets).item() < 1e-4


def test_distill_student_learns_the_arithmetic_rule_and_is_deterministic():
    teacher, student, inputs, targets = _pair(0)
    teacher_b = copy.deepcopy(teacher)
    student_b = copy.deepcopy(student)
    config = DistillationConfig(
        temperature=2.0,
        alpha=0.0,
        lr=0.05,
        epochs=6,
        batch_size=16,
        seed=0,
    )
    first = distill_student(teacher, student, inputs, targets, config)
    second = distill_student(teacher_b, student_b, inputs, targets, config)
    assert first["loss_curve"] == pytest_approx(second["loss_curve"])
    assert len(first["loss_curve"]) == config.epochs
    assert first["loss_curve"][-1] < first["loss_curve"][0]
    assert first["training_time_s"] >= 0.0
    assert 0.0 <= first["token_accuracy"] <= 1.0
    assert first["perplexity"] > 1.0
    assert first["token_accuracy"] > 0.2


def test_soft_distillation_runs_and_rejects_bad_config():
    teacher, student, inputs, targets = _pair(2)
    result = distill_student(
        teacher,
        student,
        inputs,
        targets,
        DistillationConfig(alpha=1.0, epochs=1, batch_size=32, lr=0.01, seed=2),
    )
    assert len(result["loss_curve"]) == 1
    assert result["final_loss"] == result["loss_curve"][-1]
    try:
        DistillationConfig(alpha=1.5)
    except ValueError:
        return
    raise AssertionError("expected alpha validation to fail")


def pytest_approx(values):
    import pytest

    return pytest.approx(values, rel=1e-5, abs=1e-5)
