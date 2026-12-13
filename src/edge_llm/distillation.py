"""Temperature-scaled knowledge distillation for a compact student LM.

The training loop is a local CPU reference on synthetic sequences. A short run
here does not reproduce the IEEE ICMLAS 2025 abstract result (250 MB student,
training time halved from 30 hours to 15 hours, 85.0% of teacher correctness).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["DistillationConfig", "DistillationLoss", "distill_student"]


@dataclass
class DistillationConfig:
    """Knobs for ``distill_student``.

    ``alpha`` weights the temperature-scaled KL term. ``1 - alpha`` weights the
    hard-target cross-entropy. ``alpha=0`` is pure next-token cross-entropy and
    ``alpha=1`` is pure soft distillation.
    """

    temperature: float = 2.0
    alpha: float = 0.5
    lr: float = 1e-3
    epochs: int = 3
    batch_size: int = 16
    seed: int = 0
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        self.temperature = float(self.temperature)
        self.alpha = float(self.alpha)
        self.lr = float(self.lr)
        self.epochs = int(self.epochs)
        self.batch_size = int(self.batch_size)
        self.seed = int(self.seed)
        self.max_grad_norm = float(self.max_grad_norm)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


class DistillationLoss(nn.Module):
    """KL divergence on softened logits plus hard-target cross-entropy.

    The soft term is ``KL(log_softmax(student / T), softmax(teacher / T)) * T^2``,
    averaged over tokens (``batchmean`` on the flattened token axis). Teacher
    logits are detached.
    """

    def __init__(self, temperature: float = 2.0, alpha: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.temperature = float(temperature)
        self.alpha = float(alpha)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if student_logits.shape != teacher_logits.shape:
            raise ValueError("student and teacher logits must have the same shape")
        if student_logits.ndim < 2:
            raise ValueError("logits must include a vocabulary dimension")
        vocab = student_logits.size(-1)
        flat_student = student_logits.reshape(-1, vocab)
        flat_teacher = teacher_logits.detach().reshape(-1, vocab)
        flat_targets = targets.reshape(-1)
        if flat_targets.dtype != torch.long:
            flat_targets = flat_targets.long()
        if flat_targets.numel() != flat_student.size(0):
            raise ValueError("targets must match the logit batch dimensions")

        hard = F.cross_entropy(flat_student, flat_targets)
        if self.alpha == 0.0:
            return hard
        temperature = self.temperature
        log_probs = F.log_softmax(flat_student / temperature, dim=-1)
        teacher_probs = F.softmax(flat_teacher / temperature, dim=-1)
        soft = F.kl_div(log_probs, teacher_probs, reduction="batchmean") * (temperature**2)
        if self.alpha == 1.0:
            return soft
        return self.alpha * soft + (1.0 - self.alpha) * hard


def distill_student(
    teacher: nn.Module,
    student: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    config: DistillationConfig | None = None,
) -> dict[str, float | int | list[float]]:
    """Train ``student`` against ``teacher`` and return timing and quality stats.

    The returned mapping contains ``training_time_s``, ``loss_curve`` (one mean
    loss per epoch), ``final_loss``, ``perplexity``, and ``token_accuracy``.
    Perplexity and token accuracy are measured on ``inputs`` / ``targets`` after
    training, in eval mode. ``student`` is updated in place and left in eval mode.
    """
    config = config or DistillationConfig()
    if inputs.ndim != 2 or targets.shape != inputs.shape:
        raise ValueError("inputs and targets must be rank-2 tensors of the same shape")
    if inputs.numel() == 0:
        raise ValueError("inputs are empty")
    teacher_cfg = getattr(teacher, "config", None)
    student_cfg = getattr(student, "config", None)
    if (
        teacher_cfg is not None
        and student_cfg is not None
        and teacher_cfg.vocab_size != student_cfg.vocab_size
    ):
        raise ValueError("teacher and student vocab_size must match")

    trainable = [param for param in student.parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("student has no trainable parameters")

    loss_fn = DistillationLoss(temperature=config.temperature, alpha=config.alpha)
    optimizer = torch.optim.AdamW(trainable, lr=config.lr)
    generator = torch.Generator().manual_seed(config.seed)
    batch_size = min(config.batch_size, int(inputs.size(0)))
    teacher_was_training = teacher.training
    teacher.eval()
    loss_curve: list[float] = []
    started = time.perf_counter()
    try:
        for _epoch in range(config.epochs):
            student.train()
            order = torch.randperm(inputs.size(0), generator=generator)
            weighted_loss = 0.0
            seen = 0
            for start in range(0, inputs.size(0), batch_size):
                index = order[start : start + batch_size]
                batch_inputs = inputs.index_select(0, index)
                batch_targets = targets.index_select(0, index)
                with torch.no_grad():
                    teacher_logits, _teacher_loss = teacher(batch_inputs)
                student_logits, _student_loss = student(batch_inputs)
                loss = loss_fn(student_logits, teacher_logits, batch_targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                sequences = int(index.numel())
                weighted_loss += float(loss.detach().item()) * sequences
                seen += sequences
            loss_curve.append(weighted_loss / max(seen, 1))
    finally:
        teacher.train(teacher_was_training)
    training_time_s = time.perf_counter() - started

    from edge_llm.benchmark import evaluate_lm

    metrics = evaluate_lm(student, inputs, targets)
    student.eval()
    return {
        "training_time_s": float(training_time_s),
        "loss_curve": loss_curve,
        "final_loss": float(loss_curve[-1]),
        "epochs": int(config.epochs),
        "perplexity": float(metrics["perplexity"]),
        "token_accuracy": float(metrics["token_accuracy"]),
    }
