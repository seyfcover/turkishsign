"""The recogniser with individual components switchable, for the ablation.

Reviewers 3 and 4 asked for a controlled ablation: one component removed at a
time under otherwise identical training. This module provides that, without
touching :mod:`tsl.model`, whose layer names and shapes must stay compatible
with the released checkpoints.

With every switch left on and ``input_dim=300`` the network is structurally
identical to :class:`tsl.model.CNN_FPM_BiLSTM_Att` and has the same 960,098
trainable parameters; :func:`check_parity_with_released_model` asserts it.

Switches
--------
``fpm``
    ``"pyramid"`` keeps the Feature Pyramid Module. ``"none"`` removes it, so
    the first convolution feeds the second directly; the parameter count
    drops by 264,064, which is why Table 4 reports it per row.
    ``"single"`` replaces it with a capacity-matched single-scale block of
    *exactly* the same size: the pyramid widens 128 channels to 512 with four
    dilations and projects back, the single-scale block widens to the same
    512 with one dilation and projects back. Comparing ``pyramid`` against
    ``single`` isolates multi-scale processing from model capacity, which
    ``none`` cannot do.
``use_attention``
    Off: temporal attention is replaced by the final BiLSTM hidden state
    (forward state at the last step concatenated with the backward state at
    the first), which is the conventional alternative the manuscript names.

The detection mask and the weighted loss are not architectural, so they are
ablated by the training runner: the mask by building the dataset with
``include_mask=False`` (``input_dim`` becomes 225), the loss by passing
uniform class weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tsl.model import FPM1D, TemporalAttention

__all__ = [
    "AblatableRecognizer",
    "SingleScale1D",
    "count_parameters",
    "check_parity_with_released_model",
]

#: Width the FPM expands to before projecting back (4 branches x 128).
#: The single-scale control uses the same width, which makes the two blocks
#: identical in parameter count (264,064).
FPM_WIDE_CHANNELS = 512


class SingleScale1D(nn.Module):
    """Capacity-matched stand-in for :class:`~tsl.model.FPM1D`.

    Same shape of computation -- widen, then project back to ``out_ch`` -- but
    with a single dilation rate instead of four. Any difference against the
    pyramid is therefore attributable to multi-scale processing rather than to
    the number of parameters.
    """

    def __init__(self, in_ch: int, out_ch: int, wide_ch: int = FPM_WIDE_CHANNELS) -> None:
        super().__init__()
        self.widen = nn.Sequential(
            nn.Conv1d(in_ch, wide_ch, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(wide_ch),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(wide_ch, out_ch, kernel_size=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.widen(x))


class AblatableRecognizer(nn.Module):
    """CNN(-FPM)-BiLSTM(-Attention) classifier over skeletal sequences.

    Args:
        input_dim: Features per frame. 300 with the detection mask, 225 without.
        num_classes: Output classes (226 for AUTSL).
        cnn_ch: Channels in both convolutional blocks and in the FPM.
        lstm_h: Hidden size per BiLSTM direction.
        lstm_layers: BiLSTM depth.
        dropout: Applied before the BiLSTM and inside the classifier.
        fpm: ``"pyramid"``, ``"single"`` (capacity-matched) or ``"none"``.
        use_attention: Pool with temporal attention instead of the last state.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        cnn_ch: int = 128,
        lstm_h: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
        *,
        fpm: str = "pyramid",
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        if fpm not in {"pyramid", "single", "none"}:
            raise ValueError(f"fpm must be pyramid, single or none; got {fpm!r}")
        self.fpm_mode = fpm
        self.use_attention = bool(use_attention)
        self.lstm_h = int(lstm_h)

        self.cnn1 = nn.Sequential(
            nn.Conv1d(input_dim, cnn_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_ch),
            nn.ReLU(inplace=True),
        )
        if fpm == "pyramid":
            self.fpm: nn.Module | None = FPM1D(cnn_ch, cnn_ch)
        elif fpm == "single":
            self.fpm = SingleScale1D(cnn_ch, cnn_ch)
        else:
            self.fpm = None
        self.cnn2 = nn.Sequential(
            nn.Conv1d(cnn_ch, cnn_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_ch),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=cnn_ch,
            hidden_size=lstm_h,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.attn = TemporalAttention(hidden_size=2 * lstm_h) if self.use_attention else None
        self.classifier = nn.Sequential(
            nn.Linear(2 * lstm_h, 2 * lstm_h),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2 * lstm_h, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Map ``(B, T, D)`` to ``(logits, attention_weights)``.

        ``attention_weights`` is ``None`` when attention is switched off.
        """
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.cnn1(x)
        if self.fpm is not None:
            x = self.fpm(x)
        x = self.cnn2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)  # (B, T, C)

        h, _ = self.bilstm(x)  # (B, T, 2H)

        if self.attn is not None:
            context, alpha = self.attn(h)
        else:
            # Final state of each direction: forward at the last step,
            # backward at the first.
            forward_last = h[:, -1, : self.lstm_h]
            backward_last = h[:, 0, self.lstm_h :]
            context, alpha = torch.cat([forward_last, backward_last], dim=1), None

        return self.classifier(context), alpha


def count_parameters(model: nn.Module) -> int:
    """Trainable parameters, excluding BatchNorm running statistics."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_parity_with_released_model() -> None:
    """Fail loudly if the full configuration has drifted from the released model.

    The ablation is only interpretable while its "full" row reproduces the
    deployed architecture.
    """
    from tsl.model import CNN_FPM_BiLSTM_Att

    reference = CNN_FPM_BiLSTM_Att(input_dim=300, num_classes=226, dropout=0.0)
    full = AblatableRecognizer(input_dim=300, num_classes=226, dropout=0.0)

    expected, actual = count_parameters(reference), count_parameters(full)
    if expected != actual:
        raise AssertionError(
            f"ablation 'full' has {actual:,} parameters, released model has {expected:,}"
        )

    reference_shapes = {k: tuple(v.shape) for k, v in reference.state_dict().items()}
    full_shapes = {k: tuple(v.shape) for k, v in full.state_dict().items()}
    if reference_shapes != full_shapes:
        only_ref = sorted(set(reference_shapes) - set(full_shapes))
        only_full = sorted(set(full_shapes) - set(reference_shapes))
        raise AssertionError(f"state_dict mismatch; missing={only_ref[:5]} extra={only_full[:5]}")
