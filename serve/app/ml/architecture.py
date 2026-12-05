"""CNN-FPM-BiLSTM-Attention network.

Reference implementation of the architecture described in Section 3.4 of the
paper. Kept byte-compatible with the published checkpoints: changing channel
counts or layer names here will break `load_state_dict(strict=True)`.

    (B, T=50, D=300) -> CNN -> FPM -> CNN -> BiLSTM -> attention -> 226 logits
"""

import torch
import torch.nn as nn


class FPM1D(nn.Module):
    """
    Feature Pyramid Module (1D): parallel dilated convs with different dilation rates,
    then concatenate and project.
    """

    def __init__(self, in_ch: int, out_ch: int, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=d, dilation=d),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                )
                for d in dilations
            ]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(out_ch * len(dilations), out_ch, kernel_size=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):  # x: (B, C, T)
        feats = [b(x) for b in self.branches]
        x = torch.cat(feats, dim=1)
        x = self.proj(x)
        return x


class TemporalAttention(nn.Module):
    """
    Additive attention over time steps. Input: sequence of hidden states (B, T, H).
    Outputs context vector (B, H) and attention weights (B, T).
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, h):  # h: (B, T, H)
        score = torch.tanh(self.W(h))  # (B, T, H)
        score = self.v(score).squeeze(-1)  # (B, T)
        alpha = torch.softmax(score, dim=1)  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, H)
        return context, alpha


class CNN_FPM_BiLSTM_Att(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        cnn_ch: int = 128,
        lstm_h: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Input comes as (B, T, D). Convert to (B, C, T) for Conv1d with C=D channels.
        self.cnn1 = nn.Sequential(
            nn.Conv1d(input_dim, cnn_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_ch),
            nn.ReLU(inplace=True),
        )
        self.fpm = FPM1D(cnn_ch, cnn_ch)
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
        self.attn = TemporalAttention(hidden_size=2 * lstm_h)
        self.classifier = nn.Sequential(
            nn.Linear(2 * lstm_h, 2 * lstm_h),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2 * lstm_h, num_classes),
        )

    def forward(self, x):  # x: (B, T, D)
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.cnn1(x)
        x = self.fpm(x)
        x = self.cnn2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)  # (B, T, C)
        h, _ = self.bilstm(x)  # (B, T, 2H)
        context, alpha = self.attn(h)  # (B, 2H), (B, T)
        logits = self.classifier(context)  # (B, C)
        return logits, alpha
