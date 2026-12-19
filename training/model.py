"""CNN + BiLSTM + CTC over a 32 px high line; one output column per 4 px."""

from __future__ import annotations

from torch import nn

from sniptext.recognizer import CHARS


def _conv(inputs: int, outputs: int, stride=(1, 1)) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.SiLU()
    )


class _Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(_conv(width, width), _conv(width, width))

    def forward(self, x):
        return x + self.body(x)


class LineRecognizer(nn.Module):
    def __init__(self, widths=(32, 64, 128, 192), hidden: int = 192):
        super().__init__()
        a, b, c, d = widths
        self.cnn = nn.Sequential(
            _conv(1, a), _conv(a, b, (2, 2)), _Residual(b), _conv(b, c, (2, 2)), _Residual(c),
            _conv(c, d, (2, 1)), _Residual(d), _conv(d, d, (2, 1)),
        )  # fmt: skip
        self.squeeze = nn.Sequential(nn.Linear(d * 2, hidden), nn.SiLU(), nn.Dropout(0.1))
        self.rnn = nn.LSTM(hidden, hidden, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(hidden * 2, len(CHARS) + 1)

    def forward(self, x):
        """(batch, 1, 32, width) to (batch, width / 4, characters) logits."""
        features = self.cnn(x).flatten(1, 2).transpose(1, 2)
        return self.head(self.rnn(self.squeeze(features))[0])
