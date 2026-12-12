"""
Architectures. Following the paper (App. C.2), every sequence mixer is wrapped in the same
minimal block so only the recurrent unit changes between rows of the results table:

    x = x + Drop(Down(Mixer(Conv4(Norm(x)))))      # Conv4 optional (causal, depthwise)
    x = x + Drop(MLP(Norm(x)))                     # MLP optional

Mixers: minLSTM, minGRU (ours), LSTM, GRU (traditional RNNs), Transformer (causal attention).
DeepLOB (Zhang et al., 2019) is included as the standard domain-specific FI-2010 baseline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cells import MinGRU, MinLSTM


class CausalDepthwiseConv(nn.Module):
    def __init__(self, d, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d)

    def forward(self, x):                               # (B, T, d)
        x = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(x).transpose(1, 2)


class TorchRNN(nn.Module):
    def __init__(self, cls, d_in, d_hidden):
        super().__init__()
        self.rnn = cls(d_in, d_hidden, batch_first=True)

    def forward(self, x):
        return self.rnn(x)[0]


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads=4, max_len=512):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        T = x.shape[1]
        x = x + self.pos[:, :T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        return self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]


def make_mixer(name, d, expansion, forget_bias=0.0):
    h = d * expansion
    if name == "minlstm":
        return MinLSTM(d, h, forget_bias=forget_bias), h
    if name == "mingru":
        return MinGRU(d, h), h
    if name == "lstm":
        return TorchRNN(nn.LSTM, d, h), h
    if name == "gru":
        return TorchRNN(nn.GRU, d, h), h
    if name == "transformer":
        return CausalSelfAttention(d), d
    raise ValueError(name)


class Block(nn.Module):
    def __init__(self, mixer, d, expansion, use_conv, use_mlp, dropout, forget_bias=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.conv = CausalDepthwiseConv(d, 4) if use_conv else nn.Identity()
        self.mixer, h = make_mixer(mixer, d, expansion, forget_bias)
        self.down = nn.Linear(h, d)
        self.drop = nn.Dropout(dropout)
        self.use_mlp = use_mlp
        if use_mlp:
            self.norm2 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.drop(self.down(self.mixer(self.conv(self.norm1(x)))))
        if self.use_mlp:
            x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class LOBModel(nn.Module):
    """(Conv4 -> mixer -> MLP) x n_layers, classify from the last event's representation."""

    def __init__(self, mixer="minlstm", n_features=40, d_model=64, n_layers=2, expansion=2,
                 use_conv=True, use_mlp=True, dropout=0.1, n_classes=3, forget_bias=0.0):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList(
            Block(mixer, d_model, expansion, use_conv, use_mlp, dropout, forget_bias)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def encode_sequence(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x):
        return self.head(self.norm(self.encode_sequence(x)[:, -1]))


class DeepLOB(nn.Module):
    """Zhang, Zohren & Roberts (2019). PyTorch port of the reference Keras model."""

    def __init__(self, n_classes=3):
        super().__init__()

        def cb(cin, cout, k, s=(1, 1), act=None, pad=0):
            return [nn.Conv2d(cin, cout, k, stride=s, padding=pad), act or nn.LeakyReLU(0.01),
                    nn.BatchNorm2d(cout)]

        L = lambda: nn.LeakyReLU(0.01)
        self.conv1 = nn.Sequential(*cb(1, 32, (1, 2), (1, 2), L()),
                                   *cb(32, 32, (4, 1), act=L(), pad="same"),
                                   *cb(32, 32, (4, 1), act=L(), pad="same"))
        self.conv2 = nn.Sequential(*cb(32, 32, (1, 2), (1, 2), nn.Tanh()),
                                   *cb(32, 32, (4, 1), act=nn.Tanh(), pad="same"),
                                   *cb(32, 32, (4, 1), act=nn.Tanh(), pad="same"))
        self.conv3 = nn.Sequential(*cb(32, 32, (1, 10), act=L()),
                                   *cb(32, 32, (4, 1), act=L(), pad="same"),
                                   *cb(32, 32, (4, 1), act=L(), pad="same"))
        self.inc1 = nn.Sequential(*cb(32, 64, (1, 1), act=L()), *cb(64, 64, (3, 1), act=L(), pad="same"))
        self.inc2 = nn.Sequential(*cb(32, 64, (1, 1), act=L()), *cb(64, 64, (5, 1), act=L(), pad="same"))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                  *cb(32, 64, (1, 1), act=L()))
        self.lstm = nn.LSTM(192, 64, batch_first=True)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):                               # (B, T, 40)
        x = x.unsqueeze(1)
        x = self.conv3(self.conv2(self.conv1(x)))       # (B, 32, T, 1)
        x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], 1)  # (B, 192, T, 1)
        x = x.squeeze(-1).transpose(1, 2)
        return self.fc(self.lstm(x)[0][:, -1])


class WindowMLP(nn.Module):
    """Non-recurrent control: flatten the last `rows` rows of the window -> 2 hidden layers -> 3 classes."""

    def __init__(self, n_features=40, rows=1, hidden=128, dropout=0.1, n_classes=3):
        super().__init__()
        self.rows = rows
        self.net = nn.Sequential(nn.Linear(n_features * rows, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):                               # (B, T, F)
        return self.net(x[:, -self.rows:].reshape(x.shape[0], -1))


class LastRows(nn.Module):
    """Information control: give the wrapped model only the last `rows` rows of each (identical) window."""

    def __init__(self, inner, rows):
        super().__init__()
        self.inner, self.rows = inner, rows

    def forward(self, x):
        return self.inner(x[:, -self.rows:])


def build_model(name, use_last_rows=None, mlp_rows=1, mlp_hidden=128, **kw):
    if name == "deeplob":
        m = DeepLOB()
    elif name == "mlp":
        m = WindowMLP(kw.get("n_features", 40), mlp_rows, mlp_hidden, kw.get("dropout", 0.1))
    else:
        m = LOBModel(mixer=name, **kw)
    return LastRows(m, use_last_rows) if use_last_rows else m


def set_inference_mode(model, mode):
    """'parallel' or 'sequential' for every minGRU/minLSTM cell (no-op for other models)."""
    for m in model.modules():
        if isinstance(m, (MinGRU, MinLSTM)):
            m.inference_mode = mode


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
