"""Research heads on the checkpoint-compatible minGRU backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from compare_heads import factored_loss, joint_logp
from minrnn.models import LOBModel

HORIZONS = (10, 20, 50, 100)
MOVEMENT = (40, 41, 42, 43, 51, 52, 53)
DIRECTION = (44, 45, 46, 47, 48, 49, 50)
RETURNS = (40, 41, 42)
SSL_NEXT = (43, 44, 49, 50)


def backbone(features=54, outputs=3):
    return LOBModel(mixer="mingru", n_features=features, use_mlp=False, n_classes=outputs)


class Hierarchy(nn.Module):
    def __init__(self, experiment):
        super().__init__()
        self.experiment = experiment
        self.weight = {"HD2": 2, "HD3": 4}.get(experiment, 1)
        if experiment in {"HD0", "HD1", "HD2", "HD3"}:
            self.shared = backbone(outputs=3 if experiment == "HD0" else 2)
        else:
            self.movement = None if experiment == "HD6" else backbone(
                len(MOVEMENT) if experiment == "HD5" else 54, 1)
            self.direction = backbone(len(DIRECTION) if experiment == "HD5" else 54, 1)

    def forward(self, x):
        if hasattr(self, "shared"):
            return self.shared(x)
        move_x = x[..., MOVEMENT] if self.experiment == "HD5" else x
        direction_x = x[..., DIRECTION] if self.experiment == "HD5" else x
        direction = self.direction(direction_x)
        movement = self.movement(move_x) if self.movement is not None else torch.zeros_like(direction)
        return torch.cat((movement, direction), -1)

    def loss(self, raw, y):
        if self.experiment == "HD0":
            return F.cross_entropy(raw, y)
        if self.experiment == "HD6":
            return (F.binary_cross_entropy_with_logits(raw[:, 1], (y == 0).float(),
                                                       reduction="none") * (y != 1)).mean()
        return factored_loss(raw, y, self.weight)

    def log_prob(self, raw):
        return raw.log_softmax(-1) if self.experiment == "HD0" else joint_logp(raw)


class Forecast(nn.Module):
    def __init__(self, classes, returns=0, quantiles=0, auxiliary=0):
        super().__init__()
        self.encoder = backbone()
        self.encoder.head = nn.Identity()
        self.classifier = nn.Linear(64, 3 * classes) if classes else None
        self.regressor = nn.Linear(64, returns) if returns else None
        self.quantiles = nn.Linear(64, 3 * quantiles) if quantiles else None
        self.auxiliary = nn.Linear(64, auxiliary) if auxiliary else None

    def forward(self, x, training_heads=None):
        if training_heads is None:
            training_heads = self.training
        h = self.encoder(x)
        out = {}
        if self.classifier is not None:
            out["logits"] = self.classifier(h).reshape(len(h), -1, 3)
        if self.regressor is not None and (training_heads or self.classifier is None):
            out["return"] = self.regressor(h)
        if self.quantiles is not None:
            out["quantiles"] = self.quantiles(h).reshape(len(h), -1, 3)
        if self.auxiliary is not None and training_heads:
            out["aux"] = self.auxiliary(h)
        return out

    def deployment_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters()
                   if not name.startswith("auxiliary.")
                   and not (self.classifier is not None and name.startswith("regressor.")))


def ssl_loss(model, head, task, x, next_features, rng, indices):
    if task in {"SSL1", "SSL4"}:
        start = torch.randint(x.shape[1] - 9, (len(x), 1), device=x.device, generator=rng)
        t = torch.arange(x.shape[1], device=x.device)
        mask = (t >= start) & (t < start + 10)
        # Predict relative book levels from causal representations of masked history.
        z = model.norm(model.encode_sequence(x.masked_fill(mask.unsqueeze(-1), 0)))
        return F.mse_loss(head(z[mask]), x[mask][..., :40])
    if task == "SSL2":
        return F.smooth_l1_loss(head(model(x)), next_features)
    # Two independently masked versions of the same historical crop, with batch negatives.
    def view():
        keep = torch.rand((*x.shape[:2], 1), device=x.device, generator=rng) >= .15
        return F.normalize(head(model(x * keep)), dim=-1)

    pairwise = view() @ view().T / .2
    nearby = (indices[:, None] - indices).abs()
    pairwise = pairwise.masked_fill((nearby < x.shape[1]) & (nearby != 0), -torch.inf)
    labels = torch.arange(len(x), device=x.device)
    return (F.cross_entropy(pairwise, labels) + F.cross_entropy(pairwise.T, labels)) / 2


def pinball(pred, target):
    residual = target.unsqueeze(-1) - pred
    tau = pred.new_tensor((.1, .5, .9))
    return torch.maximum(tau * residual, (tau - 1) * residual).mean()
