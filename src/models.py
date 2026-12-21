"""MLP intrusion detector (used by notebooks 04 and 05)."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Fully connected detector: input -> [Linear -> ReLU -> Dropout] x k -> Linear(1) (logit)."""

    def __init__(self, n_in: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)          # raw logit; sigmoid only at inference


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model: MLP, path, n_in, hidden, dropout):
    torch.save({"state_dict": model.state_dict(), "n_in": n_in,
                "hidden": list(hidden), "dropout": dropout}, path)


def load_checkpoint(path) -> MLP:
    ck = torch.load(path, map_location="cpu")
    m = MLP(ck["n_in"], tuple(ck["hidden"]), ck["dropout"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()
