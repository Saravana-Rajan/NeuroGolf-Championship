"""Per-task gradient-descent trainer.

For each task, trains a small Conv net on train+test examples, then validates
against arc-gen. If it passes ALL arc-gen examples exactly, exports to ONNX
and returns (model, cost). Otherwise returns None.
"""
import io

import numpy as np
import onnx
import torch
import torch.nn as nn

from . import core


def _to_tensor_np(grid):
    return core.to_tensor(grid)


class TinyConv1(nn.Module):
    """1-layer conv: Conv(10 -> 10, k=3)."""
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv2d(core.CHANNELS, core.CHANNELS, k,
                              padding=k // 2, bias=False)

    def forward(self, x):
        return self.conv(x)


class TinyConv2(nn.Module):
    """2-layer conv with ReLU."""
    def __init__(self, hidden=8, k=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(core.CHANNELS, hidden, k, padding=k // 2, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, core.CHANNELS, k, padding=k // 2, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class TinyConv3(nn.Module):
    """3-layer conv with ReLUs."""
    def __init__(self, hidden=16, k=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(core.CHANNELS, hidden, k, padding=k // 2, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, k, padding=k // 2, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, core.CHANNELS, k, padding=k // 2, bias=False),
        )

    def forward(self, x):
        return self.net(x)


def _stack_examples(exs: list) -> tuple[np.ndarray, np.ndarray]:
    Xs = []; Ys = []
    for ex in exs:
        x = _to_tensor_np(ex["input"])
        y = _to_tensor_np(ex["output"])
        Xs.append(x); Ys.append(y)
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0)


def _train_model(model: nn.Module, X: torch.Tensor, Y: torch.Tensor,
                 epochs: int = 400, lr: float = 0.05) -> bool:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, Y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            pred_bin = (model(X) > 0).float()
            if torch.all(pred_bin == Y):
                return True
    with torch.no_grad():
        return bool(torch.all((model(X) > 0).float() == Y).item())


def _export_onnx(model: nn.Module) -> onnx.ModelProto:
    dummy = torch.zeros(1, core.CHANNELS, core.HEIGHT, core.WIDTH)
    buf = io.BytesIO()
    torch.onnx.export(
        model, dummy, buf,
        input_names=["input"], output_names=["output"],
        opset_version=10,
        dynamic_axes=None,
    )
    buf.seek(0)
    return onnx.load_from_string(buf.read())


def _validate_on_task(model: nn.Module, task: dict) -> bool:
    """All examples including arc-gen must pass exactly."""
    model.eval()
    exs = task["train"] + task["test"] + task["arc-gen"]
    with torch.no_grad():
        for ex in exs:
            x = torch.from_numpy(_to_tensor_np(ex["input"]))
            y = torch.from_numpy(_to_tensor_np(ex["output"]))
            pred = (model(x) > 0).float()
            if not torch.equal(pred, y):
                return False
    return True


def train_task(task: dict, rng_seed: int = 0, time_budget_s: float = 30.0) -> tuple[onnx.ModelProto, int, str] | None:
    """Train using ALL provided examples (train+test+arc-gen) since they are all
    required to match. Time-boxed. Try progressively larger architectures."""
    import time
    start = time.time()
    all_exs = task["train"] + task["test"] + task["arc-gen"]
    X_np, Y_np = _stack_examples(all_exs)
    X = torch.from_numpy(X_np); Y = torch.from_numpy(Y_np)

    attempts = [
        ("learned_conv1_k1", lambda: TinyConv1(k=1), 200, 0.1),
        ("learned_conv1_k3", lambda: TinyConv1(k=3), 300, 0.05),
        ("learned_conv2_h4_k3", lambda: TinyConv2(hidden=4, k=3), 400, 0.03),
        ("learned_conv2_h8_k3", lambda: TinyConv2(hidden=8, k=3), 500, 0.02),
        ("learned_conv2_h16_k3", lambda: TinyConv2(hidden=16, k=3), 600, 0.015),
        ("learned_conv3_h16_k3", lambda: TinyConv3(hidden=16, k=3), 700, 0.01),
    ]
    for name, factory, epochs, lr in attempts:
        if time.time() - start > time_budget_s:
            return None
        torch.manual_seed(rng_seed)
        model = factory()
        # Per-epoch early-exit via custom train loop
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        converged = False
        for ep in range(epochs):
            if time.time() - start > time_budget_s:
                break
            opt.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, Y)
            loss.backward()
            opt.step()
            if ep % 20 == 0:
                with torch.no_grad():
                    if torch.all((model(X) > 0).float() == Y):
                        converged = True
                        break
        if not converged:
            with torch.no_grad():
                if not torch.all((model(X) > 0).float() == Y):
                    continue
        try:
            mp = _export_onnx(model)
        except Exception:
            continue
        s = core.score_model(mp)
        if s is None:
            continue
        return mp, sum(s), name
    return None
