"""Improved trainer that replicates LB794's approach:
- Input mask: Mul(conv_out, ReduceMax(input, axis=1)) to zero background
- Larger architectures: up to 64 channels, 11x11 kernels
- Manual ONNX construction (not PyTorch export) for Kaggle safety
- Global pooling variants for context-dependent tasks

All exported ONNX models use only allowed Kaggle ops:
  Conv, Relu, ReduceMax, ReduceMean, Add, Mul, Concat, Pad, Slice, Gather, Transpose
"""
import io
import time
import numpy as np
import onnx
from onnx import numpy_helper, helper
import torch
import torch.nn as nn

from . import core


# ---------------------------------------------------------------------------
# PyTorch models with input mask (for training)
# ---------------------------------------------------------------------------

class MaskedConv1(nn.Module):
    """Single Conv + input mask."""
    def __init__(self, hidden, k):
        super().__init__()
        self.conv = nn.Conv2d(core.CHANNELS, core.CHANNELS, k,
                              padding=k // 2, bias=True)

    def forward(self, x):
        mask = x.max(dim=1, keepdim=True)[0]  # [1,1,30,30]
        return self.conv(x) * mask


class MaskedConv2(nn.Module):
    """Conv(hidden, k) + Relu + Conv(10, 1) + input mask."""
    def __init__(self, hidden, k):
        super().__init__()
        self.c1 = nn.Conv2d(core.CHANNELS, hidden, k, padding=k // 2, bias=True)
        self.c2 = nn.Conv2d(hidden, core.CHANNELS, 1, bias=True)

    def forward(self, x):
        mask = x.max(dim=1, keepdim=True)[0]
        h = torch.relu(self.c1(x))
        return self.c2(h) * mask


class MaskedConv3(nn.Module):
    """3-layer variant."""
    def __init__(self, hidden, k):
        super().__init__()
        self.c1 = nn.Conv2d(core.CHANNELS, hidden, k, padding=k // 2, bias=True)
        self.c2 = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.c3 = nn.Conv2d(hidden, core.CHANNELS, 1, bias=True)

    def forward(self, x):
        mask = x.max(dim=1, keepdim=True)[0]
        h = torch.relu(self.c1(x))
        h = torch.relu(self.c2(h))
        return self.c3(h) * mask


class GlobalPoolConv(nn.Module):
    """Conv(1x1) + ReduceMax(global) + Conv(1x1) + ... for context-aware tasks."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)
        self.c2 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)
        self.c3 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)

    def forward(self, x):
        mask = x.max(dim=1, keepdim=True)[0]
        # Global max pooling of input → broadcast back to spatial
        gmax = x.max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]  # [1,10,1,1]
        h1 = self.c1(x)
        h2 = self.c2(gmax).expand_as(x)
        h3 = self.c3(h1 + h2)
        return h3 * mask


class GlobalMeanConv(nn.Module):
    """ReduceMean-based global pooling."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)
        self.c2 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)
        self.c3 = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)

    def forward(self, x):
        mask = x.max(dim=1, keepdim=True)[0]
        gmean = x.mean(dim=[2, 3], keepdim=True)  # [1,10,1,1]
        h1 = self.c1(x)
        h2 = self.c2(gmean).expand_as(x)
        h3 = self.c3(h1 + h2)
        return h3 * mask


class PureColorConv(nn.Module):
    """Pure 1x1 Conv — only learns color permutation."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(core.CHANNELS, core.CHANNELS, 1, bias=True)

    def forward(self, x):
        return self.conv(x)


# ---------------------------------------------------------------------------
# ONNX export helpers (manual, ir_version=10)
# ---------------------------------------------------------------------------

def _make_tensor(name, arr):
    return numpy_helper.from_array(arr.astype(np.float32), name=name)


def _export_masked_conv1(model: MaskedConv1, k: int) -> onnx.ModelProto:
    """Conv(k) + ReduceMax(input) + Mul."""
    W = model.conv.weight.data.numpy()  # [10, 10, k, k]
    B = model.conv.bias.data.numpy()    # [10]
    nodes = [
        helper.make_node("Conv", ["input", "W", "B"], ["conv_out"],
                         kernel_shape=[k, k], pads=[k//2]*4),
        helper.make_node("ReduceMax", ["input"], ["mask"],
                         axes=[1], keepdims=1),
        helper.make_node("Mul", ["conv_out", "mask"], ["output"]),
    ]
    inits = [_make_tensor("W", W), _make_tensor("B", B)]
    return core.make_model(nodes, inits, name="mc1")


def _export_masked_conv2(model: MaskedConv2, k: int) -> onnx.ModelProto:
    """Conv(hidden,k) + Relu + Conv(10,1) + ReduceMax(input) + Mul."""
    W1 = model.c1.weight.data.numpy()
    B1 = model.c1.bias.data.numpy()
    W2 = model.c2.weight.data.numpy()
    B2 = model.c2.bias.data.numpy()
    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["h1"],
                         kernel_shape=[k, k], pads=[k//2]*4),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("Conv", ["h2", "W2", "B2"], ["conv_out"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("ReduceMax", ["input"], ["mask"],
                         axes=[1], keepdims=1),
        helper.make_node("Mul", ["conv_out", "mask"], ["output"]),
    ]
    inits = [_make_tensor("W1", W1), _make_tensor("B1", B1),
             _make_tensor("W2", W2), _make_tensor("B2", B2)]
    return core.make_model(nodes, inits, name="mc2")


def _export_masked_conv3(model: MaskedConv3, k: int) -> onnx.ModelProto:
    """3-layer + mask."""
    W1 = model.c1.weight.data.numpy()
    B1 = model.c1.bias.data.numpy()
    W2 = model.c2.weight.data.numpy()
    B2 = model.c2.bias.data.numpy()
    W3 = model.c3.weight.data.numpy()
    B3 = model.c3.bias.data.numpy()
    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["h1"],
                         kernel_shape=[k, k], pads=[k//2]*4),
        helper.make_node("Relu", ["h1"], ["h2"]),
        helper.make_node("Conv", ["h2", "W2", "B2"], ["h3"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("Relu", ["h3"], ["h4"]),
        helper.make_node("Conv", ["h4", "W3", "B3"], ["conv_out"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("ReduceMax", ["input"], ["mask"],
                         axes=[1], keepdims=1),
        helper.make_node("Mul", ["conv_out", "mask"], ["output"]),
    ]
    inits = [_make_tensor(n, a) for n, a in
             [("W1",W1),("B1",B1),("W2",W2),("B2",B2),("W3",W3),("B3",B3)]]
    return core.make_model(nodes, inits, name="mc3")


def _export_global_pool(model: GlobalPoolConv) -> onnx.ModelProto:
    """Conv(1x1) + ReduceMax(spatial) → broadcast + Conv(1x1) + Add + Mul."""
    W1 = model.c1.weight.data.numpy()
    B1 = model.c1.bias.data.numpy()
    W2 = model.c2.weight.data.numpy()
    B2 = model.c2.bias.data.numpy()
    W3 = model.c3.weight.data.numpy()
    B3 = model.c3.bias.data.numpy()
    nodes = [
        # Local path
        helper.make_node("Conv", ["input", "W1", "B1"], ["h1"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        # Global max path: ReduceMax over H then W
        helper.make_node("ReduceMax", ["input"], ["gmax_h"],
                         axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["gmax_h"], ["gmax"],
                         axes=[3], keepdims=1),
        helper.make_node("Conv", ["gmax", "W2", "B2"], ["h2"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        # Add paths
        helper.make_node("Add", ["h1", "h2"], ["h12"]),
        helper.make_node("Conv", ["h12", "W3", "B3"], ["conv_out"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        # Mask
        helper.make_node("ReduceMax", ["input"], ["mask"],
                         axes=[1], keepdims=1),
        helper.make_node("Mul", ["conv_out", "mask"], ["output"]),
    ]
    inits = [_make_tensor(n, a) for n, a in
             [("W1",W1),("B1",B1),("W2",W2),("B2",B2),("W3",W3),("B3",B3)]]
    return core.make_model(nodes, inits, name="gpc")


def _export_global_mean(model: GlobalMeanConv) -> onnx.ModelProto:
    """ReduceMean variant."""
    W1 = model.c1.weight.data.numpy()
    B1 = model.c1.bias.data.numpy()
    W2 = model.c2.weight.data.numpy()
    B2 = model.c2.bias.data.numpy()
    W3 = model.c3.weight.data.numpy()
    B3 = model.c3.bias.data.numpy()
    nodes = [
        helper.make_node("Conv", ["input", "W1", "B1"], ["h1"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("ReduceMean", ["input"], ["gmean_h"],
                         axes=[2], keepdims=1),
        helper.make_node("ReduceMean", ["gmean_h"], ["gmean"],
                         axes=[3], keepdims=1),
        helper.make_node("Conv", ["gmean", "W2", "B2"], ["h2"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("Add", ["h1", "h2"], ["h12"]),
        helper.make_node("Conv", ["h12", "W3", "B3"], ["conv_out"],
                         kernel_shape=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("ReduceMax", ["input"], ["mask"],
                         axes=[1], keepdims=1),
        helper.make_node("Mul", ["conv_out", "mask"], ["output"]),
    ]
    inits = [_make_tensor(n, a) for n, a in
             [("W1",W1),("B1",B1),("W2",W2),("B2",B2),("W3",W3),("B3",B3)]]
    return core.make_model(nodes, inits, name="gmc")


def _export_pure_conv(model: PureColorConv) -> onnx.ModelProto:
    """Pure 1x1 Conv (color permutation only)."""
    W = model.conv.weight.data.numpy()
    B = model.conv.bias.data.numpy()
    nodes = [helper.make_node("Conv", ["input", "W", "B"], ["output"],
                               kernel_shape=[1, 1], pads=[0, 0, 0, 0])]
    inits = [_make_tensor("W", W), _make_tensor("B", B)]
    return core.make_model(nodes, inits, name="pc")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _stack(exs):
    Xs, Ys = [], []
    for e in exs:
        Xs.append(core.to_tensor(e["input"]))
        Ys.append(core.to_tensor(e["output"]))
    return (torch.from_numpy(np.concatenate(Xs, 0)),
            torch.from_numpy(np.concatenate(Ys, 0)))


def _converged(model, X, Y):
    model.eval()
    with torch.no_grad():
        return bool(torch.all((model(X) > 0).float() == Y).item())


def _train(model, X, Y, epochs, lr, deadline: float):
    """Train until convergence or deadline (wall-clock time)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        if time.time() > deadline:
            return False
        model.train()
        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, Y)
        loss.backward()
        opt.step()
        if ep % 25 == 0 and _converged(model, X, Y):
            return True
    return _converged(model, X, Y)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def train_task(task: dict, rng_seed: int = 0,
               time_budget_s: float = 300.0,
               per_attempt_s: float = 50.0) -> tuple | None:
    """Try many architectures. Returns (onnx_model, cost, name) or None.

    Trains on ALL examples (train+test+arc-gen) to prevent overfitting and
    ensure the learned rule generalizes. Each architecture attempt is limited
    to per_attempt_s seconds so failed attempts are abandoned quickly.
    """
    t0 = time.time()
    all_exs = task["train"] + task["test"] + task["arc-gen"]
    X, Y = _stack(all_exs)

    attempts = [
        # (name, factory, export_fn, epochs, lr)
        # Most powerful first (solve more tasks faster, save budget for hard cases)
        ("mc2_h32_k3",  lambda: MaskedConv2(32, 3),           lambda m: _export_masked_conv2(m, 3), 800, 0.02),
        ("mc2_h32_k5",  lambda: MaskedConv2(32, 5),           lambda m: _export_masked_conv2(m, 5), 800, 0.02),
        ("mc2_h64_k3",  lambda: MaskedConv2(64, 3),           lambda m: _export_masked_conv2(m, 3), 800, 0.015),
        ("mc2_h64_k5",  lambda: MaskedConv2(64, 5),           lambda m: _export_masked_conv2(m, 5), 800, 0.015),
        ("mc1_k3",      lambda: MaskedConv1(10, 3),           lambda m: _export_masked_conv1(m, 3), 800, 0.05),
        ("mc1_k5",      lambda: MaskedConv1(10, 5),           lambda m: _export_masked_conv1(m, 5), 800, 0.03),
        ("mc2_h32_k7",  lambda: MaskedConv2(32, 7),           lambda m: _export_masked_conv2(m, 7), 800, 0.015),
        ("mc2_h64_k7",  lambda: MaskedConv2(64, 7),           lambda m: _export_masked_conv2(m, 7), 800, 0.01),
        ("mc2_h32_k9",  lambda: MaskedConv2(32, 9),           lambda m: _export_masked_conv2(m, 9), 800, 0.01),
        ("mc2_h64_k9",  lambda: MaskedConv2(64, 9),           lambda m: _export_masked_conv2(m, 9), 800, 0.01),
        ("mc2_h64_k11", lambda: MaskedConv2(64, 11),          lambda m: _export_masked_conv2(m, 11), 800, 0.01),
        ("gpc",         lambda: GlobalPoolConv(),              _export_global_pool, 800, 0.02),
        ("gmc",         lambda: GlobalMeanConv(),              _export_global_mean, 800, 0.02),
        ("mc3_h32_k3",  lambda: MaskedConv3(32, 3),           lambda m: _export_masked_conv3(m, 3), 800, 0.02),
        ("mc3_h32_k5",  lambda: MaskedConv3(32, 5),           lambda m: _export_masked_conv3(m, 5), 800, 0.015),
        ("mc3_h32_k7",  lambda: MaskedConv3(32, 7),           lambda m: _export_masked_conv3(m, 7), 800, 0.01),
        ("mc1_k1",      lambda: MaskedConv1(10, 1),           lambda m: _export_masked_conv1(m, 1), 800, 0.05),
        ("pc",          lambda: PureColorConv(),               _export_pure_conv,    800, 0.05),
    ]

    for name, factory, export_fn, epochs, lr in attempts:
        if time.time() - t0 >= time_budget_s:
            return None
        torch.manual_seed(rng_seed)
        model = factory()
        # Limit each attempt: don't exceed per_attempt_s OR the total deadline
        total_deadline = t0 + time_budget_s
        attempt_deadline = min(total_deadline, time.time() + per_attempt_s)
        converged = _train(model, X, Y, epochs, lr, attempt_deadline)
        if not converged:
            continue
        try:
            mp = export_fn(model)
        except Exception:
            continue
        s = core.score_model(mp)
        if s is None:
            continue
        # Validate with onnxruntime on ALL examples
        ok, p, n, _ = core.try_network_on_task(mp, task, include_arc_gen=True, early_exit=True)
        if ok:
            return mp, sum(s), name
    return None
