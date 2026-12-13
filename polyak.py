"""Fractional activation Polyak with a single global step size."""

import math

import torch


def _check_finite(values):
    ok = torch.isfinite(torch.stack(values)).all()
    if ok.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(ok, "Nonfinite loss or gradient statistics")
    elif not bool(ok):
        raise FloatingPointError("Nonfinite loss or gradient statistics")


def _inputs(group, loss):
    ps = [p for p in group["params"] if p.grad is not None]
    if not ps:
        raise RuntimeError("No gradients")
    gs = [p.grad for p in ps]
    device = ps[0].device
    if any(
        p.dtype != torch.float32 or p.device != device or g.is_sparse or g.dtype != torch.float32
        for p, g in zip(ps, gs)
    ):
        raise ValueError("Requires dense FP32 parameters and gradients on one device")
    if loss.ndim != 0 or loss.device != device:
        raise ValueError("Expected a scalar loss on the parameter device")
    return ps, gs, loss.detach().float()


def _update(ps, gs, ds, loss, alpha):
    # A zero gradient cannot produce a decrease. Keep every positive dot intact.
    dot = torch.stack([(g * d).sum() for g, d in zip(gs, ds)]).sum()
    lr = torch.where(dot == 0, 0.0, alpha * loss.clamp_min(0) / dot)
    _check_finite([loss, dot, lr])
    torch._foreach_mul_(ds, lr)
    torch._foreach_sub_(ps, ds)
    return {"lr": lr}


class ActivationPolyak(torch.optim.Optimizer):
    """Scale linear weight gradients by inverse powers of input second moments.

    For diagonal scaling the denominator is (mean(x**2) + eps)**(rho/2).
    Set rho=0 for plain Polyak or rho=2 for inverse mean-square scaling.

    Call zero_grad before the training forward pass. Input statistics are
    pooled across uses of a weight and discarded after each step. Call
    close() to remove hooks before switching optimizers on the same model.
    """

    def __init__(self, model, alpha=0.25, eps=1e-3, rho=0.4):
        if not (math.isfinite(alpha) and alpha > 0 and math.isfinite(eps) and eps > 0):
            raise ValueError("alpha and eps must be finite and positive")
        if not math.isfinite(rho) or rho < 0:
            raise ValueError("rho must be finite and nonnegative")
        defaults = {"alpha": alpha, "eps": eps, "rho": rho}
        super().__init__(model.parameters(), defaults)
        self._moments = {}
        layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        self._linear = {m.weight for m in layers}
        self._handles = [m.register_forward_pre_hook(self._observe) for m in layers]

    def _observe(self, module, args):
        if not (module.training and torch.is_grad_enabled() and module.weight.requires_grad):
            return
        x = args[0].detach().reshape(-1, module.in_features)
        # Reduce in FP32 without materializing a matrix of squared inputs.
        squares = torch.linalg.vector_norm(x, dim=0, dtype=torch.float32).square_()
        count = x.shape[0]
        if module.weight in self._moments:
            previous, n = self._moments[module.weight]
            squares.add_(previous)
            count += n
        self._moments[module.weight] = squares, count

    def zero_grad(self, set_to_none=True):
        self._moments.clear()
        super().zero_grad(set_to_none=set_to_none)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._moments.clear()

    @torch.no_grad()
    def step(self, loss):
        group = self.param_groups[0]
        rho = group["rho"]
        ps, gs, loss = _inputs(group, loss)
        ds = []
        for p, g in zip(ps, gs):
            if p not in self._linear:
                # Biases, LayerNorm and standalone embeddings use the identity.
                ds.append(g.clone())
                continue
            if p not in self._moments:
                raise RuntimeError("Missing linear inputs. Call zero_grad before the forward pass.")
            squares, count = self._moments[p]
            moment = squares.div_(count)
            moment.add_(group["eps"])
            if rho != 2:
                moment.pow_(rho / 2)
            ds.append(g / moment)
        self._moments.clear()
        return _update(ps, gs, ds, loss, group["alpha"])
