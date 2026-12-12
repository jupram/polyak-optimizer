"""Fractional Relative Polyak with a single global step size."""
import torch


def _check_finite(values):
    ok = torch.isfinite(torch.stack(values)).all()
    if ok.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(ok, 'Nonfinite loss or gradient statistics')
    elif not bool(ok):
        raise FloatingPointError('Nonfinite loss or gradient statistics')


class RelativePolyak(torch.optim.Optimizer):
    """Call step(loss) after backward with the averaged loss and gradients."""

    ALPHA = 0.20
    POWER = 0.5
    EPS = 1e-6

    def __init__(self, params):
        super().__init__(params, defaults={})
        if len(self.param_groups) != 1:
            raise ValueError('RelativePolyak expects a single global parameter group')

    @torch.no_grad()
    def step(self, loss):
        ps = [p for p in self.param_groups[0]['params'] if p.grad is not None]
        if not ps:
            raise RuntimeError('No gradients')
        gs = [p.grad for p in ps]
        device = ps[0].device
        if any(p.dtype != torch.float32 or p.device != device or g.is_sparse
               or g.dtype != torch.float32 for p, g in zip(ps, gs)):
            raise ValueError('Requires dense FP32 parameters and gradients on one device')
        if loss.ndim != 0 or loss.device != device:
            raise ValueError('Expected a scalar loss on the parameter device')
        loss = loss.detach().float()

        # Build d in temporary storage so the gradients remain unchanged.
        ds = torch._foreach_mul(ps, ps)
        torch._foreach_add_(ds, self.EPS)
        torch._foreach_pow_(ds, self.POWER / 2)
        torch._foreach_mul_(ds, gs)

        # A zero gradient cannot produce a decrease. Keep every positive dot intact.
        dot = torch.stack([(g * d).sum() for g, d in zip(gs, ds)]).sum()
        lr = torch.where(dot == 0, 0., self.ALPHA * loss.clamp_min(0) / dot)
        _check_finite([loss, dot, lr])
        torch._foreach_mul_(ds, lr)
        torch._foreach_sub_(ps, ds)
        return dict(lr=lr)
