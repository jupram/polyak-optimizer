"""Global Polyak step with no per-parameter state."""
import math
import torch


def _check_finite(values):
    ok = torch.isfinite(torch.stack(values)).all()
    if ok.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(ok, 'Nonfinite loss or gradient statistics')
    elif not bool(ok):
        raise FloatingPointError('Nonfinite loss or gradient statistics')


class Polyak(torch.optim.Optimizer):
    """Use one capped Polyak step size for all parameters with gradients.

    Call step(loss) after backward with dense, averaged FP32 gradients.
    """
    def __init__(self, params, alpha=0.1, *, max_lr=0.3,
                 eps=1e-12, loss_floor=0.0):
        values = (alpha, max_lr, eps)
        if not all(math.isfinite(x) for x in (*values, loss_floor)) or min(values) <= 0:
            raise ValueError('alpha, max_lr and eps must be finite and positive, and loss_floor must be finite')
        super().__init__(params, dict(alpha=alpha, max_lr=max_lr,
                                     eps=eps, loss_floor=loss_floor))
        if len(self.param_groups) != 1:
            raise ValueError('Polyak expects a single global parameter group')

    @torch.no_grad()
    def step(self, loss):
        c = self.param_groups[0]
        ps = [p for p in c['params'] if p.grad is not None]
        if not ps:
            raise RuntimeError('No gradients')
        gs = [p.grad for p in ps]
        device = ps[0].device
        if any(p.dtype != torch.float32 or p.device != device or g.is_sparse
               or g.dtype != torch.float32 for p, g in zip(ps, gs)):
            raise ValueError('Requires dense FP32 parameters and gradients on one device')
        g2 = torch.stack([g.square().sum() for g in gs]).sum()
        loss = loss.detach().float()
        gap = (loss - c['loss_floor']).clamp_min(0)
        raw = c['alpha'] * gap / g2.clamp_min(c['eps'])
        _check_finite([loss, g2, raw])
        lr = raw.clamp(max=c['max_lr'])
        torch._foreach_sub_(ps, torch._foreach_mul(gs, lr))
        return dict(lr=lr, capped=(raw > c['max_lr']).float())
