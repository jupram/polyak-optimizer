"""Global radial Polyak step with no persistent moments."""
import math
import torch


DEFAULT_BETA = 4.0


def _check_finite(values):
    ok = torch.isfinite(torch.stack(values)).all()
    if ok.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(ok, 'Nonfinite loss or gradient statistics')
    elif not bool(ok):
        raise FloatingPointError('Nonfinite loss or gradient statistics')


class RadialPolyak(torch.optim.Optimizer):
    """Amplify the gradient along the global weight vector by beta (default 4).

    Call step(loss) after backward with dense, averaged FP32 gradients.
    Only parameters with gradients contribute to the projection.
    """
    def __init__(self, params, alpha=0.1, beta=DEFAULT_BETA, max_lr=0.3,
                 eps=1e-12, loss_floor=0.0):
        values = (alpha, beta, max_lr, eps)
        if not all(math.isfinite(x) for x in (*values, loss_floor)) or min(values) <= 0:
            raise ValueError('alpha, beta, max_lr, eps must be finite and positive')
        super().__init__(params, dict(alpha=alpha, beta=beta, max_lr=max_lr,
                                     eps=eps, loss_floor=loss_floor))
        if len(self.param_groups) != 1:
            raise ValueError('RadialPolyak expects a single global parameter group')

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
        w2 = torch.stack([p.square().sum() for p in ps]).sum()
        wg = torch.stack([(p * g).sum() for p, g in zip(ps, gs)]).sum()
        g2 = torch.stack([g.square().sum() for g in gs]).sum()
        eps = c['eps']
        correction = (c['beta'] - 1) * (wg / w2.clamp_min(eps))
        direction = [g + correction * p for p, g in zip(ps, gs)]
        denom = torch.stack([(g * d).sum() for g, d in zip(gs, direction)]).sum()
        loss = loss.detach().float()
        gap = (loss - c['loss_floor']).clamp_min(0)
        raw = c['alpha'] * gap / denom.clamp_min(eps)
        lr = raw.clamp(max=c['max_lr'])
        energy = wg.square() / w2.clamp_min(eps)
        _check_finite([loss, w2, wg, g2, energy, denom, raw])
        torch._foreach_sub_(ps, torch._foreach_mul(direction, lr))
        return dict(lr=lr, capped=(raw > c['max_lr']).float(), radial_dot=wg,
                    radial_fraction=(energy / g2.clamp_min(eps)).clamp(0, 1))
