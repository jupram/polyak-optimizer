"""Global Polyak step with no per-parameter state."""
import math
import torch


def _check_finite(values):
    ok = torch.isfinite(torch.stack(values)).all()
    if ok.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(ok, 'Nonfinite loss or gradient statistics')
    elif not bool(ok):
        raise FloatingPointError('Nonfinite loss or gradient statistics')


def _decay(initial, completed_steps, tau):
    if completed_steps is None:
        raise ValueError('Pass completed_steps for inverse quadratic decay')
    return initial / (1 + (completed_steps / tau) ** 2)


def _sinkgd_direction(grad, iterations, eps):
    """Alternate row and column RMS normalization on a private gradient copy."""
    d = grad.clone()
    if d.ndim <= 1:
        # Give vectors the same RMS scale as the normalized matrices.
        rms = torch.linalg.vector_norm(d) / math.sqrt(max(1, d.numel()))
        return d.div_(rms.clamp_min_(eps))

    matrix = d.flatten(1)
    for _ in range(iterations):
        for dim in (1, 0):
            norm = torch.linalg.vector_norm(matrix, dim=dim, keepdim=True)
            rms = norm.div_(math.sqrt(matrix.size(dim)))
            matrix.div_(rms.clamp_min_(eps))
    return matrix.view_as(grad)


class Polyak(torch.optim.Optimizer):
    """Use one capped Polyak step size for all parameters with gradients.

    Call step(loss) after backward with dense, averaged FP32 gradients.
    Set sinkgd_iters > 0 to normalize the direction before computing the step.
    """
    def __init__(self, params, alpha=0.1, *, max_lr=0.3,
                 eps=1e-12, loss_floor=0.0, sinkgd_iters=0, alpha_tau=None):
        values = (alpha, eps) if max_lr is None else (alpha, max_lr, eps)
        if not all(math.isfinite(x) for x in (*values, loss_floor)) or min(values) <= 0:
            raise ValueError('alpha, max_lr and eps must be finite and positive, and loss_floor must be finite')
        if type(sinkgd_iters) is not int or sinkgd_iters < 0:
            raise ValueError('sinkgd_iters must be a nonnegative integer')
        defaults = dict(alpha=alpha, max_lr=max_lr, eps=eps, loss_floor=loss_floor)
        if alpha_tau is not None:
            if not math.isfinite(alpha_tau) or alpha_tau <= 0:
                raise ValueError('alpha_tau must be finite and positive')
            defaults['alpha_tau'] = alpha_tau
        if sinkgd_iters:
            defaults['sinkgd_iters'] = sinkgd_iters
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError('Polyak expects a single global parameter group')

    def _direction(self, ps, gs, c):
        iters = c.get('sinkgd_iters', 0)
        if iters:
            ds = [_sinkgd_direction(g, iters, c['eps']) for g in gs]
            # Positive rescaling preserves signs, so every g*d is nonnegative.
            dot = torch.stack([(g * d).sum() for g, d in zip(gs, ds)]).sum()
            return ds, dot + c['eps']
        dot = torch.stack([g.square().sum() for g in gs]).sum()
        return gs, dot.clamp_min(c['eps'])

    @torch.no_grad()
    def step(self, loss, *, completed_steps=None):
        c = self.param_groups[0]
        # Device scalar clocks keep schedules dynamic during CUDA graph replay.
        alpha = c['alpha']
        if 'alpha_tau' in c:
            alpha = _decay(alpha, completed_steps, c['alpha_tau'])
        if 'tau' in c:
            power = _decay(c.get('power', 2.0), completed_steps, c['tau'])
            c = dict(c, power=power)
        ps = [p for p in c['params'] if p.grad is not None]
        if not ps:
            raise RuntimeError('No gradients')
        gs = [p.grad for p in ps]
        device = ps[0].device
        if any(p.dtype != torch.float32 or p.device != device or g.is_sparse
               or g.dtype != torch.float32 for p, g in zip(ps, gs)):
            raise ValueError('Requires dense FP32 parameters and gradients on one device')
        loss = loss.detach().float()
        gap = (loss - c['loss_floor']).clamp_min(0)
        ds, denom = self._direction(ps, gs, c)
        # No feasible descent for an all-zero gradient. Keep every positive dot intact.
        raw = torch.where(denom == 0, 0., alpha * gap / denom)
        _check_finite([loss, denom, raw])
        lr = raw if c['max_lr'] is None else raw.clamp(max=c['max_lr'])
        if ds is gs:
            ds = torch._foreach_mul(gs, lr)
        else:
            torch._foreach_mul_(ds, lr)
        torch._foreach_sub_(ps, ds)
        stats = dict(lr=lr, capped=(raw > lr).float())
        if 'alpha_tau' in c:
            stats['alpha'] = alpha
        if 'tau' in c:
            stats['power'] = c['power']
        return stats


class RelativePolyak(Polyak):
    """Minimize sum(dw**2 / (w**2 + eps)**(power/2)) at fixed predicted decrease."""

    def __init__(self, params, alpha=0.1, *, eps=1e-6, power=2.0, tau=None,
                 max_lr=None, loss_floor=0.0, alpha_tau=None):
        if not math.isfinite(power) or power < 0:
            raise ValueError('power must be finite and nonnegative')
        super().__init__(params, alpha, eps=eps, max_lr=max_lr, loss_floor=loss_floor,
                         alpha_tau=alpha_tau)
        if power != 2.0:
            self.param_groups[0]['power'] = power
        if tau is not None:
            if not math.isfinite(tau) or tau <= 0:
                raise ValueError('tau must be finite and positive')
            self.param_groups[0]['tau'] = tau

    def _direction(self, ps, gs, c):
        ds = torch._foreach_mul(ps, ps)
        torch._foreach_add_(ds, c['eps'])
        power = c.get('power', 2.0)
        if torch.is_tensor(power):
            exponent = power / 2
            for d in ds:
                d.pow_(exponent)
        elif power != 2.0:
            torch._foreach_pow_(ds, power / 2)
        torch._foreach_mul_(ds, gs)
        dot = torch.stack([(g * d).sum() for g, d in zip(gs, ds)]).sum()
        return ds, dot
