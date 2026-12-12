"""Global radial-amplified Polyak step, with no persistent moment tensors."""
import math
import torch


class RadialPolyak(torch.optim.Optimizer):
    """beta=1 is ordinary Polyak; beta>1 amplifies the radial gradient.

    All active parameters are treated as one vector, including biases and norms.
    Parameters must be FP32, gradients dense, and on a single device.
    Call step(loss) after backward (with unscaled, averaged gradients).
    """
    def __init__(self, params, alpha=0.1, beta=2.0, max_lr=0.3, eps=1e-12,
                 loss_floor=0.0):
        if not all(math.isfinite(x) for x in (alpha, beta, max_lr, eps, loss_floor)) or min(alpha, beta, max_lr, eps) <= 0:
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
        # FP32 reductions, no host synchronization on the normal path.
        w2 = torch.stack([p.square().sum() for p in ps]).sum()
        wg = torch.stack([(p*g).sum() for p, g in zip(ps, gs)]).sum()
        g2 = torch.stack([g.square().sum() for g in gs]).sum()
        proj = wg / w2.clamp_min(c['eps'])
        # Use explicit projected direction and g dot d, matching the prototype.
        # beta=1 shortcut avoids constructing a redundant projected gradient.
        ds = gs if c['beta'] == 1 else [g + ((c['beta']-1)*proj)*p for p,g in zip(ps,gs)]
        denom = g2 if c['beta'] == 1 else torch.stack([(g*d).sum() for g,d in zip(gs,ds)]).sum()
        raw = c['alpha'] * (loss.detach().float() - c['loss_floor']).clamp_min(0) / denom.clamp_min(c['eps'])
        lr = raw.clamp(max=c['max_lr'])
        # A nonfinite update is an error, not a silent skip. This scalar check
        # synchronizes CUDA once per step; correctness takes priority here.
        if not bool(torch.isfinite(torch.stack([loss.detach().float(), w2, wg, g2, denom, raw])).all()):
            raise FloatingPointError('Nonfinite loss or gradient statistics')
        # No weight decay or renormalization, and gradients are left intact.
        torch._foreach_sub_(ps, torch._foreach_mul(ds, lr))
        return dict(lr=lr, capped=(raw > c['max_lr']).float(),
                    weight_norm=w2.sqrt(), grad_norm=g2.sqrt(),
                    radial_fraction=(wg.square()/w2.clamp_min(c['eps'])/g2.clamp_min(c['eps'])).clamp(0,1),
                    radial_dot=wg)
