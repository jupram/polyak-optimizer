import unittest

import torch

from polyak import Polyak
from train import parse_args


class TestPolyak(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.alpha, args.max_lr, args.loss_floor, args.out),
                         (0.1, 0.3, 0.0, 'runs/polyak'))
        p = torch.nn.Parameter(torch.tensor([1., 0.]))
        p.grad = torch.tensor([1., 1.])
        opt = Polyak([p])
        stats = opt.step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.tensor([.95, -.05]))
        self.assertEqual(set(stats), {'lr', 'capped'})
        self.assertFalse(opt.state)

    def test_global_step_matches_flat_gradient(self):
        for cap in (.03, 100.):
            with self.subTest(cap=cap):
                p = torch.nn.Parameter(torch.tensor([1., 2.]))
                q = torch.nn.Parameter(torch.tensor([-3., 4., .5]))
                unused = torch.nn.Parameter(torch.ones(2))
                p.grad = torch.tensor([.3, -.7])
                q.grad = torch.tensor([1., .2, -.1])
                w = torch.cat([p.detach(), q.detach()])
                g = torch.cat([p.grad, q.grad])
                raw = .1 * (2. - .5) / float(g @ g)
                eta = min(cap, raw)
                opt = Polyak([p, q, unused], max_lr=cap, loss_floor=.5)
                stats = opt.step(torch.tensor(2.))
                torch.testing.assert_close(torch.cat([p.detach(), q.detach()]), w - eta * g)
                torch.testing.assert_close(torch.cat([p.grad, q.grad]), g)
                torch.testing.assert_close(unused, torch.ones(2))
                self.assertAlmostEqual(float(stats['lr']), eta, places=6)
                self.assertEqual(bool(stats['capped']), raw > cap)
                self.assertFalse(opt.state_dict()['state'])

    def test_zero_gradient(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.zeros_like(p)
        Polyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.ones(2))

    def test_zero_weights(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.ones_like(p)
        Polyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.full((2,), -.05))

    def test_loss_floor(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        stats = Polyak([p], loss_floor=2).step(torch.tensor(1.))
        self.assertEqual(float(stats['lr']), 0.)
        torch.testing.assert_close(p, torch.ones(2))

    def test_nonfinite(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.full_like(p, float('nan'))
        with self.assertRaises(FloatingPointError):
            Polyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.ones(2))


if __name__ == '__main__':
    unittest.main()
