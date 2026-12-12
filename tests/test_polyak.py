import unittest

import torch

from polyak import Polyak, RelativePolyak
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


class TestRelativePolyak(unittest.TestCase):
    def test_alpha_decay_keeps_direction_fixed(self):
        w = torch.tensor([.02, -1., 0.])
        g = torch.tensor([.1, .1, -.3])
        d = (w.square() + 1e-6).pow(.25) * g
        p = torch.nn.Parameter(w.clone())
        p.grad = g.clone()
        opt = RelativePolyak([p], power=.5, alpha_tau=20000, loss_floor=.5)
        for step, alpha in ((0, .1), (10000, .08), (20000, .05), (40000, .02)):
            for t in (step, torch.tensor(step)):
                with self.subTest(t=t):
                    p.detach().copy_(w)
                    stats = opt.step(torch.tensor(2.), completed_steps=t)
                    self.assertAlmostEqual(float(stats['alpha']), alpha)
                    torch.testing.assert_close(p, w - 1.5 * alpha * d / (g @ d))
                    torch.testing.assert_close((p - w) @ g, torch.tensor(-1.5 * alpha))
                    self.assertEqual(opt.param_groups[0]['power'], .5)
                    self.assertEqual(opt.param_groups[0]['alpha'], .1)
                    self.assertFalse(opt.state)

    def test_alpha_decay_settings(self):
        args = parse_args(['--relative-power', '.5', '--alpha-tau', '20000'])
        self.assertEqual((args.relative_tau, args.alpha_tau, args.max_lr), (None, 20000, None))
        self.assertEqual(args.out, 'runs/relative-p0.5-alpha-tau20000')
        self.assertEqual(parse_args(['--out', 'custom', '--alpha-tau', '10']).out, 'custom')
        p = torch.nn.Parameter(torch.ones(2))
        for tau in (-1, 0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                RelativePolyak([p], alpha_tau=tau)
        with self.assertRaisesRegex(ValueError, 'completed_steps'):
            RelativePolyak([p], alpha_tau=20000).step(torch.tensor(1.))

    def test_inverse_quadratic_decay(self):
        w = torch.tensor([.02, -1., 0.])
        g = torch.tensor([.1, .1, -.3])
        p = torch.nn.Parameter(w.clone())
        p.grad = g.clone()
        opt = RelativePolyak([p], power=.5, tau=20000)
        for step, expected in ((0, .5), (10000, .4), (20000, .25), (40000, .1)):
            for t in (step, torch.tensor(step)):
                with self.subTest(t=t):
                    p.detach().copy_(w)
                    stats = opt.step(torch.tensor(2.), completed_steps=t)
                    d = (w.square() + 1e-6).pow(expected / 2) * g
                    self.assertAlmostEqual(float(stats['power']), expected)
                    torch.testing.assert_close(p, w - .2 * d / (g @ d))
                    torch.testing.assert_close((p - w) @ g, torch.tensor(-.2))
                    self.assertEqual(opt.param_groups[0]['power'], .5)
                    self.assertFalse(opt.state)

    def test_decay_options(self):
        a = parse_args(['--relative-tau', '20000'])
        self.assertEqual((a.relative_tau, a.relative_power, a.relative_eps, a.max_lr),
                         (20000, .5, 1e-6, None))
        self.assertEqual(a.out, 'runs/relative-p0.5-tau20000')
        self.assertIsNone(parse_args(['--relative-power', '.5']).relative_tau)
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        for tau in (-1, 0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                RelativePolyak([p], tau=tau)
        with self.assertRaisesRegex(ValueError, 'completed_steps'):
            RelativePolyak([p], tau=20000).step(torch.tensor(1.))

    def test_fractional_and_limiting_powers(self):
        for power in (0., .5, 1., 2.):
            with self.subTest(power=power):
                a = torch.nn.Parameter(torch.tensor([1., -.02]))
                b = torch.nn.Parameter(torch.tensor([0., .01]))
                a.grad = torch.tensor([.1, .1])
                b.grad = torch.tensor([-.3, .5])
                w = torch.cat([a.detach(), b.detach()]).double()
                g = torch.cat([a.grad, b.grad]).double()
                opt = RelativePolyak([a, b], power=power)
                opt.step(torch.tensor(2.))
                d = (w.square() + 1e-6).pow(power / 2) * g
                delta = torch.cat([a.detach(), b.detach()]).double() - w
                torch.testing.assert_close(delta, -.2 * d / (g @ d), atol=2e-7, rtol=2e-6)
                self.assertAlmostEqual(float(g @ delta), -.2, places=6)
                self.assertFalse(opt.state)
                if power == .5:
                    self.assertAlmostEqual(float(delta[0] / delta[1]), 7.06666, places=4)
                if power == 2.:
                    self.assertEqual(opt.state_dict(), RelativePolyak([a, b]).state_dict())

    def test_fractional_options(self):
        a = parse_args(['--relative-power', '.5'])
        self.assertEqual((a.relative_power, a.relative_eps, a.out, a.max_lr),
                         (.5, 1e-6, 'runs/relative-p0.5', None))
        self.assertEqual(parse_args(['--relative-eps', '1e-6']).relative_power, 2.)
        for power in (-.5, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                RelativePolyak([torch.nn.Parameter(torch.ones(2))], power=power)

    def test_matches_closed_form_across_parameters(self):
        p = torch.nn.Parameter(torch.tensor([[.01, -.02], [0., .03]]))
        q = torch.nn.Parameter(torch.tensor([-.01, .002]))
        unused = torch.nn.Parameter(torch.ones(2))
        p.grad, q.grad = torch.tensor([[1., 1.], [-.5, .3]]), torch.tensor([.5, -1.])
        w = torch.cat([p.detach().flatten(), q.detach()])
        g = torch.cat([p.grad.flatten(), q.grad])
        d = (w.double().square() + 1e-6) * g
        expected = -.2 * d / (g.double() @ d)
        opt = RelativePolyak([p, q, unused])
        stats = opt.step(torch.tensor(2.))
        delta = torch.cat([p.detach().flatten(), q.detach()]) - w
        torch.testing.assert_close(delta, expected.float())
        torch.testing.assert_close(g @ delta, torch.tensor(-.2))
        torch.testing.assert_close(torch.cat([p.grad.flatten(), q.grad]), g)
        torch.testing.assert_close(unused, torch.ones(2))
        self.assertGreater(float(delta[2]), 0.)
        self.assertGreater(float(stats['lr']), .3)
        self.assertFalse(bool(stats['capped']))
        self.assertFalse(opt.state_dict()['state'])

    def test_zero_weight_and_tiny_dot(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([1e-4, -1e-4])
        opt = RelativePolyak([p])
        opt.step(torch.tensor(1.))
        torch.testing.assert_close(p.grad @ p, torch.tensor(-.1))
        before = p.detach().clone()
        p.grad.zero_()
        stats = opt.step(torch.tensor(1.))
        self.assertEqual(float(stats['lr']), 0.)
        torch.testing.assert_close(p, before)

    def test_optional_cap_and_floor(self):
        p = torch.nn.Parameter(torch.tensor([0., -1.]))
        p.grad = torch.ones(2)
        opt = RelativePolyak([p], eps=.25, max_lr=.01, loss_floor=1.)
        self.assertTrue(bool(opt.step(torch.tensor(2.))['capped']))
        torch.testing.assert_close(p, torch.tensor([-.0025, -1.0125]))
        before = p.detach().clone()
        opt.step(torch.tensor(.5))
        torch.testing.assert_close(p, before)

    def test_options(self):
        a = parse_args(['--relative-eps', '1e-6'])
        self.assertEqual((a.relative_eps, a.out, a.max_lr), (1e-6, 'runs/relative', None))
        for eps in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                RelativePolyak([torch.nn.Parameter(torch.ones(1))], eps=eps)


class TestSinkGDPolyak(unittest.TestCase):
    def test_global_direction_and_predicted_decrease(self):
        # Independently compute a rectangular matrix and a vector direction.
        g = torch.tensor([[1., -2., 3.], [4., .5, -1.]])
        v = torch.tensor([-.25, .75])
        for rounds in (1, 5):
            with self.subTest(rounds=rounds):
                p = torch.nn.Parameter(torch.zeros_like(g))
                q = torch.nn.Parameter(torch.zeros_like(v))
                p.grad, q.grad = g.clone(), v.clone()
                d = g.clone()
                for _ in range(rounds):
                    d = d / d.square().mean(1, keepdim=True).sqrt()
                    d = d / d.square().mean(0, keepdim=True).sqrt()
                u = v / v.square().mean().sqrt()
                dot = (g * d).sum() + v @ u
                opt = Polyak([p, q], sinkgd_iters=rounds, alpha=.2, loss_floor=.5)
                stats = opt.step(torch.tensor(2.))
                eta = .2 * (2. - .5) / (dot + 1e-12)
                torch.testing.assert_close(stats['lr'], eta)
                torch.testing.assert_close(p, -eta * d)
                torch.testing.assert_close(q, -eta * u)
                torch.testing.assert_close((g * p).sum() + v @ q, torch.tensor(-.3))
                torch.testing.assert_close(p.grad, g)
                torch.testing.assert_close(q.grad, v)
                self.assertFalse(opt.state_dict()['state'])

    def test_zero_rows_columns_and_cap(self):
        p = torch.nn.Parameter(torch.zeros(2, 2))
        p.grad = torch.tensor([[0., 0.], [-1., 0.]])
        opt = Polyak([p], sinkgd_iters=5, max_lr=.01)
        stats = opt.step(torch.tensor(4.))
        self.assertTrue(bool(stats['capped']))
        torch.testing.assert_close(p, torch.tensor([[0., 0.], [.01 * 2**.5, 0.]]))
        before = p.detach().clone()
        p.grad.zero_()
        opt.step(torch.tensor(4.))
        torch.testing.assert_close(p, before)

    def test_additive_epsilon_and_floor(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([1., -1.])
        opt = Polyak([p], sinkgd_iters=1, eps=.5, loss_floor=1.)
        stats = opt.step(torch.tensor(2.))
        self.assertAlmostEqual(float(stats['lr']), .1 / 2.5)
        before = p.detach().clone()
        opt.step(torch.tensor(.5))
        torch.testing.assert_close(p, before)

    def test_nonfinite_fails_before_update(self):
        p = torch.nn.Parameter(torch.ones(2, 3))
        p.grad = torch.full_like(p, float('inf'))
        with self.assertRaises(FloatingPointError):
            Polyak([p], sinkgd_iters=5).step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.ones_like(p))

    def test_options(self):
        args = parse_args(['--sinkgd-iters', '5'])
        self.assertEqual((args.sinkgd_iters, args.out), (5, 'runs/sinkgd-5'))
        self.assertEqual(parse_args([]).sinkgd_iters, 0)
        for invalid in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                Polyak([torch.nn.Parameter(torch.ones(2))], sinkgd_iters=invalid)


if __name__ == '__main__':
    unittest.main()
