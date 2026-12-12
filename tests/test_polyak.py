import unittest

import torch

from polyak import RelativePolyak


class TestRelativePolyak(unittest.TestCase):
    def test_global_update_uses_current_weights(self):
        matrix = torch.nn.Parameter(torch.tensor([[1., -2.], [.02, 0.]]))
        bias = torch.nn.Parameter(torch.tensor([.001, -.5]))
        unused = torch.nn.Parameter(torch.ones(2))
        matrix.grad = torch.tensor([[.1, -.1], [.2, -.2]])
        bias.grad = torch.tensor([.3, .1])
        g = torch.cat([matrix.grad.flatten(), bias.grad])
        opt = RelativePolyak([matrix, bias, unused])

        for loss in (torch.tensor(2.), torch.tensor(1.5)):
            w = torch.cat([matrix.detach().flatten(), bias.detach()])
            d = (w.square() + 1e-6).pow(.25) * g
            eta = .20 * loss / (g @ d)
            stats = opt.step(loss)
            after = torch.cat([matrix.detach().flatten(), bias.detach()])
            torch.testing.assert_close(stats['lr'], eta)
            torch.testing.assert_close(after, w - eta * d)
            torch.testing.assert_close(g @ (after - w), -.20 * loss)
            torch.testing.assert_close(torch.cat([matrix.grad.flatten(), bias.grad]), g)
            torch.testing.assert_close(unused, torch.ones(2))
            self.assertFalse(opt.state_dict()['state'])

    def test_zero_weights_and_tiny_positive_dot(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([1e-4, -1e-4])
        RelativePolyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p, torch.tensor([-1000., 1000.]))

    def test_zero_gradient_or_loss_skips_update(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = RelativePolyak([p])
        for grad, loss in ((0., 1.), (1., 0.)):
            p.grad = torch.full_like(p, grad)
            self.assertEqual(float(opt.step(torch.tensor(loss))['lr']), 0.)
            torch.testing.assert_close(p, torch.ones(2))

    def test_nonfinite_fails_before_update(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = RelativePolyak([p])
        for grad, loss in ((float('inf'), 1.), (1., float('nan'))):
            p.grad = torch.full_like(p, grad)
            with self.assertRaises(FloatingPointError):
                opt.step(torch.tensor(loss))
            torch.testing.assert_close(p, torch.ones(2))

    def test_missing_gradients(self):
        p = torch.nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, 'No gradients'):
            RelativePolyak([p]).step(torch.tensor(1.))

    def test_single_parameter_group(self):
        p = torch.nn.Parameter(torch.ones(2))
        q = torch.nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(ValueError, 'single global'):
            RelativePolyak([{'params': [p]}, {'params': [q]}])


if __name__ == '__main__':
    unittest.main()
