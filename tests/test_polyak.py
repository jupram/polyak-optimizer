import unittest

import torch
from torch import nn

from polyak import ActivationPolyak


class TestActivationPolyak(unittest.TestCase):
    def test_fractional_and_endpoint_directions(self):
        x = torch.tensor([[0.01, 2.0, 8.0], [0.03, 4.0, 1.0]])
        moment = x.square().mean(0) + 0.001
        for rho, denom in [
            (0.0, torch.ones_like(moment)),
            (0.4, moment.pow(0.2)),
            (0.5, moment.sqrt().sqrt()),
            (1.0, moment.sqrt()),
            (2.0, moment),
        ]:
            with self.subTest(rho=rho):
                model = nn.Linear(3, 2)
                opt = ActivationPolyak(model, rho=rho)
                self.addCleanup(opt.close)
                model(x).sum().backward()
                w, b = model.weight, model.bias
                old_w, old_b = w.detach().clone(), b.detach().clone()
                d = w.grad / denom
                db = b.grad.clone()
                eta = 0.25 / ((w.grad * d).sum() + b.grad.square().sum())
                opt.step(torch.tensor(1.0))
                torch.testing.assert_close(w, old_w - eta * d)
                torch.testing.assert_close(b, old_b - eta * db)
                self.assertEqual(opt.state_dict()["param_groups"][0]["rho"], rho)

    def test_invalid_rho(self):
        model = nn.Linear(3, 2)
        for rho in (-0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "rho"):
                ActivationPolyak(model, rho=rho)
        for name in ("alpha", "eps"):
            for value in (0.0, -1.0, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    ActivationPolyak(model, **{name: value})

    def test_zero_loss_and_tiny_dot(self):
        model = nn.Linear(2, 1, bias=False)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        nn.init.zeros_(model.weight)
        for loss in (0.0, 1.0):
            opt.zero_grad()
            model(torch.tensor([[1e-4, -1e-4]])).sum().backward()
            opt.step(torch.tensor(loss))
            torch.testing.assert_close(model.weight, loss * torch.tensor([[-1250.0, 1250.0]]))

    def test_missing_and_nonfinite_gradients(self):
        model = nn.Linear(1, 1)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        with self.assertRaisesRegex(RuntimeError, "No gradients"):
            opt.step(torch.tensor(1.0))
        old = model.weight.detach().clone()
        (model(torch.ones(1, 1)) * float("inf")).sum().backward()
        with self.assertRaises(FloatingPointError):
            opt.step(torch.tensor(1.0))
        torch.testing.assert_close(model.weight, old)

    def test_two_layers_one_global_step(self):
        torch.manual_seed(4)
        model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
        opt = ActivationPolyak(model, alpha=0.2, eps=0.01, rho=2.0)
        self.addCleanup(opt.close)
        for scale in (1.0, 4.0):
            opt.zero_grad()
            x = torch.randn(2, 5, 3) * scale
            x[..., 1] = 0
            hidden = model[:2](x)
            loss = model[2](hidden).square().mean()
            loss.backward()
            params = list(model.parameters())
            before = [p.detach().clone() for p in params]
            buffers = [p.grad.data_ptr() for p in params]
            grads = [p.grad.clone() for p in params]
            directions = [
                grads[0] / (x.square().mean((0, 1)) + 0.01),
                grads[1],
                grads[2] / (hidden.detach().square().mean((0, 1)) + 0.01),
                grads[3],
            ]
            eta = 0.2 * loss.detach() / sum((g * d).sum() for g, d in zip(grads, directions))
            stats = opt.step(loss)
            torch.testing.assert_close(stats["lr"], eta)
            for p, old, ptr, d in zip(params, before, buffers, directions):
                torch.testing.assert_close(p, old - eta * d)
                self.assertEqual(p.grad.data_ptr(), ptr)
                torch.testing.assert_close(p.grad, eta * d)
            drop = sum((g * (old - p)).sum() for g, old, p in zip(grads, before, params))
            torch.testing.assert_close(drop, 0.2 * loss)
            self.assertFalse(opt.state_dict()["state"])

    def test_pools_by_sample_and_ignores_evaluation(self):
        model = nn.Linear(2, 1, bias=False)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        a, b = torch.tensor([[1.0, 3.0]]), torch.tensor([[2.0, 1.0], [4.0, 1.0]])
        model(a * 100)
        opt.zero_grad()
        model.eval()
        model(a * 100)
        model.train()
        with torch.no_grad():
            model(b * 100)
        (model(a).sum() + model(b).sum()).backward()
        old = model.weight.detach().clone()
        g = model.weight.grad.clone()
        d = g / (torch.cat([a, b]).square().mean(0) + 1e-3).pow(0.2)
        opt.step(torch.tensor(1.0))
        torch.testing.assert_close(model.weight, old - 0.25 * d / (d * g).sum())
        with self.assertRaisesRegex(RuntimeError, "Missing linear inputs"):
            opt.step(torch.tensor(1.0))

    def test_tied_embedding_uses_head_inputs_once(self):
        model = nn.Sequential(nn.Embedding(5, 3), nn.Linear(3, 5, bias=False))
        model[1].weight = model[0].weight
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        opt.zero_grad()
        weight = model[0].weight
        old = weight.detach().clone()
        ids = torch.tensor([0, 1, 1, 4])
        loss = model(ids).square().mean()
        loss.backward()
        g = weight.grad.clone()
        d = g / (old[ids].square().mean(0) + 1e-3).pow(0.2)
        opt.step(loss)
        torch.testing.assert_close(weight, old - 0.25 * loss * d / (g * d).sum())

    def test_bad_loss_preserves_accumulated_gradients(self):
        model = nn.Linear(2, 3)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        for scale in (2.0, 3.0):
            model(torch.full((1, 2), scale)).sum().backward()
        before = [(p.detach().clone(), p.grad.clone()) for p in model.parameters()]
        with self.assertRaises(FloatingPointError):
            opt.step(torch.tensor(float("nan")))
        for p, (old, grad) in zip(model.parameters(), before):
            torch.testing.assert_close(p, old)
            torch.testing.assert_close(p.grad, grad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA memory counters")
    def test_step_uses_less_than_one_weight_buffer(self):
        # Include a partial block in the column reduction.
        model = nn.Linear(2048, 2049, device="cuda", bias=False)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        x = torch.randn(2, 2048, device="cuda")
        loss = model(x).square().mean()
        loss.backward()
        g = model.weight.grad
        direction = g / (x.square().mean(0) + 0.001).pow(0.2)
        eta = 0.25 * loss.detach() / (g * direction).sum()
        del direction
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual = opt.step(loss)["lr"]
        extra = torch.cuda.max_memory_allocated() - baseline
        self.assertLess(extra, model.weight.nbytes)
        torch.testing.assert_close(actual, eta, rtol=1e-5, atol=0)

    def test_zero_gradient_and_nonfinite_loss(self):
        model = nn.Linear(2, 3)
        opt = ActivationPolyak(model)
        self.addCleanup(opt.close)
        old = model.weight.detach().clone()
        for loss in (1.0, float("nan")):
            opt.zero_grad()
            (model(torch.zeros(1, 2)) * 0).sum().backward()
            if loss == 1.0:
                self.assertEqual(opt.step(torch.tensor(loss))["lr"].item(), 0.0)
            else:
                with self.assertRaises(FloatingPointError):
                    opt.step(torch.tensor(loss))
            torch.testing.assert_close(model.weight, old)
