import unittest
import torch
from radial_polyak import RadialPolyak
from train import parse_args

class TestRadial(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.alpha, args.beta, args.out), (.1, 4., 'runs/radial4'))
        self.assertEqual(parse_args(['--beta', '2']).beta, 2.)
        p = torch.nn.Parameter(torch.tensor([1., 0.]))
        p.grad = torch.tensor([1., 1.])
        opt = RadialPolyak([p])
        opt.step(torch.tensor(1.))
        # Direction (4, 1) gives a step size of 0.1 / 5.
        torch.testing.assert_close(p, torch.tensor([.92, -.02]))
        self.assertFalse(opt.state)

    def test_global_cancellation_and_missing_gradient(self):
        a,b,c = [torch.nn.Parameter(torch.ones(2)) for _ in range(3)]
        a.grad = torch.ones(2)
        b.grad = -a.grad
        opt = RadialPolyak([a,b,c],beta=4)
        stats = opt.step(torch.tensor(2.))
        self.assertEqual(float(stats['radial_fraction']),0.)
        torch.testing.assert_close(a,torch.full((2,),.95))
        torch.testing.assert_close(b,torch.full((2,),1.05))
        torch.testing.assert_close(c,torch.ones(2))

    def test_matches_flat_reference(self):
        for beta in (.5,1.,2.,4.,8.):
            for cap in (.03,100.):
                p=torch.nn.Parameter(torch.tensor([1.,2.])); q=torch.nn.Parameter(torch.tensor([-3.,4.,.5]))
                p.grad=torch.tensor([.3,-.7]); q.grad=torch.tensor([1.,.2,-.1])
                w=torch.cat([p.detach(),q.detach()]); g=torch.cat([p.grad,q.grad]); loss=torch.tensor(2.)
                d=g+(beta-1)*(w@g)/(w@w)*w
                eta=min(cap,float(.1*loss/(g@d)))
                opt=RadialPolyak([p,q],beta=beta,max_lr=cap); diag=opt.step(loss)
                torch.testing.assert_close(torch.cat([p.detach(),q.detach()]),w-eta*d)
                self.assertAlmostEqual(float(diag['lr']),eta,places=6)
                self.assertEqual(len(opt.state),0)
                if eta<cap: self.assertAlmostEqual(float(g@(eta*d)),.2,places=6)
    def test_zero_gradient(self):
        p=torch.nn.Parameter(torch.ones(2)); p.grad=torch.zeros_like(p)
        RadialPolyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p,torch.ones(2))
    def test_zero_weights(self):
        p=torch.nn.Parameter(torch.zeros(2)); p.grad=torch.ones_like(p)
        RadialPolyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p,torch.full((2,),-.05))
    def test_loss_floor(self):
        p=torch.nn.Parameter(torch.ones(2)); p.grad=torch.ones_like(p)
        RadialPolyak([p],loss_floor=2).step(torch.tensor(1.))
        torch.testing.assert_close(p,torch.ones(2))
    def test_nonfinite(self):
        p=torch.nn.Parameter(torch.ones(2)); p.grad=torch.full_like(p,float('nan'))
        with self.assertRaises(FloatingPointError): RadialPolyak([p]).step(torch.tensor(1.))
        torch.testing.assert_close(p,torch.ones(2))

if __name__=='__main__': unittest.main()
