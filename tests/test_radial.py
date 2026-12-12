import unittest
import torch
from radial_polyak import RadialPolyak

class TestRadial(unittest.TestCase):
    def test_matches_flat_reference(self):
        for beta in (.5,1.,2.,8.):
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
