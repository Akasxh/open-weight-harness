import importlib.util
import unittest
import numpy as np

from wsp_studio.contrast import select, zero_parameters, apply_set


class TestSelection(unittest.TestCase):
    def test_rank_signed_mean_then_index(self):
        z=[[1,-2,-2,-1,5],[-1,2,2,1,-5]]
        u=[[7,1,1,1,-8],[0,0,0,0,0]]
        gain=[1,1,1,2,0]
        plan=select(z,u,[1,-1],gain,limit=2)
        self.assertEqual(plan.contributions,(7,-2,-2,-1,-40))
        self.assertEqual((plan.adverse,plan.weight,plan.single),((1,2),(0,3),(1,)))
        self.assertTrue(plan.distinct)
        self.assertEqual(select(z,u,[1,-1],gain,limit=1).distinct,False)

    def test_empty_and_failures(self):
        z=[[1.,0.],[-1.,0.]]
        u=[[2,1],[0,0]]
        plan=select(z,u,[1,-1],[1,1])
        self.assertEqual(plan.adverse,())
        self.assertFalse(plan.distinct)
        for labels in ([1,1],[1,0],[True,False],[1],[[1,-1]],[-1,np.nan]):
            with self.assertRaises(ValueError):
                select(z,u,labels,[1,1])
        for k in (0,True,65,2.0):
            with self.assertRaises(ValueError):
                select(z,u,[1,-1],[1,1],limit=k)
        with self.assertRaises(ValueError):
            select(z,[[1],[3]],[1,-1],[1,1])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"optional PyTorch")
    def test_norm_including_bias_and_failure_cleanup(self):
        import torch
        for biased in (True,False):
            m=torch.nn.Sequential(torch.nn.LayerNorm(4,bias=biased)).eval()
            if biased:
                with torch.no_grad():
                    m[0].bias.copy_(torch.tensor([1.,2.,0.,0.]))
            x=torch.tensor([[1.,2.,3.,4.]])
            base=m(x).clone()
            patches=zero_parameters(m,"0",[1,3])
            self.assertEqual(len(patches),1+biased)
            if biased:
                self.assertEqual(patches[1].indices,(1,))
            gold=base.clone()
            gold[:,[1,3]]=0
            with self.assertRaisesRegex(RuntimeError,"aborted"):
                with apply_set(m,patches) as receipts:
                    self.assertTrue(torch.equal(m(x),gold))
                    raise RuntimeError("aborted")
            self.assertTrue(torch.equal(m(x),base))
            self.assertTrue(all(r.before==r.restored for r in receipts))
            for bad in ([0,0],[-1],[4],[True],[]):
                with self.assertRaises(ValueError):
                    zero_parameters(m,"0",bad)
            with self.assertRaises(ValueError):
                with apply_set(m,patches*2):
                    self.fail()
