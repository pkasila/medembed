"""Regression checks for actual encoder updates and the CPU-equivalent forward path."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer
from torch.nn import functional as F

import medembed.finetuning.finetune_encoder as ft


class PartialFineTuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def visual(self):
        torch.manual_seed(431)
        v=nn.Module()
        v.trunk=VisionTransformer(img_size=32,patch_size=8,embed_dim=32,depth=2,num_heads=4,
                                 num_classes=0,global_pool='token')
        v.head=nn.Linear(32,16,bias=False)
        return v.eval()

    def test_bootstrap_ap_matches_sklearn_with_ties_and_zero_weights(self):
        from sklearn.metrics import average_precision_score
        y=np.array([1,0,1,0,1,0]);z=np.array([.8,.8,.4,.4,.1,.1])
        for w in [np.ones(6),np.array([0,2,3,0,1,4]),np.array([2,0,0,5,2,1])]:
            self.assertAlmostEqual(ft.weighted_ap_sorted(y,z,w),average_precision_score(y,z,sample_weight=w),places=14)

    def test_cls_forward_and_all_last_block_gradients_match_full_forward(self):
        v=self.visual();images=torch.randn(3,3,32,32)
        with torch.no_grad():tokens=ft.prefix(v,images)
        errors=ft.verify_tail(v,tokens)
        self.assertLess(errors['output_max_error'],1e-5)
        with torch.no_grad():
            reference=F.normalize(v.head(v.trunk(images)),dim=-1)
            actual=ft.tail_cls(v,tokens)
        torch.testing.assert_close(reference,actual,atol=1e-5,rtol=1e-5)

    def test_only_last_block_and_classifier_change(self):
        v=self.visual();head=nn.Linear(16,5)
        for p in v.parameters():p.requires_grad_(False)
        for p in v.trunk.blocks[-1].parameters():p.requires_grad_(True)
        before={k:x.clone() for k,x in v.state_dict().items()}
        with torch.no_grad():tokens=ft.prefix(v,torch.randn(3,3,32,32))
        opt=ft.optimizer_for(v,head,True,0.001)
        target=torch.tensor([[1.,0.,-1.,1.,0.],[0.,1.,1.,-1.,0.],[1.,0.,1.,0.,1.]])
        (ft.bce_sum(head(ft.tail_cls(v,tokens)),target)/(target>=0).sum()).backward();opt.step()
        changed=[k for k,x in v.state_dict().items() if not torch.equal(x,before[k])]
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith('trunk.blocks.1.') for k in changed),changed)

    def test_microbatch_gradient_uses_effective_batch_known_label_count(self):
        torch.manual_seed(324)
        x=torch.randn(7,4);y=torch.tensor([[1.,-1.],[-1.,-1.],[0.,1.],[1.,0.],[-1.,1.],[0.,-1.],[1.,1.]])
        a=nn.Linear(4,2);b=copy.deepcopy(a)
        count=max(1,int((y>=0).sum()))
        (ft.bce_sum(a(x),y)/count).backward()
        for i in range(0,len(x),3):(ft.bce_sum(b(x[i:i+3]),y[i:i+3])/count).backward()
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-7,rtol=1e-5)
        empty=ft.bce_sum(a(x),torch.full_like(y,-1))
        self.assertEqual(float(empty.detach()),0.)

    def test_skipping_unlabelled_rows_preserves_adamw_and_empty_batch_momentum(self):
        torch.manual_seed(128)
        a=nn.Linear(4,2);b=copy.deepcopy(a)
        oa=torch.optim.AdamW(a.parameters(),lr=.003);ob=torch.optim.AdamW(b.parameters(),lr=.003)
        x=torch.randn(7,4);y=torch.tensor([[1.,0.],[-1.,-1.],[0.,1.],[1.,0.],[-1.,-1.],[0.,1.],[1.,1.]])
        for target in [y,torch.full_like(y,-1)]:
            count=max(1,int((target>=0).sum()));oa.zero_grad();ob.zero_grad()
            (ft.bce_sum(a(x),target)/count).backward()
            active=(target>=0).any(dim=1)
            if active.any():(ft.bce_sum(b(x[active]),target[active])/count).backward()
            else:
                for p in b.parameters():p.grad=torch.zeros_like(p)
            oa.step();ob.step()
            for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-5)

    def test_checkpoint_restores_adamw_and_rng_for_identical_next_update(self):
        torch.manual_seed(89);a=nn.Linear(4,2);opt=torch.optim.AdamW(a.parameters(),lr=.003)
        x=torch.randn(5,4);y=torch.ones(5,2)
        def step(model,optim):
            optim.zero_grad();ft.bce_sum(model(x+torch.randn_like(x)*.01),y).backward();optim.step()
        step(a,opt)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'state.pt'
            ft.save_torch(path,{'head':a.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state()})
            step(a,opt)
            expected=copy.deepcopy(a.state_dict())
            b=nn.Linear(4,2);other=torch.optim.AdamW(b.parameters(),lr=.003)
            state=torch.load(path,weights_only=True);b.load_state_dict(state['head']);other.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng'])
            step(b,other)
            for k,v in b.state_dict().items():torch.testing.assert_close(v,expected[k],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
