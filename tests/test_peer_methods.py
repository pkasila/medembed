"""Parity with pinned released source and binary adaptation edge cases."""
import ast
import contextlib
import io
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.linalg import eigh
from medembed.experiments.peer_methods import ss_text,lp_text,unit

SOURCE=Path('runs/peer-comparison/upstream')


def node_source(path,name):
    source=path.read_text();tree=ast.parse(source)
    return next(ast.get_source_segment(source,node) for node in tree.body if getattr(node,'name',None)==name)


class PeerContracts(unittest.TestCase):
    def test_ss_released_solver(self):
        path=SOURCE/'sstext.py'
        if not path.exists():self.skipTest('Pinned upstream source unavailable')
        space={'torch':torch,'np':np,'device':'cpu'}
        exec(node_source(path,'ss_text_solver'),space)
        rng=np.random.default_rng(123)
        x=unit(rng.normal(size=(17,8))).astype(np.float32)
        t=unit(rng.normal(size=(2,8))).astype(np.float32)
        for labels in (np.arange(17)%2,np.ones(17,dtype=int)):
            for plus in (False,True):
                class Model(torch.nn.Module):
                    def __init__(self):
                        super().__init__();self.adapter=SimpleNamespace(prototypes=torch.nn.Parameter(torch.tensor(t.copy())),logit_scale=torch.tensor(np.log(10.),dtype=torch.float32))
                    def forward(self,x):
                        p=self.adapter.prototypes
                        return torch.nn.functional.normalize(x,dim=1)@torch.nn.functional.normalize(p,dim=1).T*10
                with np.errstate(divide='ignore'),contextlib.redirect_stdout(io.StringIO()):
                    _,model=space['ss_text_solver'](torch.tensor(x),torch.tensor(labels),Model(),np.arange(2),balanced_importance=not plus,repel=plus)
                actual=unit(model.adapter.prototypes.detach().numpy())
                np.testing.assert_allclose(ss_text(x,labels,t,10.,plus),actual,atol=2e-6,rtol=2e-6)

    def test_lp_released_training_loop(self):
        if not (SOURCE/'lptext_adapters.py').exists():self.skipTest('Pinned upstream source unavailable')
        source=(SOURCE/'lptext_adapters.py').read_text();tree=ast.parse(source)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LinearProbe2')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train')
        text=ast.get_source_segment(source,method)
        # Mechanical CPU port, fixed last checkpoint and shared initial bias.
        import textwrap
        text=textwrap.dedent(text).replace('.cuda()','').replace('epochs = 200','epochs = 20').replace('if acc_val >= best_acc:','if True:')
        text=text.replace('classifier.weight.data = centroids[0]', 'classifier.weight.data = centroids[0]\n        classifier.bias.data = torch.tensor(initial_bias,dtype=torch.float32)')
        rng=np.random.default_rng(7);x=unit(rng.normal(size=(16,8))).astype(np.float32);y=np.arange(16)%2
        t=unit(rng.normal(size=(2,8))).astype(np.float32);seed=37
        # Port normalizes features once; initialize reference with those same vectors.
        x=unit(x.astype(float)).astype(np.float32)
        initial_bias=np.random.default_rng(seed).uniform(-1/np.sqrt(8),1/np.sqrt(8),2)
        import copy
        space={'torch':torch,'nn':torch.nn,'np':np,'eigh':eigh,'random':random,'device':'cpu','Variable':torch.autograd.Variable,'copy':copy,'initial_bias':initial_bias}
        for name in ('get_one_hot','compute_centroids','compute_centroids_alpha','calculate_lr_w','calculate_lr_alpha','calculate_init_alpha'):
            exec(node_source(SOURCE/'lptext_utils.py',name),space)
        exec(text,space);model=SimpleNamespace(text_embeds=torch.tensor(t))
        with contextlib.redirect_stdout(io.StringIO()):space['train'](model,x,y,x,y)
        expected=model.classifier.weight.detach().numpy()+model.best_alpha.detach().numpy().reshape(2,1)*t
        actual,bias=lp_text(x,y,t,seed,steps=(20,))[20]
        np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=3e-4)
        np.testing.assert_allclose(bias,model.classifier.bias.detach().numpy(),atol=3e-4,rtol=3e-4)

    def test_unknown_labels_and_missing_outcomes(self):
        rng=np.random.default_rng(9);x=unit(rng.normal(size=(12,8)));t=unit(rng.normal(size=(2,8)))
        y=np.ones(12,dtype=int);y[:3]=-1
        np.testing.assert_allclose(ss_text(x,y,t,20,True),ss_text(x[3:],y[3:],t,20,True))
        np.testing.assert_allclose(ss_text(x,np.full(12,-1),t,20),t)
        for h,b in lp_text(x,y,t,3,steps=(40,200)).values():self.assertTrue(np.isfinite(h).all() and np.isfinite(b).all())
        for h,b in lp_text(x,np.full(12,-1),t,3).values():np.testing.assert_allclose(h,t)




class BudgetAndEquationContracts(unittest.TestCase):
    def test_paper_stationary_solution_before_repulsion(self):
        from medembed.experiments.peer_methods import ss_text_plus_paper
        rng=np.random.default_rng(21);x=unit(rng.normal(size=(18,8)));t=unit(rng.normal(size=(2,8)));y=np.arange(18)%2
        counts=np.bincount(y,minlength=2);sums=np.stack([x[y==k].sum(0) for k in (0,1)])
        w=t+counts[:,None]/len(y)*sums;tau=1/85
        np.testing.assert_allclose(-sums/(len(y)*tau)+(w-t)/(counts[:,None]*tau),0,atol=1e-12)
        corrected=unit(w-unit(w-w[::-1]))
        np.testing.assert_allclose(ss_text_plus_paper(x,y,t),corrected,atol=1e-12)

    def test_strict_budget_and_independent_selection(self):
        import json
        root=Path('runs/peer-comparison')
        if not (root/'total_budget-500.json').exists():self.skipTest('Full study not ready')
        for n in (50,100,250,500):
            m=json.loads((root/f'total_budget-{n}.json').read_text())
            self.assertEqual(m['support_patients_per_fit']+m['tune_patients_per_fit'],n)
            self.assertEqual(m['actual_used_patients']['lp_text'],n)
            self.assertEqual(m['actual_used_patients']['text_sgd'],n)
            self.assertEqual(len(m['text_sgd_params']),24)
            self.assertEqual(len(m['lp_selected_step']),24)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
