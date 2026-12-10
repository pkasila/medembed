"""Independent numerical, factorial and patient-allocation contracts."""
import json
from pathlib import Path
import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from medembed.experiments.selection_factorial import ap_columns,selection_scores,contrast_weights,choose,OUT


class FactorialContracts(unittest.TestCase):
    def test_tied_ap_matches_sklearn(self):
        rng=np.random.default_rng(70);y=np.arange(37)%2;z=rng.integers(-2,3,size=(37,15))
        expected=[average_precision_score(y,z[:,i]) for i in range(z.shape[1])]
        np.testing.assert_allclose(ap_columns(y,z),expected,atol=1e-12,rtol=0)

    def test_selection_criteria_reference(self):
        rng=np.random.default_rng(71);x=rng.normal(size=(23,7));y=rng.choice([-1,0,1],size=(23,5))
        y[:,0]=1;y[:,1]=-1
        h=rng.normal(size=(3,4,7,5));values,eligible=selection_scores(x,y,h)
        ap=[];bce=[];known=y>=0
        for k in range(4):
            ap.append(np.mean([average_precision_score(y[y[:,j]>=0,j],(x@h[r,k])[y[:,j]>=0,j]) for r in range(3) for j in np.flatnonzero(eligible)]))
            bce.append(np.mean([(np.logaddexp(0,x@h[r,k])[known]-y[known]*(x@h[r,k])[known]).mean() for r in range(3)]))
        np.testing.assert_allclose(values['ap'],ap,atol=1e-12,rtol=0)
        np.testing.assert_allclose(values['bce'],bce,atol=1e-12,rtol=0)

    def test_uninformative_ap_never_switches_to_bce(self):
        x=np.ones((4,2));y=np.ones((4,5));h=np.zeros((3,2,2,5));h[:,1]=2
        values,eligible=selection_scores(x,y,h)
        self.assertFalse(eligible.any());self.assertEqual(choose(values['ap'],'ap'),0)
        self.assertEqual(choose(values['bce'],'bce'),1)
        values,_=selection_scores(x,np.full_like(y,-1),h)
        self.assertEqual(choose(values['ap'],'ap'),0);self.assertEqual(choose(values['bce'],'bce'),0)

    def test_factorial_contrasts_separate_known_effects(self):
        t,v,c=np.indices((2,2,2))*2-1
        z=7+2*t/2+3*v/2+4*c/2+5*t*v/4+6*t*c/4+8*v*c/4+9*t*v*c/8
        expected={'train':2,'validation':3,'criterion':4,'train_x_validation':5,'train_x_criterion':6,'validation_x_criterion':8,'train_x_validation_x_criterion':9}
        for key,w in contrast_weights().items():
            self.assertAlmostEqual(float((z*w).sum()),expected[key]);self.assertEqual(w.sum(),0)

    def test_full_support_candidates_replay_previous_predictions(self):
        root=Path('runs/selection-factorial')
        if not (root/'candidates-50-50.npz').exists():self.skipTest('Candidate artifact unavailable')
        from types import SimpleNamespace
        from medembed.core import load_cache,with_bias
        from medembed.experiments.selection_factorial import RATES,PENALTIES
        import itertools
        config=json.loads(Path('runs/full/protocol.json').read_text());manifest=json.loads(Path('runs/full/manifest.json').read_text())
        args=SimpleNamespace(cache=Path('runs/cache'),device='cpu',image_batch=8)
        data,_,_=load_cache(args,config,manifest);x=with_bias(data['test'][0])
        old=json.loads(Path('runs/strengthened/tuned-50.json').read_text())['methods']['text']
        index=list(itertools.product(RATES,PENALTIES)).index((old['rate'],old['l2']))
        with np.load(root/'candidates-50-50.npz') as a:
            sgd=a['text_sgd'][:,:,index];lp=a['lp_text'][:,:,0]
        with np.load('runs/strengthened/tuned-50-text.npz') as a:
            np.testing.assert_allclose(np.einsum('ed,crdj->crej',x,sgd).reshape(72,202,5),a['logits'],atol=1e-12,rtol=0)
        with np.load('runs/peer-comparison/shared_validation-50.npz') as a:
            np.testing.assert_allclose(np.einsum('ed,crdj->crej',x,lp).reshape(72,202,5),a['lp_text_40'],atol=1e-12,rtol=0)

    def test_allocation_and_shared_candidate_bank(self):
        if not (OUT/'budget-50.npz').exists():self.skipTest('Factorial artifacts unavailable')
        manifest=json.loads((OUT/'manifest.json').read_text());vp=set(manifest['validation_patients']);ep=set(manifest['expert_patients'])
        tp={r['patient'] for cohort in manifest['cohorts'] for r in cohort}
        self.assertFalse(tp&vp or tp&ep or vp&ep)
        for indices in manifest['small_validation_indices']:
            self.assertEqual(len(indices),100);self.assertEqual(len(set(indices)),100)
        with np.load(OUT/'budget-50.npz') as selected:
            selected_heads=selected['heads'];selected_indices=selected['selection']
            for ti,n in enumerate((40,50)):
                with np.load(OUT/f'candidates-50-{n}.npz') as candidates:
                    banks={m:candidates[m] for m in ('text_sgd','lp_text')}
                    for vi in range(2):
                        for qi in range(2):
                            for ci in range(24):
                                for mi,method in enumerate(('text_sgd','lp_text')):
                                    index=selected_indices[ti,vi,qi,ci,mi]
                                    np.testing.assert_array_equal(selected_heads[ti,vi,qi,ci,:,mi],banks[method][ci,:,index])


if __name__=='__main__':unittest.main()
