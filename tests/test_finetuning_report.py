"""Scientific report regressions: negative effects, table parsing and artifact integrity."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import medembed.reports.write_finetuning_report as report
from medembed.reports.audit_coursework import latex_table_to_markdown, table_rows


class FineTuningReportTests(unittest.TestCase):
    def test_numeric_table_roundtrip(self):
        source=report.table('Сравнение','tab:test',['Метод','Δ'],[['Текст','−0,0312']],[.6,.4])
        self.assertEqual(table_rows(latex_table_to_markdown(source),'| Метод | Δ'),[['Текст','−0,0312']])
        self.assertEqual(source.count('\\caption'),1)

    def fixture(self,root):
        root.mkdir(exist_ok=True)
        methods={};selected={}
        for i,m in enumerate(report.METHODS):
            selected[m]={'rate':.001,'epoch':5,'validation_macro_ap':.62}
            methods[m]={}
            for dataset,n in [('expert',5),('external',4)]:
                ap=([.5,.6,.51,.57] if dataset=='expert' else [.45,.5,.46,.52])[i]
                methods[m][dataset]={'macro_ap':ap,'macro_auroc':.7,
                    'per_seed':[{'seed':seed,'macro_ap':ap,'macro_auroc':.7,
                                 'classes':[{'ap':ap,'auroc':.7,'positive':20,'negative':30} for _ in range(n)]} for seed in [17,29,43]]}
            for rate in [.0003,.001,.003]:
                for seed in [17,29,43]:
                    path=root/'candidates'/f'{m}-lr{rate:g}-seed{seed}';path.mkdir(parents=True)
                    (path/'complete.json').write_text(json.dumps({'method':m,'rate':rate,'seed':seed,
                        'trainable_parameters':7090437 if m.startswith('partial') else 2565,
                        'seconds':1.,'peak_rss_mib':100.,'history':[{'epoch':e,'macro_ap':.6} for e in [1,5,10]]}))
        rows=[]
        for dataset in ['expert','external']:
            for contrast in report.CONTRASTS:
                delta=-.03 if dataset=='expert' else .02
                rows.append({'dataset':dataset,'contrast':contrast,'estimate':delta,
                             'ordinary_ci_95':[delta-.008,delta+.008],'simultaneous_ci_95':[delta-.01,delta+.01]})
        (root/'metrics.json').write_text(json.dumps({'selected':selected,'methods':methods}))
        (root/'uncertainty.json').write_text(json.dumps({'contrasts':rows}))
        np.savez(root/'predictions.npz',placeholder=np.array([]))
        (root/'cache-completion.json').write_text(json.dumps({'timings_seconds':{'train':3.,'validation':10.}}))
        completion={'candidates':36,'selected_models':12}
        for name,suffix in [('metrics','json'),('predictions','npz'),('uncertainty','json')]:
            completion[f'{name}_sha256']=hashlib.sha256((root/f'{name}.{suffix}').read_bytes()).hexdigest()
        (root/'completion.json').write_text(json.dumps(completion))

    def test_negative_internal_effect_is_reported_without_reversing_sign(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            full = root / 'runs/full'
            full.mkdir(parents=True)
            (full / 'metrics.json').write_text(json.dumps({'primary': {
                'size': 500, 'delta_macro_ap': 0.0325, 'interval_95': [0.0039, 0.0676],
            }}))
            with patch.object(report,'ROOT',root), patch.object(report,'OUT',root):report.main()
            text=(root/'results.tex').read_text()
            self.assertIn('−0,0300 macro-AP',text)
            self.assertIn('верхняя граница одновременного интервала отрицательна',text)
            self.assertIn('+0,0200',text)
            self.assertIn('нижняя граница одновременного интервала положительна',text)
            self.assertIn('\\ref{app:finetuning-details}',text)
            self.assertEqual(text.count('\\begin{longtable}'),2)
            self.assertEqual((root/'per-finding.tex').read_text().count('\\begin{longtable}'),2)
            self.assertIn('20 / 30',(root/'per-finding.tex').read_text())

    def test_changed_metrics_rejected_before_report_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.fixture(root)
            (root/'metrics.json').write_text('{}')
            with patch.object(report,'OUT',root),self.assertRaises(AssertionError):report.main()
            self.assertFalse((root/'results.tex').exists())


if __name__=='__main__':unittest.main()
