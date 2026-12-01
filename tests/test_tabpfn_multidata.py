"""Mixed-feature inference contracts and complete new-dataset execution gates."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from test_tabpfn import FakeClassifier
from tabdpt_ext.tabpfn_adapter import TabPFNComparison, smoke_parity
from tabdpt_ext.backbone import TabularEncoder
from tabdpt_ext.contracts import RawDataset, fingerprint
from tabdpt_ext.data import prepare_dataset
from tabdpt_ext.preparation import prepare_grid
import run_tabpfn as runner
from check_tabpfn_repeat import check as repeat_check
from check_tabpfn_inputs import check as input_check


class MixedClassifier(FakeClassifier):
    suggestions = []
    def set_params(self, **params):
        self.suggestions.append(params['categorical_features_indices'])
        return self


def fixture(name, split_seed, preprocessing_policy, **kwargs):
    rng = np.random.default_rng(17)
    n = 60
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=list('abcdef'),
                     index=pd.Index([f'{name}:{i}' for i in range(n)], name='row_id'))
    types = {c: 'numeric' for c in X}
    if name == 'credit-g':
        X['job'] = ['a', 'b', 'c'] * (n//3)
        X['housing'] = ['own', 'rent'] * (n//2)
        types.update(job='categorical', housing='categorical')
        X.loc[X.index[0], 'housing'] = np.nan
    raw = RawDataset(X, pd.Series(['no', 'yes']*(n//2), index=X.index, name='target'),
                     types, {'dataset': name, 'openml_id': 31 if name=='credit-g' else 1494,
                             'openml_version': '1', 'source_sha256': f'fixture-{name}'})
    return prepare_dataset(raw, split_seed=split_seed, preprocessing_policy=preprocessing_policy)


class MixedAdapterTests(unittest.TestCase):
    def setUp(self):
        FakeClassifier.fits = []
        MixedClassifier.suggestions = []
        self.X = pd.DataFrame({'amount': [1., 2., 3., 4.],
                               'job': ['b', 'a', np.nan, 'b'],
                               'housing': ['rent', 'own', 'rent', 'own']}, index=['t0','t1','t2','t3'])
        self.types = {'amount': 'numeric', 'job': 'categorical', 'housing': 'categorical'}
        self.y = pd.Series(['no','yes','no','yes'], index=self.X.index)
        self.Q = pd.DataFrame({'amount': [5., np.nan, 7.], 'job': [np.nan,'b','unknown'],
                               'housing': ['own','rent','own']}, index=['q0','q1','q2'])
        self.mask = self.Q.isna().to_numpy()
        self.a = TabPFNComparison(MixedClassifier, self.X, self.y, ('no','yes'), self.types)

    def test_same_training_only_codes_as_tabdpt_and_unknown_not_donor(self):
        encoded = TabularEncoder().fit(self.X, self.types).transform(self.X)
        np.testing.assert_array_equal(encoded, self.a.encoded_X)
        before = fingerprint(self.a.encoding_identity())
        result = self.a.predict(self.Q, self.mask, 'M1')
        self.assertEqual(result.unknown_category_counts, {'job': 1})
        self.assertEqual(MixedClassifier.suggestions, [[1,2]])
        np.testing.assert_array_equal(FakeClassifier.fits[0][0], encoded)
        self.assertEqual(fingerprint(self.a.encoding_identity()), before)
        self.assertNotIn('unknown', self.a.encoder.categories_['job'])

    def test_categorical_mask_is_full_original_column_without_mutation(self):
        X, Q = self.X.copy(deep=True), self.Q.copy(deep=True)
        out = self.a.predict(self.Q, self.mask, 'M3')
        np.testing.assert_array_equal(out.context_column_mask, self.mask)
        selected = [np.isnan(x).all(0).tolist() for x,_ in FakeClassifier.fits]
        self.assertIn([False,True,False], selected)
        self.assertIn([True,False,False], selected)
        for context, labels in FakeClassifier.fits:
            np.testing.assert_array_equal(labels, self.y)
            self.assertEqual(context.shape, self.X.shape)
        assert_frame_equal(self.X, X); assert_frame_equal(self.Q, Q)

    def test_mixed_mask_order_batch_parity_and_repairs(self):
        # Unknowns are excluded here: a naturally observed unseen category uses
        # native missing-value handling, but is not a synthetic missing column.
        q = self.Q.iloc[:2]
        repaired = q.fillna({'amount': 2., 'job': 'a'})
        diagnostics = smoke_parity(self.a, q, repaired, self.mask[:2])
        self.assertTrue(all(v==0 for k,v in diagnostics.items() if k!='tolerance'))
        for method in ('I1','I2'):
            self.a.predict(repaired, self.mask[:2], method)
            np.testing.assert_array_equal(FakeClassifier.fits[-1][0], self.a.encoded_X)

    def test_wide_numeric_schema_preserves_values_and_masks(self):
        X = pd.DataFrame(np.arange(40*41).reshape(40,41).astype(float),
                         columns=[f'f{i}' for i in range(41)], index=[f't{i}' for i in range(40)])
        y = pd.Series(['no','yes']*20, index=X.index)
        Q = X.iloc[:3].copy(); Q.index=['q0','q1','q2']; Q.iloc[:,::2]=np.nan
        a = TabPFNComparison(FakeClassifier, X, y, ('no','yes'))
        out = a.predict(Q, Q.isna().to_numpy(), 'M3')
        self.assertEqual(out.probabilities.shape, (3,2))
        np.testing.assert_array_equal(a.encoded_X, X.to_numpy())
        np.testing.assert_array_equal(out.context_column_mask, Q.isna())
        self.assertEqual(a.categorical_indices, [])

    def test_schema_all_missing_training_and_label_overlap_rejected(self):
        with self.assertRaises(ValueError):
            TabPFNComparison(MixedClassifier, self.X, self.y, ('no','yes'), dict(reversed(list(self.types.items()))))
        bad=self.X.copy();bad['job']=np.nan
        with self.assertRaisesRegex(ValueError, 'all-missing'):
            TabPFNComparison(MixedClassifier, bad, self.y, ('no','yes'), self.types)
        q=self.Q.copy();q.index=['t0','q1','q2']
        with self.assertRaisesRegex(ValueError,'overlap'):
            self.a.predict(q,self.mask,'M1')


class MultiDatasetRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/preparation_validation.json').read_text())
        config['datasets']=['credit-g','qsar-biodegradation']
        with patch('tabdpt_ext.preparation.load_dataset',side_effect=fixture):
            prepare_grid(config,self.root/'val',progress=None)
            prepare_grid({**config,'query_split':'test'},self.root/'inputs_test',progress=None)
        for name,value in [('code_state',{'dirty':False,'commit':'test-commit'}),
                           ('verify_runtime',{'fixture':True}),('model_factory',MixedClassifier)]:
            p=patch.object(runner,name,return_value=value);p.start();self.addCleanup(p.stop)

    def call(self,dataset,stage,out=None,prerequisite=None,reverse=False,repeat=None):
        args=['--dataset',dataset,'--stage',stage,'--prepared',str(self.root/('inputs_test' if stage=='test' else 'val')),
              '--checkpoint','unused','--output',str(out or self.root/dataset/stage)]
        if prerequisite:args+=['--prerequisite',str(prerequisite)]
        if reverse:args+=['--reverse-method-order']
        if repeat:args+=['--repeat-check',str(repeat)]
        with contextlib.redirect_stdout(io.StringIO()):return runner.main(args)

    def test_dataset_selection_and_pilot_are_separate_from_complete_grid(self):
        for dataset in ('credit-g','qsar-biodegradation'):
            rows=runner.plan(self.root/'val','validation',dataset)
            self.assertEqual(len(rows),18);self.assertTrue(all(x['dataset']==dataset for x in rows))
            pilot=runner.plan(self.root/'val','pilot',dataset)
            self.assertEqual(len(pilot),2);self.assertEqual({r['mechanism'] for r in pilot},{'mcar','shared_columns'})
            self.call(dataset,'smoke');smoke=self.root/dataset/'smoke/COMPLETE.json'
            self.call(dataset,'pilot',prerequisite=smoke)
            done=json.loads((self.root/dataset/'pilot/COMPLETE.json').read_text())
            self.assertEqual((done['n_conditions'],done['n_records']),(2,12))
            with self.assertRaisesRegex(ValueError,'Expected validation'):
                self.call(dataset,'test',prerequisite=self.root/dataset/'pilot/COMPLETE.json')
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            runner.plan(self.root/'val','validation','typo')

    def test_mixed_full_chain_repeat_gate_and_cross_model_input_check(self):
        ds='credit-g';root=self.root/ds
        self.call(ds,'smoke');smoke=root/'smoke/COMPLETE.json'
        self.call(ds,'validation',prerequisite=smoke)
        with self.assertRaisesRegex(ValueError,'repeat-check'):
            self.call(ds,'test',prerequisite=root/'validation/COMPLETE.json')
        self.call(ds,'validation',out=root/'validation_repeat',prerequisite=smoke,reverse=True)
        gate=root/'VALIDATION_REPEAT_PASSED.json'
        runner.write_json(gate,repeat_check(root/'validation',root/'validation_repeat'))
        self.call(ds,'test',prerequisite=root/'validation_repeat/COMPLETE.json',repeat=gate)
        done=runner.verified_completion(root/'test/COMPLETE.json',stage='test')
        self.assertEqual(done['n_records'],108)
        # Synthetic TabDPT-shaped artifacts exercise identity checking; these
        # are fixtures, not evidence of actual cross-model experiment results.
        dpt=root/'dpt_fixture';dpt.mkdir();hashes={}
        for p in (root/'test').glob('*/DONE.json'):
            d=dpt/p.parent.name;(d/'predictions').mkdir(parents=True)
            (d/'results.jsonl').write_bytes((p.parent/'results.jsonl').read_bytes())
            hashes[p.parent.name]=runner.file_sha256(d/'results.jsonl')
            runner.write_json(d/'run.json', {'input_artifacts': json.loads((p.parent/'input_artifacts.json').read_text())})
            for method in runner.METHODS:
                pred=json.loads((p.parent/f'{method}.json').read_text())
                pred['probabilities']=[[.5,.5]]*len(pred['query_ids'])
                runner.write_json(d/'predictions'/f'{method}.json',pred)
        runner.write_json(dpt/'BATCH_COMPLETE.json',{'results_sha256':hashes})
        self.assertEqual(input_check(root/'test',dpt)['status'],'passed')
        run=next(dpt.glob('*/run.json'));original=run.read_text();obj=json.loads(original)
        obj['input_artifacts']['query_knn']['sha256']='changed'
        runner.write_json(run,obj)
        with self.assertRaisesRegex(ValueError,'query_knn'):
            input_check(root/'test',dpt)
        run.write_text(original)
        pred=next(dpt.glob('*/predictions/M3.json'));obj=json.loads(pred.read_text())
        obj['context_column_mask'][0][0]=not obj['context_column_mask'][0][0];runner.write_json(pred,obj)
        with self.assertRaisesRegex(ValueError,'context_column_mask'):
            input_check(root/'test',dpt)
        report=json.loads(gate.read_text());report['tolerance']=1.;runner.write_json(gate,report)
        with self.assertRaisesRegex(ValueError,'stale'):
            self.call(ds,'test',prerequisite=root/'validation_repeat/COMPLETE.json',repeat=gate)

    def test_other_dataset_prerequisite_rejected_before_inference(self):
        self.call('credit-g','smoke')
        with patch.object(runner,'run_condition',side_effect=AssertionError('must not infer')):
            with self.assertRaisesRegex(ValueError,'configuration differs'):
                self.call('qsar-biodegradation','validation',prerequisite=self.root/'credit-g/smoke/COMPLETE.json')


if __name__=='__main__': unittest.main()
