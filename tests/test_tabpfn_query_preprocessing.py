"""Regression checks for a query-only, single-row preprocessing policy."""
from contextlib import contextmanager
import hashlib
import inspect
import unittest
from unittest.mock import patch

import numpy as np

from tabdpt_ext import query_reproducibility as qr
from tabdpt_ext.tabpfn_adapter import TabPFNComparison
from test_tabpfn import FakeClassifier
import pandas as pd


class ToyMember:
    def __init__(self):
        self.training = np.array([[5., 6.]])
        self.calls = []

    def transform_X_test(self, X):
        self.calls.append(len(X))
        # Model a batch-sensitive auxiliary feature while retaining original cols.
        return np.column_stack([X, np.full(len(X), len(X), dtype=X.dtype)])


class QueryPreprocessingTests(unittest.TestCase):
    def test_rowwise_matches_native_single_query_and_preserves_order(self):
        member = ToyMember();X = np.arange(12., dtype=np.float64).reshape(6, 2)
        expected = np.concatenate([member.transform_X_test(X[i:i+1]) for i in range(len(X))])
        member.calls.clear();train=member.training.copy();original=X.copy()
        output=qr.transform_rows(ToyMember.transform_X_test, member, X)
        np.testing.assert_array_equal(output,expected)
        np.testing.assert_array_equal(qr.transform_rows(ToyMember.transform_X_test,member,X[::-1])[::-1],expected)
        np.testing.assert_array_equal(X,original);np.testing.assert_array_equal(member.training,train)
        self.assertEqual(output.dtype,X.dtype);self.assertTrue(all(n==1 for n in member.calls))
        self.assertFalse(np.array_equal(ToyMember().transform_X_test(X),output))

    def test_native_inplace_operation_cannot_mutate_query(self):
        x=np.array([[1.,np.nan],[2.,3.]])
        original=x.copy()
        def native(member,row):
            row[np.isnan(row)]=0
            return row
        result=qr.transform_rows(native,None,x)
        np.testing.assert_array_equal(x,original)
        np.testing.assert_array_equal(result,[[1.,0.],[2.,3.]])

    def test_context_restored_after_success_and_failure(self):
        native=ToyMember.transform_X_test
        digest=hashlib.sha256(inspect.getsource(native).encode()).hexdigest()
        with patch.object(qr,'_native_member_class',return_value=ToyMember),patch.object(qr,'NATIVE_METHOD_SHA256',digest):
            with qr.canonical_query_preprocessing():
                out=ToyMember().transform_X_test(np.zeros((3,2)))
                np.testing.assert_array_equal(out[:,-1],[1,1,1])
            self.assertIs(ToyMember.transform_X_test,native)
            with self.assertRaisesRegex(ValueError,'failure'):
                with qr.canonical_query_preprocessing():raise ValueError('failure')
            self.assertIs(ToyMember.transform_X_test,native)

    def test_changed_native_code_refused_without_installing_hook(self):
        native=ToyMember.transform_X_test
        with patch.object(qr,'_native_member_class',return_value=ToyMember):
            with self.assertRaisesRegex(RuntimeError,'changed'):
                with qr.canonical_query_preprocessing():pass
        self.assertIs(ToyMember.transform_X_test,native)

    def test_adapter_applies_factory_context_to_fit_and_predict(self):
        state={'active':False,'entered':0}
        @contextmanager
        def scope():
            state['active']=True;state['entered']+=1
            try:yield
            finally:state['active']=False
        class Scoped(FakeClassifier):
            def fit(self,X,y):
                assert state['active'];return super().fit(X,y)
            def predict_proba(self,X):
                assert state['active'];return super().predict_proba(X)
        def factory():return Scoped()
        factory.query_preprocessing_context=scope
        x=pd.DataFrame({'a':[1.,2.,3.,4.],'b':[4.,3.,2.,1.]},index=['t0','t1','t2','t3'])
        y=pd.Series(['no','yes','no','yes'],index=x.index)
        q=pd.DataFrame({'a':[1.,np.nan],'b':[np.nan,2.]},index=['q0','q1'])
        a=TabPFNComparison(factory,x,y,('no','yes'))
        a.predict(q,q.isna().to_numpy(),'M3')
        self.assertEqual(state['entered'],2);self.assertFalse(state['active'])


if __name__=='__main__':unittest.main()
