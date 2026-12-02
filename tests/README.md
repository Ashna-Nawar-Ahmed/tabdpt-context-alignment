# tests/

Unit tests for every module and script, written with the standard `unittest`
library. They use small synthetic data and run offline.

```bash
python -m unittest discover -s tests -v                       # everything
python -m unittest discover -s tests -p 'test_tabpfn*.py' -v  # TabPFN tests only
```

- In the CPU environment the 26 TabDPT model tests are skipped; all other
  tests run.
- In the TabDPT environment the model tests use a tiny random-weight TabDPT
  model. Set `TABDPT_CHECKPOINT=/path/to/tabdpt1_1.safetensors` to add the
  real-checkpoint parity test, and `TABDPT_TEST_DEVICE=cuda` to run on a GPU.
- The TabPFN tests replace the model with a stand-in estimator, so they do not
  need the `tabpfn` package or its checkpoint.

| Files | What they check |
| --- | --- |
| `test_data.py`, `test_missingness.py`, `test_imputation.py` | Splits, Diabetes zero policy, masks, training-only imputation |
| `test_preparation.py`, `test_feature_ranking.py`, `test_evaluation.py`, `test_contract_fixture.py` | Grid preparation, M4 ranking and partial masks, metrics and pairing |
| `test_backbone.py`, `test_retrieval.py`, `test_alignment.py` | TabDPT adapter parity with upstream, retrieval, context masks |
| `test_random_context.py` | Random-context control: reproducible, nested across sizes, order-independent (runs without TabDPT) |
| `test_condition_batch.py` | Batch runner and its test-split guards, smoke gate, run comparison |
| `test_tabpfn*.py` | TabPFN adapter, stage chain, repeat/input checks, both reproducibility fixes |

`tabdpt_test_utils.py` holds shared helpers for the model tests.
