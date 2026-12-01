"""Small integration fixture, explicitly synthetic and not project evidence."""
import numpy as np
import pandas as pd


def integration_fixture():
    """Tiny numeric example (12 training rows, 4 queries, 6 features) with known masks and contexts."""
    columns = [f"F{i}" for i in range(1, 7)]
    train = pd.DataFrame(np.arange(72, dtype=float).reshape(12, 6), columns=columns,
                         index=pd.Index([f"train:{i}" for i in range(12)], name="row_id"))
    train.iloc[2, 0] = np.nan
    y = pd.Series(["negative", "positive"] * 6, index=train.index, name="target")
    query = pd.DataFrame(np.arange(24, dtype=float).reshape(4, 6) + .5, columns=columns,
                         index=pd.Index([f"query:{i}" for i in range(4)], name="row_id"))
    natural = np.zeros(query.shape, bool)
    natural[1, 0] = True
    query = query.mask(natural)
    synthetic = np.zeros(query.shape, bool)
    synthetic[0, [1, 3, 5]] = True
    masked = query.mask(synthetic)
    contexts = np.tile(np.arange(4), (4, 1))
    return {"X_train": train, "y_train": y, "X_query_clean": query,
            "X_query_masked": masked, "natural_missing_mask": natural,
            "synthetic_mask": synthetic, "combined_missing_mask": natural | synthetic,
            "context_indices": contexts, "context_row_ids": train.index.to_numpy()[contexts],
            "classes": ("negative", "positive"),
            "feature_types": dict.fromkeys(columns, "numeric")}
