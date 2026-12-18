"""Correções aplicadas separadamente a cada família pré-definida."""
import numpy as np
from scipy.stats import false_discovery_control


def adjust(table):
    p = table.p_value.to_numpy()
    valid = np.isfinite(p)
    table["p_holm"] = table["p_bh"] = np.nan
    if valid.any():
        order = np.argsort(p[valid])
        ranks = np.arange(valid.sum(), 0, -1)
        holm = np.minimum(1, np.maximum.accumulate(p[valid][order] * ranks))
        table.loc[valid, "p_holm"] = holm[np.argsort(order)]
        table.loc[valid, "p_bh"] = false_discovery_control(p[valid])
    return table


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
                     where=np.asarray(b) != 0)
