import numpy as np
import torch


def aggregate_dct(dcts):
    """liste de dicts -> dict de tableaux empilés"""
    out = {}
    for k in dcts[0]:
        values = [d[k] for d in dcts]
        if isinstance(values[0], torch.Tensor):
            out[k] = torch.stack(values)
        else:
            out[k] = np.stack(values)
    return out
