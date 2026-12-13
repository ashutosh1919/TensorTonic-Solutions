import numpy as np


def find_percentile(x: list, p: float) -> float:
    # consider x is sorted
    h = (p / 100.0) * (len(x) - 1)
    if h != float(int(h)):
        h_cur = x[int(h)]
        h_next = x[int(h) + 1]
        t = h - int(h)
        return h_cur * (1 - t) + h_next * t
    return float(x[int(h)])


def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns the requested percentiles as a float64 array.
    """
    y = sorted(x)
    return np.array([
        find_percentile(y, q_i) for q_i in q
    ])
