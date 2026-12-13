from collections import Counter
import numpy as np


def mean(x: list) -> float:
    x_sum = 0
    for num in x:
        x_sum += num
    return (x_sum * 1.0) / len(x)


def median(x: list) -> float:
    n = len(x)
    if n % 2 == 1:
        return float(x[n // 2])
    else:
        return (x[n//2 - 1] + x[n//2]) / 2.0


def mode(x: list) -> float:
    freq = dict()
    for num in x:
        if num in freq:
            freq[num] += 1
        else:
            freq[num] = 1
    max_num, max_ct = -1, 0
    for num, fr in freq.items():
        if fr > max_ct:
            max_num, max_ct = num, fr
    return max_num


def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    y = sorted(x)
    return {
        "mean": mean(y),
        "median": median(y),
        "mode": mode(y)
    }
    