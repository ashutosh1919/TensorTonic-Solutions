import numpy as np


def mean(x: list) -> float:
    x_sum = 0
    for num in x:
        x_sum += num
    return float(x_sum) / len(x)


def variance(x: list):
    x_mean = mean(x)
    dev_sum = 0
    for num in x:
        dev_sum += (num - x_mean) ** 2
    return float(dev_sum) / (len(x) - 1)


def sample_var_std(x: list) -> dict:
    """
    Returns sample variance and standard deviation as Python floats.
    """
    var = variance(x)
    stdev = np.sqrt(var)
    return {
        "variance": var,
        "std_dev": stdev
    }