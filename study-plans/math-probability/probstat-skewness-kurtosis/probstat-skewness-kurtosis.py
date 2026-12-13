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


def stdev(x: list):
    return np.sqrt(variance(x))


def fisher_skewness(x: list):
    dev_sum = 0
    x_mean = mean(x)
    x_stdev = stdev(x)
    n = len(x)
    for num in x:
        dev_sum += ((num - x_mean) / x_stdev) ** 3
    return dev_sum * (float(n) / ((n-1) * (n-2)))


def kurtosis(x: list):
    dev_sum = 0
    x_mean = mean(x)
    x_stdev = stdev(x)
    n = len(x)
    for num in x:
        dev_sum += ((num - x_mean) / x_stdev) ** 4
    return dev_sum * ((float(n) * (n + 1)) / ((n-1) * (n-2) * (n-3))) - (3.0 * (n-1) ** 2) / ((n-2) * (n-3))


def skewness_kurtosis(data: list) -> dict:
    """
    Returns adjusted statistics and their interpretations in a dictionary.
    """
    fisher = fisher_skewness(data)
    kurt = kurtosis(data)

    skewness = "right-skewed" if fisher > 0.5 else ("left-skewed" if fisher < -0.5 else "approximately symmetric")
    kurt_interp = "leptokurtic" if kurt > 1.0 else ("platykurtic" if kurt < -1.0 else "mesokurtic")
    return {
        "skewness": fisher,
        "kurtosis": kurt,
        "skew_interpretation": skewness,
        "kurtosis_interpretation": kurt_interp
    }