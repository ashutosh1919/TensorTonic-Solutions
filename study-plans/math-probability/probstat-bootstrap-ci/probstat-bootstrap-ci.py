import numpy as np


def compute_mean(x: list) -> float:
    return float(sum(x)) / len(x)


def percentile(data: list, percentile: float) -> float:
    h = (percentile / 100.0) * (len(data) - 1)
    left = int(h)
    right = int(h) + 1
    t = h - int(h)
    print(left, right)
    return (1-t) * data[left] + t * data[right]


def bootstrap_ci(data: list, n_bootstraps: int, confidence: float, seed: int) -> list:
    """
    Returns the bootstrap mean and percentile confidence interval.
    """
    rng = np.random.RandomState(seed)
    
    theta_dist = []
    for _ in range(n_bootstraps):
        resampled_data = rng.choice(data, size=len(data), replace=True)
        theta_dist.append(compute_mean(resampled_data))

    theta_dist.sort()
    alpha = 1 - confidence
    theta_mean = compute_mean(theta_dist)
    theta_lower = percentile(theta_dist, 100.0 * (alpha / 2.0))
    theta_upper = percentile(theta_dist, 100.0 * (1.0 - alpha / 2.0))
    return [theta_mean, theta_lower, theta_upper]
