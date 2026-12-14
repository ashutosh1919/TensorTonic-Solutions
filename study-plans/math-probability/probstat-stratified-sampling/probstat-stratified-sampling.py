from math import floor, sqrt
from heapq import heappush, heappop


def stratified_sample(strata_means: list, strata_stds: list, strata_sizes: list, total_sample: int) -> dict:
    """
    Returns exact allocations, the stratified mean, and its standard error.
    """

    # Allocations
    pop_size = 0
    for sz in strata_sizes:
        pop_size += sz
    
    raw_allocs = []
    cur_alloc = 0
    for size in strata_sizes:
        floor_alloc = int(total_sample * (float(size) / pop_size))
        cur_alloc += floor_alloc
        raw_allocs.append(floor_alloc)

    remain = total_sample - cur_alloc
    remainders = []
    for idx, sz in enumerate(strata_sizes):
        rmd = (total_sample * sz) % pop_size
        heappush(remainders, (-rmd, idx))

    while remain > 0:
        remain -= 1
        neg_rmd, st_idx = heappop(remainders)
        rmd = -neg_rmd
        raw_allocs[st_idx] += 1

    # Stratified mean
    st_mean = sum([(float(strata_sizes[i]) / pop_size) * strata_means[i] for i in range(len(strata_means))])

    # SE
    se = sqrt(sum(
        [
            (
                (
                    (float(strata_sizes[i]) / pop_size) ** 2
                ) * (strata_stds[i] ** 2)
            ) / raw_allocs[i]
            for i in range(len(strata_means))
        ]
    ))
    return {
        "allocations": raw_allocs,
        "stratified_mean": st_mean,
        "stratified_se": se
    }
