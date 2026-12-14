import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    rng = np.random.default_rng(seed)

    cls_to_idx = {}
    cls_labels = sorted(list(set(y)))
    for idx, y_i in enumerate(y):
        if y_i in cls_to_idx:
            cls_to_idx[y_i].append(idx)
        else:
            cls_to_idx[y_i] = [idx]

    cls_to_test = {
        l: [] for l in cls_labels
    }
    cls_to_train = {
        l: [] for l in cls_labels
    }
    for label in cls_labels:
        l_inds = cls_to_idx[label]
        rd_order = rng.permutation(len(l_inds))
        n_test = min(len(l_inds) - 1, int(round(len(l_inds) * test_size)))
        for i in range(len(rd_order)):
            if i >= n_test:
                cls_to_train[label].append(l_inds[rd_order[i]])
            else:
                cls_to_test[label].append(l_inds[rd_order[i]])

    train_inds = sorted([
        idx for l in cls_labels for idx in cls_to_train[l]
    ])
    test_inds = sorted([
        idx for l in cls_labels for idx in cls_to_test[l]
    ])
    
    X_train = np.take(X, train_inds, axis=0)
    y_train = np.take(y, train_inds, axis=0)
    X_test = np.take(X, test_inds, axis=0)
    y_test = np.take(y, test_inds, axis=0)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }
