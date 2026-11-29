"""Implicit ALS fold-in and RP3beta transitions for new MAL profiles."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class ALSProfile:
    def __init__(self, factors, confidence, regularization):
        self.factors = factors
        self.confidence = confidence
        self.prior = factors.T @ factors + regularization * np.eye(factors.shape[1], dtype=factors.dtype)

    def system(self, indices):
        observed = self.factors[indices]
        return cho_factor(self.prior + (self.confidence - 1) * (observed.T @ observed))

    def contributions(self, selection):
        # All series share the same fold-in system. Their contributions sum to the profile score.
        system = self.system(selection)

        def contribution(indices):
            vector = cho_solve(system, self.confidence * self.factors[indices].mean(axis=0))
            return self.factors @ vector

        return contribution

    def score_batch(self, profiles):
        users = []
        for start, end in zip(profiles.indptr[:-1], profiles.indptr[1:]):
            items = profiles.indices[start:end]
            target = profiles.data[start:end] @ self.factors[items]
            users.append(cho_solve(self.system(items), self.confidence * target))
        return np.asarray(users) @ self.factors.T


def rp3beta(train, beta):
    # Item -> user -> item. The profile supplies the first step of the three-step walk.
    x = train.astype(np.float32)
    user_degree = np.maximum(x.getnnz(axis=1), 1)
    degree = np.maximum(x.getnnz(axis=0), 1).astype(np.float32)
    weighted = x.multiply((1 / user_degree).astype(np.float32)[:, None]).tocsr()
    graph = np.empty((x.shape[1], x.shape[1]), dtype=np.float32)
    for start in range(0, x.shape[1], 128):
        end = min(start + 128, x.shape[1])
        block = (x[:, start:end].T @ weighted).toarray()
        block /= degree[start:end, None]
        block *= degree ** -beta
        rows = np.arange(end - start)
        block[rows, start + rows] = 0
        graph[start:end] = block
    return graph
