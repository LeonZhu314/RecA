"""Five-retriever LambdaMART ranking shared by the offline and interactive paths."""

import numpy as np

from methods.profile_models import ALSProfile


RETRIEVERS = ("EASE", "Item-KNN", "Synopsis (BGE)", "Implicit ALS", "RP³β")
DEPTH = 100


def candidate_features(models, profiles, excluded):
    """Return eligible top-100 unions and their features in row-major order."""
    size = np.asarray(profiles.sum(axis=1)).ravel()
    scores, ranks = [], []
    candidates = np.zeros(profiles.shape, dtype=bool)
    for model in models:
        s = model.score_batch(profiles) if isinstance(model, ALSProfile) else profiles @ model
        s = np.asarray(s, dtype=np.float32)
        s[excluded] = -np.inf
        order = np.argsort(-s, axis=1, kind="stable")
        rank = np.empty_like(order, dtype=np.int32)
        np.put_along_axis(rank, order, np.arange(order.shape[1]), axis=1)
        candidates |= (rank < DEPTH) & (s > 0)
        scores.append(s)
        ranks.append(rank)
    rows, items = np.nonzero(candidates)
    features = []
    for s, rank in zip(scores, ranks):
        features.extend((s[rows, items], rank[rows, items]))
    features.append(np.log1p(size[rows]))
    return rows, items, np.column_stack(features).astype(np.float32)


class HybridRanker:
    def __init__(self, models, booster):
        self.models = models
        self.booster = booster

    def predict(self, profiles, excluded):
        rows, items, features = candidate_features(self.models, profiles, excluded)
        scores = np.full(profiles.shape, -np.inf, dtype=np.float32)
        if len(items):
            scores[rows, items] = self.booster.predict(features, num_threads=2)
        return scores
