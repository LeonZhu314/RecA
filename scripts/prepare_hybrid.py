"""Fit the five-method ranker, export its map and evaluate on held-out MAL users."""

import sys
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
import demo_methods
from common.donnees import charger_items, charger_split
from common.evaluation import lancer_evaluation
from demo_maps import charger_comparaison
from ease_map import projeter
from methods.hybrid import DEPTH, RETRIEVERS, HybridRanker, candidate_features
from series import CatalogueSeries


def fit(features, labels, groups):
    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=120, learning_rate=0.05,
                           num_leaves=31, random_state=42, n_jobs=4, verbosity=-1)
    model.fit(features, labels, group=groups)
    return model.booster_


def main():
    with np.load(config.MODELS_DIR / "ease_demo.npz") as archive:
        ids, ease, source = archive["mal_ids"], archive["weights"], str(archive["source"].item())
    if (config.PROCESSED_DIR / source).is_dir():
        config.PROCESSED_DIR /= source
    if not np.array_equal(charger_items().mal_id, ids):
        raise ValueError("Evaluation catalogue differs from demo.")
    catalogue = CatalogueSeries(ids, config.CONTENT_DIR / "series.csv")
    models = [ease]
    for name in RETRIEVERS[1:]:
        path = demo_methods.comparison_files()[name]
        bundle = charger_comparaison(path, path.stat().st_mtime_ns, ids, catalogue.series, source)
        if bundle is None:
            raise ValueError(f"Catalogue mismatch for {name}")
        models.append(bundle[0])
    val = charger_split("val")
    groups, candidates, features, labels = [], [], [], []
    for start in range(0, val.input.shape[0], 64):
        batch = slice(start, start + 64)
        rows, items, block = candidate_features(models, val.input[batch], val.exclude[batch].toarray().astype(bool))
        features.append(block)
        candidates.append(items)
        labels.append(np.asarray(val.target[batch][rows, items]).ravel() > 0)
        groups.extend(np.bincount(rows, minlength=val.input[batch].shape[0]))
    features, labels = np.vstack(features), np.concatenate(labels).astype(np.int32)
    candidates, groups = np.concatenate(candidates), np.asarray(groups)
    print("Training on validation profiles with two-fold out-of-fold predictions.", flush=True)
    folds = np.array_split(np.random.default_rng(42).permutation(len(groups)), 2)
    row_ids = np.repeat(np.arange(len(groups)), groups)
    validation_scores = np.full(val.input.shape, -np.inf, np.float32)
    for fold in folds:
        held = np.isin(np.arange(len(groups)), fold)
        mask = held[row_ids]
        booster = fit(features[~mask], labels[~mask], groups[~held & (groups > 0)])
        validation_scores[row_ids[mask], candidates[mask]] = booster.predict(features[mask], num_threads=4)
    booster = fit(features, labels, groups[groups > 0])
    hybrid = HybridRanker(models, booster)
    print("Computing the map from single-title hybrid rankings.", flush=True)
    identity = sparse.eye(len(ids), format="csr", dtype=np.float32)
    neighbours = np.zeros((len(ids), len(ids)), np.float32)
    for start in range(0, len(ids), 64):
        profile = identity[start:start + 64]
        scores = hybrid.predict(profile, profile.toarray().astype(bool))
        order = np.argsort(-scores, axis=1, kind="stable")[:, :DEPTH]
        values = np.isfinite(np.take_along_axis(scores, order, axis=1)) / np.sqrt(np.arange(1, order.shape[1]+1))
        np.put_along_axis(neighbours[start:start + len(order)], order, values, axis=1)
    series, coords = projeter(neighbours, catalogue)
    path = config.MODELS_DIR / "comparison" / "hybrid.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=ids, source=source, series=catalogue.series,
                        groupes=series, coords=coords, booster=booster.model_to_string())
    temp.replace(path)
    test = charger_split("test")
    for split in ("val", "test"):
        offset = 0
        def score(batch):
            nonlocal offset
            section = slice(offset, offset + batch.shape[0])
            offset = section.stop
            if split == "val":
                return validation_scores[section]
            return hybrid.predict(batch, test.exclude[section].toarray().astype(bool))
        args = SimpleNamespace(split=split, batch_size=64, exemple=0)
        lancer_evaluation("hybrid5", score, args, {"retrievers": list(RETRIEVERS), "depth": DEPTH,
                          "ranker_profiles": len(groups), "validation_folds": 2})


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
