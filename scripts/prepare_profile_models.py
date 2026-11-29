"""Train, evaluate and export ALS and RP3beta for the current demo catalogue."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config
from common.donnees import charger_items, charger_train
from common.evaluation import lancer_evaluation
from ease_map import projeter
from methods.profile_models import ALSProfile, rp3beta
from series import CatalogueSeries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["als", "rp3beta"])
    method = parser.parse_args().method
    with np.load(config.MODELS_DIR / "ease_demo.npz") as archive:
        ids, source = archive["mal_ids"], str(archive["source"].item())
    if (config.PROCESSED_DIR / source).is_dir():
        config.PROCESSED_DIR = config.PROCESSED_DIR / source
    if not np.array_equal(charger_items().mal_id, ids):
        raise ValueError("Training catalogue differs from demo.")
    train = charger_train()
    catalogue = CatalogueSeries(ids, config.CONTENT_DIR / "series.csv")
    if method == "als":
        from implicit.cpu.als import AlternatingLeastSquares
        params = dict(factors=64, regularization=0.5, alpha=8.0, iterations=16)
        model = AlternatingLeastSquares(**params, random_state=42, num_threads=4)
        model.fit(train.astype(np.float32), show_progress=False)
        factors = model.item_factors
        scorer = ALSProfile(factors, params["alpha"], params["regularization"]).score_batch
        content = dict(factors=factors, confidence=params["alpha"], regularization=params["regularization"])
        groups, coords = projeter(factors, catalogue, coefficients=False)
    else:
        params = dict(beta=0.45)
        graph = rp3beta(train, **params)
        def scorer(profiles):
            return profiles @ graph
        content = dict(transitions=graph)
        groups, coords = projeter(graph, catalogue)
    dest = config.MODELS_DIR / "comparison"
    dest.mkdir(exist_ok=True)
    path = dest / f"{method}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=ids, source=source, series=catalogue.series, groupes=groups, coords=coords, **content)
    temp.replace(path)
    for split in ("val", "test"):
        args = SimpleNamespace(split=split, batch_size=256, exemple=0)
        lancer_evaluation(method, scorer, args, params)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
