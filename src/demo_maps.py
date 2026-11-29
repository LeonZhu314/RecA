import numpy as np
import streamlit as st

import config
import demo_methods
import ease_map
from methods.profile_models import ALSProfile
from methods.hybrid import HybridRanker, RETRIEVERS
from series import CatalogueSeries


@st.cache_resource
def charger_modele(chemin, modification):
    with np.load(chemin, allow_pickle=False) as archive:
        poids = archive["weights"]
        ids = archive["mal_ids"]
        titres = archive["titles"]
        source = str(archive["source"].item())
    if poids.shape != (len(ids), len(ids)) or len(titres) != len(ids):
        raise ValueError("Model weights and catalogue have inconsistent dimensions.")
    return poids, ids, titres, source


@st.cache_resource
def charger_series(ids, chemin, modification):
    return CatalogueSeries(ids, chemin)


@st.cache_resource
def charger_positions(_poids, _catalogue, modele, date_modele, date_series):
    fichier = config.RESULTS_DIR / "embeddings" / "espace_ease.npz"
    return ease_map.positions(_poids, _catalogue, fichier)


@st.cache_resource
def charger_comparaison(fichier, modification, ids, series, source):
    import scipy.sparse as sp
    with np.load(fichier, allow_pickle=False) as data:
        if (data["source"].item() != source or not np.array_equal(data["ids"], ids)
                or not np.array_equal(data["series"], series)):
            return None
        if "factors" in data:
            poids = ALSProfile(data["factors"], data["confidence"].item(), data["regularization"].item())
        elif "transitions" in data:
            poids = data["transitions"]
        elif "vecteurs" in data:
            vecteurs = data["vecteurs"]
            poids = vecteurs @ vecteurs.T
            np.fill_diagonal(poids, 0)
        else:
            poids = sp.csr_matrix((data["data"], data["indices"], data["indptr"]),
                                  shape=(len(ids), len(ids))).toarray()
        return poids, data["groupes"], data["coords"]


@st.cache_resource
def charger_reranker(path, modification, ids, series, source):
    import lightgbm as lgb
    with np.load(path, allow_pickle=False) as data:
        if (data["source"].item() != source or not np.array_equal(data["ids"], ids)
                or not np.array_equal(data["series"], series)):
            return None
        return lgb.Booster(model_str=data["booster"].item()), data["groupes"], data["coords"]


def charger_carte(nom, poids, catalogue, chemin, fichier_series, source):
    if nom == "EASE":
        groupes, coords = charger_positions(poids, catalogue, chemin, chemin.stat().st_mtime_ns,
                                            fichier_series.stat().st_mtime_ns)
        return poids, groupes, coords
    if nom == "Hybrid Ranker":
        path = config.MODELS_DIR / "comparison/hybrid.npz"
        bundle = charger_reranker(path, path.stat().st_mtime_ns, catalogue.ids, catalogue.series, source)
        if bundle is None:
            return None
        models = [poids]
        for name in RETRIEVERS[1:]:
            base = charger_carte(name, poids, catalogue, chemin, fichier_series, source)
            if base is None:
                return None
            models.append(base[0])
        booster, groupes, coords = bundle
        return HybridRanker(models, booster), groupes, coords
    fichier = demo_methods.comparison_files()[nom]
    return charger_comparaison(fichier, fichier.stat().st_mtime_ns, catalogue.ids, catalogue.series, source)
