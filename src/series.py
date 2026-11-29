"""Classement EASE de séries distinctes à partir des scores appris par titre MAL."""

import csv
from collections import defaultdict

import numpy as np
from methods.profile_models import ALSProfile
from methods.hybrid import HybridRanker
from scipy import sparse


class CatalogueSeries:
    def __init__(self, ids, fichier):
        with fichier.open(encoding="utf-8", newline="") as source:
            liens = {int(r["mal_id"]): (int(r["series_id"]), int(r["entry_order"]))
                     for r in csv.DictReader(source)}
        self.ids = ids
        self.liens = liens
        self.series = [self.groupe(i) for i in ids]
        self.entrees = {}
        for index, ident in enumerate(ids):
            groupe = self.series[index]
            ancien = self.entrees.get(groupe)
            if ancien is None or liens[ident][1] < liens[ids[ancien]][1]:
                self.entrees[groupe] = index

    def groupe(self, ident):
        return self.liens.get(ident, (ident, 0))[0]

    def audiences(self, fichier):
        """Audience de la fiche MAL la plus suivie de chaque série du modèle."""
        membres = {}
        with fichier.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                groupe = self.groupe(int(row["mal_id"]))
                if groupe in self.entrees and row["members"]:
                    audience = int(row["members"])
                    if audience > 0:
                        membres[groupe] = max(membres.get(groupe, 0), audience)
        return membres

    def recommander(self, poids, selection, exclus_mal, limite=10, preferences=None):
        sources = defaultdict(list)
        for index in selection:
            sources[self.series[index]].append(index)
        if not sources:
            return []
        hybride = isinstance(poids, HybridRanker)
        modele = poids.models[0] if hybride else poids
        scores = np.zeros(len(self.ids), dtype=np.float64)
        contribution_max = np.full(len(self.ids), -np.inf)
        raisons = np.zeros(len(self.ids), dtype=int)
        contribution_als = poids.contributions(selection) if isinstance(poids, ALSProfile) else None
        for groupe, indices in sources.items():
            contribution = contribution_als(indices) if contribution_als else modele[indices].mean(axis=0)
            if preferences is not None:
                contribution *= preferences[groupe]
            scores += contribution
            masque = contribution > contribution_max
            raisons[masque] = self.entrees[groupe]
            contribution_max[masque] = contribution[masque]

        deja = {self.groupe(i) for i in exclus_mal} | set(sources)
        if hybride:
            profil = np.zeros(len(self.ids), np.float32)
            for groupe, indices in sources.items():
                profil[indices] = (preferences[groupe] if preferences is not None else 1) / len(indices)
            exclus = np.array([[g in deja for g in self.series]])
            scores = poids.predict(sparse.csr_matrix(profil[None, :]), exclus)[0]
        resultats = []
        for i in np.argsort(-scores, kind="stable"):
            if not np.isfinite(scores[i]) or (not hybride and scores[i] <= 0):
                break
            groupe = self.series[i]
            if groupe not in deja:
                resultats.append((self.entrees[groupe], raisons[i]))
                deja.add(groupe)
                if len(resultats) == limite:
                    break
        return resultats
