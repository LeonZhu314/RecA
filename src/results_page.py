"""Exploration des résultats publiés dans le dépôt, sans entraînement au lancement."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from ui_terms import expanded

import config
import demo_methods
import demo_maps
import ease_map


@st.cache_data
def lire_csv(path, modification):
    return pd.read_csv(path)


def tableau(path):
    return lire_csv(path, path.stat().st_mtime_ns)


def telecharger(path, titre):
    st.download_button(titre, path.read_bytes(), file_name=path.name,
                       mime="text/csv" if path.suffix == ".csv" else "text/html")


def classements(runs):
    st.subheader("Held-out recommendations")
    st.write("Each user supplies 80% of their positive titles. The model ranks unseen titles to recover the hidden 20%. "
             "These experiments evaluate individual MAL entries before the demo groups seasons or applies filters.")
    edition = runs.params.map(lambda p: str(json.loads(p).get("donnees", "2020")))
    experiences = {"2025 · validation": (edition == "2025") & (runs.split == "val"),
                   "2025 · final test": (edition == "2025") & (runs.split == "test"),
                   "2020 · validation": (edition == "2020") & (runs.split == "val")}
    gauche, droite = st.columns([2, 1])
    choix = gauche.selectbox("Experiment", list(experiences))
    k = droite.radio("Top K", [10, 20, 50], horizontal=True)
    droite.caption(f"Top {k} means we check the first {k} recommendations for each user. "
                   f"A hidden favourite at rank {k} counts as a hit. One at rank {k + 1} falls outside the cutoff. "
                   "Coverage and mean popularity always use the top 10.")
    disponibles = demo_methods.available_methods()
    selection = st.multiselect("Methods to display", disponibles, default=disponibles)
    if not selection:
        st.info("Select a method to see its scores.")
        return
    df = runs.loc[experiences[choix]].copy()
    df["Method"] = df.methode.str.removesuffix(" (kaggle)").map(demo_methods.RUN_LABELS)
    df = df[df.Method.isin(selection)]
    manquantes = [nom for nom in selection if nom not in df.Method.values]
    if manquantes:
        st.info(f"No scores recorded for this experiment for {', '.join(manquantes)}.")
    if df.empty:
        return
    mesures = {f"recall@{k}": f"Recall@{k}", f"ndcg@{k}": f"nDCG@{k}",
               f"hitrate@{k}": f"Hit rate@{k}", "coverage@10": "Coverage@10",
               "popularite_moyenne@10": "Mean popularity@10", "utilisateurs": "Users"}
    scores = df.rename(columns=mesures)[["Method", *mesures.values()]]
    st.bar_chart(scores, x="Method", y=f"Recall@{k}", horizontal=True, color="#47aaa2")
    st.dataframe(scores, hide_index=True)
    if "Hybrid Ranker" in scores.Method.values:
        st.caption("The hybrid combines four collaborative models trained on 90,000 profiles with a pretrained "
                   "BGE synopsis encoder. Hybrid validation scores use two "
                   "folds: each profile is ranked by a model fitted on the other fold. For the final test, "
                   "the ranker learned from all 5,000 validation profiles.")
    st.subheader("How to read the scores")
    st.markdown(f"""
Each row represents one recommendation method. **@{k}** means we check its first **{k} recommendations** for each user. A *hit* is a recommended anime that also appears among that user's hidden positive titles.

- **Recall@{k}** measures how many hits the method gets out of the most it could fit in the list. For a user with four hidden titles, recovering three gives **3 ÷ 4 = 0.75**. If the user has more than {k} hidden titles, the denominator is {k}. The table shows the average across users.
- **nDCG@{k} (Normalized Discounted Cumulative Gain)** measures how high the hits appear. A hit in first place earns more credit than a hit in tenth. Each user's ranking is scored against their best possible ordering, then the scores are averaged. **1.0** means every user received an ideal ranking.
- **Hit rate@{k}** is the share of users with at least one hit. **0.90** means 90 out of every 100 users received at least one hidden title in their first {k} recommendations.
- **Coverage@10** is the share of distinct catalogue titles that appear in anyone's top ten. **0.50** means the method recommended half the catalogue across all evaluated users.
- **Mean popularity@10** measures how common the recommended anime were in the training profiles. **0.20** means a recommended title appeared as a positive interaction in 20% of training profiles on average. Lower values indicate less widely watched picks.
- **Users** counts the profiles evaluated, each with at least one hidden positive title.

Higher recall, nDCG and hit rate mean better recovery of hidden favourites. Coverage and popularity always use the top ten, even when you select 20 or 50.
""")
    st.download_button("Download displayed scores", scores.to_csv(index=False), file_name="recommendation_scores.csv",
                       mime="text/csv")


@st.cache_data
def lire_umap(path, modification):
    # Les exports autonomes contiennent les coordonnées, les genres et les voisins d'origine.
    source = path.read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(source.split("const DONNEES = ", 1)[1])[0]


def cartes():
    st.subheader("Recommendation maps")
    chemin = config.MODELS_DIR / "ease_demo.npz"
    fichier_series = config.CONTENT_DIR / "series.csv"
    if not chemin.is_file() or not fichier_series.is_file():
        st.warning("The local recommendation catalogue is missing.")
    else:
        poids, ids, titres, source = demo_maps.charger_modele(chemin, chemin.stat().st_mtime_ns)
        catalogue = demo_maps.charger_series(ids, fichier_series, fichier_series.stat().st_mtime_ns)
        st.caption("Compare the same series across the demo’s t-SNE maps. Each map has its own axes. "
                   "Choose a series to highlight it in blue and see each method’s top picks in orange.")
        index = st.selectbox("Find a series", sorted(catalogue.entrees.values(), key=lambda i: titres[i].casefold()),
                             index=None, format_func=lambda i: f"{titres[i]} (MAL {ids[i]})")
        vus = [] if index is None else [ids[index]]
        for nom in demo_methods.available_methods():
            st.subheader(expanded(nom))
            modele = demo_maps.charger_carte(nom, poids, catalogue, chemin, fichier_series, source)
            if modele is None:
                st.warning("This map uses another catalogue. Rebuild it with scripts/prepare_comparison_maps.py.")
                continue
            matrice, groupes, coords = modele
            recommandations = catalogue.recommander(matrice, [index], vus) if vus else []
            points = ease_map.donnees_carte(catalogue, groupes, coords, titres, vus, recommandations)
            st.altair_chart(ease_map.graphique(points, True, demo_methods.contribution_label(nom)),
                            theme=None, key=f"results_map_{nom}")
            st.write(demo_methods.DESCRIPTIONS[nom])
    with st.expander("Additional catalogue maps (UMAP)", on_change="rerun") as details:
        if details.open:
            cartes_umap()


def cartes_umap():
    st.subheader(expanded("UMAP neighbourhoods"))
    dossier = config.RESULTS_DIR / "embeddings"
    sources = {"Synopsis embeddings (BGE)": "carte_bge-base-en-v1.5.html",
               "Collaborative viewing histories (SVD)": "carte_collaboratif.html"}
    choix = st.radio("Representation", sources.keys(), horizontal=True)
    path = dossier / sources[choix]
    data = lire_umap(path, path.stat().st_mtime_ns)
    titres = data["animes"]
    st.write(f"{len(titres):,} titles. Mean genre overlap with the ten nearest neighbours is "
             f"{data['coherence']:.3f}, versus {data['hasard']:.3f} for random pairs.")
    st.caption("The map shows a 2D projection. The highlighted neighbours were computed by cosine similarity "
               "in the original space. The personal recommendation maps on the other pages use t-SNE.")
    index = st.selectbox("Find an anime", range(len(titres)), key=f"umap_{choix}",
                         format_func=lambda i: f"{titres[i]['t']} (MAL {titres[i]['id']})")
    voisins = titres[index]["v"]
    points = pd.DataFrame([{"Title": a["t"], "x": a["x"], "y": a["y"],
                            "Genres": ", ".join(data["genres"][g] for g in a["g"]),
                            "Group": "Selected" if i == index else "Neighbour" if i in voisins else "Catalogue"}
                           for i, a in enumerate(titres)])
    base = alt.Chart(points).encode(x=alt.X("x:Q", axis=None, scale=alt.Scale(zero=False)),
                                    y=alt.Y("y:Q", axis=None, scale=alt.Scale(zero=False)),
                                    tooltip=["Title:N", "Genres:N", "Group:N"])
    couches = [base.transform_filter(alt.datum.Group == group).mark_circle(size=size, color=color)
               for group, size, color in [("Catalogue", 20, "#46afa2"), ("Neighbour", 110, "#77b5ff"),
                                          ("Selected", 245, "#ffad69")]]
    st.altair_chart(alt.layer(*couches).properties(height=420, background="#192433")
                    .configure_view(fill="#192433", stroke=None).interactive(), theme=None)
    st.caption("Orange marks the selected title; blue marks its neighbours. Hover to see the title or scroll to zoom.")
    with st.expander("Ten nearest neighbours"):
        st.table(pd.DataFrame({"Rank": range(1, len(voisins) + 1), "Anime": [titres[j]["t"] for j in voisins]}).set_index("Rank"))
    telecharger(path, "Download interactive UMAP")
    if choix == "Synopsis embeddings (BGE)":
        telecharger(dossier / "voisins_bge-base-en-v1.5.csv", "Download all synopsis neighbours and similarities")


def afficher():
    st.title("Results")
    section = st.segmented_control("Explore results", ["Recommendation scores", "Method maps"],
                                   default="Recommendation scores", selection_mode="single")
    if section == "Method maps":
        cartes()
    else:
        path = config.RESULTS_DIR / "recommandation" / "resultats.csv"
        classements(tableau(path))
