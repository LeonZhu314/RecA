import streamlit as st

from ui_terms import expanded

import config


def afficher():
    st.html("""<style>
        [data-testid="stSidebar"], [data-testid="stExpandSidebarButton"] { display: none !important; }
    </style>""")
    st.title("Credits")
    st.write("Anime recommendation project for Shanghai Jiao Tong University, course AI3602 (Data Mining), autumn 2026.")
    st.subheader("Datasets")
    st.markdown(f"""
- **Anime Dataset 2025** by **neelagiriaditya**. We used the October 2025 snapshot of MyAnimeList viewing histories to train the demo recommender and evaluate it on held-out profiles. [Kaggle dataset](https://www.kaggle.com/datasets/{config.KAGGLE_MAL2025}) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Anime Recommendation Database 2020** by **hernan4444**. We used this earlier collection of MyAnimeList user lists to compare recommendation methods on a second snapshot. [Kaggle dataset](https://www.kaggle.com/datasets/{config.KAGGLE_INTERACTIONS})
- **AniList** supplied the titles, synopses, genres and tags for the project's catalogue of 4,985 anime. Its relationships between titles helped us group seasons into series. [AniList API](https://docs.anilist.co/)
- **MyAnimeList** and its community provided the underlying ratings and viewing histories. MAL identifiers connect the catalogue to those histories, and MAL relationships supplement the season groups. Visitors can also import their own lists. [MyAnimeList](https://myanimelist.net/) · [List export](https://myanimelist.net/panel.php?go=export)
""")
    st.subheader("Recommendation methods")
    st.markdown(f"""
#### {expanded("EASE")}

Harald Steck’s EASE learns to reconstruct a viewer’s list. For each anime, it tries to predict whether that title appears in a profile using all the other titles as clues. Training gives each clue a weight based on how much it adds once the others are taken into account.

For a new profile, the model adds up the weights from its favourites to each candidate. A positive weight raises a candidate’s score and a negative one lowers it. This explains the demo’s **Strongest contribution** column for EASE: it identifies the series in your profile that gave a recommendation its largest boost. [Original EASE paper](https://arxiv.org/abs/1905.03375)

#### {expanded("Item-KNN")}

Item-KNN asks how much two anime’s audiences overlap. It counts the users who included both titles in their positive viewing histories, adjusts for the size of each audience and discounts overlaps supported by little data. This makes a shared audience of 50 people more informative for two small shows than for two blockbusters.

Our implementation keeps the strongest links around each candidate, using a neighbourhood size of 100. A candidate earns points when titles in your profile appear among its neighbours, so several favourites can support the same recommendation. [Item-based collaborative filtering, Sarwar et al.](https://doi.org/10.1145/371920.372071)

#### {expanded("Synopsis (BGE)")}

The Beijing Academy of Artificial Intelligence’s BGE encoder turns each synopsis into a vector of numbers representing its meaning. We compare vectors using cosine similarity and combine a candidate’s similarities to the titles in your profile.

For example, two mysteries about reliving the same day can score highly even if their summaries use different words and few people watched both shows. The quality of this match depends on the synopsis: a short plot description may capture the premise while giving little indication of humour, pacing or visual style. [BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5)

#### {expanded("Implicit ALS")}

Following Hu, Koren and Volinsky, we learn a vector for each training user and each anime. Training alternates between estimating the user vectors with the anime vectors fixed and estimating the anime vectors with the user vectors fixed. A positive viewing interaction carries more confidence than a missing entry.

When you supply favourites, the demo keeps the learned anime vectors and estimates a new taste vector for you. An anime scores highly when its vector aligns with yours. This can connect shows across genres when they appeal to similar combinations of viewers. [Original implicit-feedback paper](https://doi.org/10.1109/ICDM.2008.22) · [implicit library](https://github.com/benfred/implicit)

#### {expanded("RP³β")}

RP³β, by Paudel, Christoffel, Newell and Bernstein, treats viewing histories as a graph. Starting from your profile, a path goes to one of your favourites, then to someone who watched it, then to another anime on that person’s list. The method adds up the probabilities of paths that reach each candidate.

A viewer with a long list spreads their contribution across many titles. The parameter **β** also discounts destinations with large audiences. A small show can therefore stand out when it repeatedly appears among viewers of your favourites, although a popular title can still rank highly if enough paths reach it. [Original RP³β paper](https://doi.org/10.1145/2955101)

#### Hybrid Ranker

Our team combined the five methods above in two stages. After the demo applies your filters, each method can nominate up to 100 eligible titles. We merge those lists so a title suggested by several methods appears once. A LightGBM ranking model then uses the five scores, the five ranks and the weighted size of your profile to order the candidates.

The ranker learns from profiles with some positive titles hidden. It learns which combinations of signals tend to bring those hidden titles to the top. For example, it can weigh a strong synopsis match alongside the evidence from viewing histories. The hybrid table’s **Strongest EASE contribution** explains the EASE part of a recommendation; the final position reflects all five methods. [LightGBM ranking objective](https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective)
""")
    st.subheader("Maps and software")
    st.markdown("""
- **UMAP (Uniform Manifold Approximation and Projection)** and **t-SNE (t-distributed Stochastic Neighbor Embedding)** produce the two-dimensional catalogue and recommendation maps. [UMAP](https://umap-learn.readthedocs.io/) · [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- **Streamlit** powers the interactive demo. **DeepSeek** generates Anime Advisor's responses through ArcBench. [Streamlit](https://streamlit.io/) · [DeepSeek](https://www.deepseek.com/)
""")
    st.subheader("Project contributors")
    st.write("Recorded in the project’s Git history: LeonZhu314, comete and adelineVERCOUTREchine.")
