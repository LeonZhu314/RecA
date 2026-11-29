"""Recommendation models shared by the demo and its score comparison."""

import config


RUN_LABELS = {
    "ease": "EASE",
    "item_knn": "Item-KNN",
    "synopsis_embeddings[bge-base-en-v1.5]": "Synopsis (BGE)",
    "als": "Implicit ALS",
    "rp3beta": "RP³β",
    "hybrid5": "Hybrid Ranker",
}


DESCRIPTIONS = {
    "Hybrid Ranker": "EASE, Item-KNN, Synopsis (BGE), Implicit ALS and RP³β each propose up to 100 eligible titles. LightGBM uses their "
                     "scores and ranks to order the combined list. The map groups series that lead to "
                     "similar hybrid recommendations when chosen as a favourite.",
    "EASE": "Learns from viewing lists which titles help predict another title when the rest of the list "
            "is already known. Two favourites can both support a pick, while a third can lower its score.",
    "Item-KNN": "Looks for anime with overlapping audiences. Each candidate keeps its 100 closest "
                "neighbours, accounting for audience size. A candidate moves up when your profile "
                "contains several of those neighbours.",
    "Synopsis (BGE)": "Compares the meaning of plot summaries. For example, a favourite about a detective "
                      "trapped in a time loop can lead to another time-loop mystery, even if few viewers "
                      "watched both shows.",
    "Implicit ALS": "Learns patterns of taste from viewing lists. Your favourites locate you among those "
                    "patterns, so a series can score highly even when it has a different genre or plot.",
    "RP³β": "Follows links from your favourites to people who watched them and on to other anime they "
           "watched. It discounts widely watched titles so smaller shared audiences can influence the ranking.",
}


def contribution_label(name):
    return "Strongest EASE contribution" if name == "Hybrid Ranker" else "Strongest contribution"


def comparison_files():
    directory = config.MODELS_DIR / "comparison"
    return {"Item-KNN": directory / "item_knn.npz", "Synopsis (BGE)": directory / "bge.npz",
            "Implicit ALS": directory / "als.npz", "RP³β": directory / "rp3beta.npz"}


def available_methods():
    files = comparison_files()
    names = ["EASE", *(name for name, path in files.items() if path.is_file())]
    if len(names) == 1 + len(files) and (config.MODELS_DIR / "comparison/hybrid.npz").is_file():
        names.append("Hybrid Ranker")
    return names
