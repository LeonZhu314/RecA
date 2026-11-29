import pandas as pd
import streamlit as st

import config


@st.cache_data
def charger_notes(fichier, modification):
    notes = pd.read_csv(fichier, usecols=["mal_id", "score"]).dropna(subset=["score"])
    return notes.set_index("mal_id")["score"].to_dict()


@st.cache_data
def charger_audiences(_catalogue, groupes, date_series, date_donnees):
    return _catalogue.audiences(config.ANIME_CSV)
