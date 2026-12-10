"""
Interface de tri des déchets informatiques.
Lancement (dans un terminal, dans le dossier de ce fichier) :
    streamlit run app.py
Le fichier modele_tri_dechets.joblib doit être dans le même dossier.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

DOSSIER = Path(__file__).parent
FICHIER_MODELE = DOSSIER / "modele_tri_dechets.joblib"

NOMS = {
    "densite_g_cm3": "Densité (g/cm³)",
    "log10_conductivite_electrique": "Conductivité électrique (S/m)",
    "conductivite_thermique_W_mK": "Conductivité thermique (W/m·K)",
    "couleur": "Couleur",
    "apparence": "Apparence",
    "magnetique": "Magnétique",
    "groupe_spectral_IR": "Groupe spectral infrarouge",
}

# Valeurs proposées par défaut (un boîtier en ABS)
DEFAUTS = {"couleur": "noir", "apparence": "mat", "magnetique": "non", "groupe_spectral_IR": "aromatique"}

st.set_page_config(page_title="Tri des déchets informatiques", page_icon="♻️", layout="wide")


@st.cache_resource
def charger_modele():
    return joblib.load(FICHIER_MODELE)


if not FICHIER_MODELE.exists():
    st.error(f"Fichier du modèle introuvable : placez `modele_tri_dechets.joblib` dans le dossier {DOSSIER}")
    st.stop()

paquet = charger_modele()

if paquet["sklearn_version"] != sklearn.__version__:
    st.warning(
        f"Le modèle a été entraîné avec scikit-learn {paquet['sklearn_version']}, "
        f"mais votre PC a la version {sklearn.__version__}. En cas d'erreur, installez la même version : "
        f"`pip install scikit-learn=={paquet['sklearn_version']}`"
    )

# ---------------- Barre latérale : choix du modèle ----------------
st.sidebar.header("Modèle")
choix = st.sidebar.radio(
    "Quel modèle utiliser ?",
    list(paquet["modeles"]),
    format_func=lambda k: f"{k.capitalize()} ({len(paquet['modeles'][k]['variables'])} variables)",
)
modele = paquet["modeles"][choix]
pipeline = modele["pipeline"]
variables = modele["variables"]
st.sidebar.metric("Précision sur le test", f"{modele['precision_test']:.1%}")
st.sidebar.caption(f"Algorithme : {paquet['nom_algorithme']}")
st.sidebar.write("Variables utilisées :")
for v in variables:
    st.sidebar.write("•", NOMS.get(v, v))
st.sidebar.info("Modèle entraîné sur des données synthétiques : à valider sur des mesures réelles.")

st.title("♻️ Identification du matériau d'un déchet informatique")

onglet_un, onglet_lot = st.tabs(["Un déchet", "Plusieurs déchets (fichier CSV)"])


def predire(table: pd.DataFrame) -> pd.DataFrame:
    """Renvoie les probabilités de chaque matériau pour chaque ligne."""
    proba = pipeline.predict_proba(table[variables])
    return pd.DataFrame(proba, columns=pipeline.classes_, index=table.index)


# ---------------- Onglet 1 : saisie manuelle ----------------
with onglet_un:
    st.write("Entrez les mesures du déchet puis cliquez sur **Identifier**.")
    col1, col2 = st.columns(2)
    saisie = {}
    with col1:
        if "densite_g_cm3" in variables:
            saisie["densite_g_cm3"] = st.number_input(NOMS["densite_g_cm3"], 0.1, 25.0, 1.05, 0.01)
        if "log10_conductivite_electrique" in variables:
            txt = st.text_input(NOMS["log10_conductivite_electrique"], "1e-13",
                                help="Notation scientifique acceptée : 5.9e7 pour le cuivre, 1e-13 pour un plastique")
            try:
                sigma = float(txt.replace(",", "."))
                if sigma <= 0:
                    raise ValueError
                saisie["log10_conductivite_electrique"] = np.log10(sigma)
            except ValueError:
                st.error("La conductivité électrique doit être un nombre positif, par exemple 1e-13.")
                st.stop()
        if "conductivite_thermique_W_mK" in variables:
            saisie["conductivite_thermique_W_mK"] = st.number_input(
                NOMS["conductivite_thermique_W_mK"], 0.01, 500.0, 0.17, 0.01)
    with col2:
        for cat in ["couleur", "apparence", "magnetique", "groupe_spectral_IR"]:
            if cat in variables:
                options = paquet["categories"][cat]
                defaut = DEFAUTS.get(cat)
                saisie[cat] = st.selectbox(NOMS[cat], options,
                                           index=options.index(defaut) if defaut in options else 0)

    if st.button("Identifier", type="primary"):
        proba = predire(pd.DataFrame([saisie])).iloc[0].sort_values(ascending=False)
        materiau = proba.index[0]
        famille = paquet["famille_par_materiau"].get(materiau, "?")
        c1, c2, c3 = st.columns(3)
        c1.metric("Matériau prédit", materiau)
        c2.metric("Famille", famille)
        c3.metric("Confiance", f"{proba.iloc[0]:.0%}")
        if proba.iloc[0] < 0.6:
            st.warning("Confiance faible : le déchet ressemble à plusieurs matériaux. Vérifiez les mesures.")
        st.subheader("Les 5 matériaux les plus probables")
        top = proba.head(5).rename("probabilité")
        st.bar_chart(top)

# ---------------- Onglet 2 : fichier CSV ----------------
with onglet_lot:
    st.write("Chargez un CSV avec une ligne par déchet et ces colonnes :")
    colonnes_csv = [("conductivite_electrique_S_m" if v == "log10_conductivite_electrique" else v)
                    for v in variables]
    st.code(", ".join(colonnes_csv))
    st.caption("La conductivité électrique est en S/m (valeur brute) : l'application calcule elle-même le log10.")
    fichier = st.file_uploader("Fichier CSV", type="csv")
    if fichier is not None:
        lot = pd.read_csv(fichier)
        if "log10_conductivite_electrique" in variables and "log10_conductivite_electrique" not in lot:
            if "conductivite_electrique_S_m" not in lot:
                st.error("Colonne manquante : conductivite_electrique_S_m")
                st.stop()
            lot["log10_conductivite_electrique"] = np.log10(lot["conductivite_electrique_S_m"].clip(lower=1e-30))
        manquantes = [v for v in variables if v not in lot.columns]
        if manquantes:
            st.error(f"Colonnes manquantes : {', '.join(manquantes)}")
            st.stop()
        lot = lot.dropna(subset=variables)
        proba = predire(lot)
        lot["materiau_predit"] = proba.idxmax(axis=1)
        lot["confiance"] = proba.max(axis=1).round(3)
        lot["famille_predite"] = lot["materiau_predit"].map(paquet["famille_par_materiau"])
        st.success(f"{len(lot)} déchets identifiés")
        st.dataframe(lot)
        st.subheader("Répartition des matériaux prédits")
        st.bar_chart(lot["materiau_predit"].value_counts())
        st.download_button("Télécharger les résultats (CSV)", lot.to_csv(index=False).encode("utf-8"),
                           "resultats_tri.csv", "text/csv")
