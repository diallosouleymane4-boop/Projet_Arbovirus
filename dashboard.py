"""
Tableau de bord — Surveillance des arboviroses au Sénégal
Dengue (Louga 2017, Touba 2018) · Chikungunya (Kédougou 2023) · Fièvre de la Vallée du Rift (Saint-Louis 2025)

Lancement :  streamlit run dashboard.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data"
FIGURES = ROOT / "Figures"
CARTES = ROOT / "cartes"

st.set_page_config(page_title="Arbovirus Sénégal", page_icon="🦟", layout="wide")


def _large(fonction, *args, **kwargs):
    """Affiche en pleine largeur, compatible anciennes et nouvelles versions de Streamlit."""
    try:
        return fonction(*args, width="stretch", **kwargs)
    except (TypeError, Exception) as e:
        if "width" not in str(e) and not isinstance(e, TypeError):
            raise
        return fonction(*args, use_container_width=True, **kwargs)


CLASSES = ["Dengue", "Chikungunya", "Rift", "Negatif"]
COULEURS = {
    "Dengue": "#d62728",
    "Chikungunya": "#ff7f0e",
    "Rift": "#1f77b4",
    "Negatif": "#9e9e9e",
}
VARIABLES = [
    "Sexe_H", "Age", "Temperature",
    "Fievre", "Cephalees", "Arthralgies", "Myalgies", "Asthenie", "Vomissements",
    "Douleurs_retro_orbitaires", "Douleurs_abdominales", "Eruption_cutanee",
    "Signes_hemorragiques", "Voyage", "Paludisme", "Eleveur", "Contact_animaux",
]
LIBELLES = {
    "Sexe_H": "Sexe masculin",
    "Fievre": "Fièvre",
    "Cephalees": "Céphalées",
    "Arthralgies": "Arthralgies",
    "Myalgies": "Myalgies",
    "Asthenie": "Asthénie",
    "Vomissements": "Vomissements",
    "Douleurs_retro_orbitaires": "Douleurs rétro-orbitaires",
    "Douleurs_abdominales": "Douleurs abdominales",
    "Eruption_cutanee": "Éruption cutanée",
    "Signes_hemorragiques": "Signes hémorragiques",
    "Voyage": "Voyage récent",
    "Paludisme": "TDR paludisme positif",
    "Eleveur": "Éleveur",
    "Contact_animaux": "Contact avec animaux suspects",
}
EPIDEMIES = {
    "Dengue — Louga 2017": {"cohorte": "Louga_2017", "maladie": "Dengue", "prefixe": "dengue17"},
    "Dengue — Touba 2018": {"cohorte": "Touba_2018", "maladie": "Dengue", "prefixe": "dengue18"},
    "Chikungunya — Kédougou 2023": {"cohorte": "Kedougou_2023", "maladie": "Chikungunya", "prefixe": "chik23"},
    "Fièvre de la Vallée du Rift — Saint-Louis 2025": {"cohorte": "Saint_Louis_2025", "maladie": "Rift", "prefixe": "rift25"},
}


# ----------------------------------------------------------------------------
# Chargement des données et du modèle
# ----------------------------------------------------------------------------
@st.cache_data
def charger_base():
    return pd.read_excel(DATA / "BASE_FUSIONNEE_ARBOVIRUS.xlsx")


def _construire_modele():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        ),
    )


@st.cache_resource
def charger_modele():
    """Charge le modèle sauvegardé par modele1_arbovirus.ipynb.
    S'il est absent ou incompatible avec la version de scikit-learn installée,
    il est ré-entraîné à l'identique sur la base fusionnée."""
    chemin = DATA / "modele_arbovirus.pkl"
    try:
        paquet = joblib.load(chemin)
        modele = paquet["modele"]
        modele.predict_proba(pd.DataFrame([dict.fromkeys(VARIABLES, np.nan)])[VARIABLES])
        return modele, "chargé depuis data/modele_arbovirus.pkl"
    except Exception:
        df = charger_base()
        modele = _construire_modele().fit(df[VARIABLES], df["Diagnostic"])
        return modele, "ré-entraîné au démarrage (fichier .pkl absent ou incompatible)"


df = charger_base()


# ----------------------------------------------------------------------------
# Barre latérale
# ----------------------------------------------------------------------------
st.sidebar.title("🦟 Arbovirus Sénégal")
page = st.sidebar.radio(
    "Navigation",
    ["Vue d'ensemble", "Profils épidémiques", "Cartes", "Modèle IA", "Prédiction"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Investigations : Louga 2017, Touba 2018, Kédougou 2023, Saint-Louis 2025.\n\n"
    "Base fusionnée : 1 972 patients fébriles testés."
)


def galerie(fichiers, colonnes=2):
    fichiers = [f for f in fichiers if f.exists()]
    if not fichiers:
        st.info("Aucune figure disponible : exécuter d'abord les notebooks.")
        return
    cols = st.columns(colonnes)
    for i, f in enumerate(fichiers):
        with cols[i % colonnes]:
            _large(st.image, str(f), caption=f.stem.replace("_", " "))


# ----------------------------------------------------------------------------
# Page 1 — Vue d'ensemble
# ----------------------------------------------------------------------------
if page == "Vue d'ensemble":
    st.title("Surveillance des arboviroses au Sénégal")
    st.markdown(
        "Synthèse de quatre investigations d'épidémies : **Dengue**, **Chikungunya** et "
        "**Fièvre de la Vallée du Rift (FVR)**."
    )

    positifs = df[df["Diagnostic"] != "Negatif"]
    c = st.columns(5)
    c[0].metric("Patients testés", f"{len(df):,}".replace(",", " "))
    c[1].metric("Cas confirmés", len(positifs))
    c[1].caption(f"{len(positifs) / len(df):.0%} de positivité")
    c[2].metric("Dengue", int((df["Diagnostic"] == "Dengue").sum()))
    c[3].metric("Chikungunya", int((df["Diagnostic"] == "Chikungunya").sum()))
    c[4].metric("Rift", int((df["Diagnostic"] == "Rift").sum()))

    col1, col2 = st.columns([5, 4])
    with col1:
        tab = df.groupby(["Cohorte", "Diagnostic"]).size().reset_index(name="Patients")
        fig = px.bar(
            tab, x="Cohorte", y="Patients", color="Diagnostic",
            color_discrete_map=COULEURS, category_orders={"Diagnostic": CLASSES},
            title="Patients testés par investigation et diagnostic",
        )
        fig.update_layout(xaxis_title="", legend_title="")
        _large(st.plotly_chart, fig)
    with col2:
        resume = (
            df.assign(Positif=df["Diagnostic"] != "Negatif")
            .groupby("Cohorte")
            .agg(
                Testés=("Positif", "size"),
                Positifs=("Positif", "sum"),
                Âge_médian=("Age", "median"),
                Hommes=("Sexe_H", "mean"),
            )
        )
        resume["Positivité"] = (resume["Positifs"] / resume["Testés"]).map("{:.0%}".format)
        resume["Hommes"] = resume["Hommes"].map("{:.0%}".format)
        resume["Âge_médian"] = resume["Âge_médian"].round(0).astype(int)
        resume = resume.rename(columns={"Âge_médian": "Âge méd.", "Hommes": "% H"})
        resume.index = resume.index.str.replace("_", " ")
        resume.index.name = None
        st.markdown("**Résumé par investigation**")
        st.dataframe(resume[["Testés", "Positifs", "Positivité", "Âge méd.", "% H"]])

    st.subheader("Âge des cas confirmés")
    fig = px.box(
        positifs, x="Diagnostic", y="Age", color="Diagnostic",
        color_discrete_map=COULEURS, points="outliers",
        category_orders={"Diagnostic": CLASSES[:3]},
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Âge (années)")
    _large(st.plotly_chart, fig)

    st.info(
        "La Dengue et le Chikungunya touchent surtout les **enfants et jeunes adultes** "
        "(âge médian 17-18 ans), tandis que le Rift touche davantage les **adultes** "
        "(âge médian 29 ans), en lien avec l'exposition professionnelle au bétail."
    )


# ----------------------------------------------------------------------------
# Page 2 — Profils épidémiques
# ----------------------------------------------------------------------------
elif page == "Profils épidémiques":
    st.title("Profils épidémiques")
    choix = st.selectbox("Épidémie", list(EPIDEMIES))
    info = EPIDEMIES[choix]
    d = df[df["Cohorte"] == info["cohorte"]]
    pos = d[d["Diagnostic"] != "Negatif"]

    c = st.columns(5)
    c[0].metric("Patients testés", len(d))
    c[1].metric("Cas confirmés", len(pos))
    c[2].metric("Positivité", f"{len(pos) / len(d):.0%}")
    c[3].metric("Âge médian (cas)", f"{pos['Age'].median():.0f} ans" if len(pos) else "—")
    c[4].metric("Hommes (cas)", f"{pos['Sexe_H'].mean():.0%}" if len(pos) else "—")

    if len(pos) < 10:
        st.warning(
            f"Seulement {len(pos)} cas confirmés : les comparaisons positifs / négatifs "
            "ne sont pas interprétables pour cette investigation."
        )

    # Signes : positifs vs négatifs (parmi les renseignés)
    binaires = [v for v in VARIABLES if v not in ("Age", "Temperature", "Sexe_H")]
    lignes = []
    for v in binaires:
        if d[v].notna().mean() < 0.10:
            continue
        for statut, g in [("Cas confirmés", pos), ("Négatifs", d[d["Diagnostic"] == "Negatif"])]:
            s = g[v].dropna()
            if len(s):
                lignes.append({"Signe": LIBELLES.get(v, v), "Groupe": statut,
                               "Pourcentage": 100 * s.mean(), "n": len(s)})
    if lignes:
        t = pd.DataFrame(lignes)
        ordre = (t[t["Groupe"] == "Cas confirmés"].sort_values("Pourcentage")["Signe"].tolist())
        fig = px.bar(
            t, y="Signe", x="Pourcentage", color="Groupe", barmode="group", orientation="h",
            color_discrete_map={"Cas confirmés": COULEURS[info["maladie"]], "Négatifs": "#bdbdbd"},
            category_orders={"Signe": ordre[::-1]}, hover_data=["n"],
            title="Fréquence des signes et expositions (% parmi les patients renseignés)",
        )
        fig.update_layout(xaxis_title="%", yaxis_title="", legend_title="", height=520)
        _large(st.plotly_chart, fig)
        st.caption("Les variables renseignées pour moins de 10 % des patients de l'investigation sont masquées.")

    st.subheader("Figures descriptives (notebooks)")
    galerie(sorted(FIGURES.glob(f"{info['prefixe']}_*.png")))


# ----------------------------------------------------------------------------
# Page 3 — Cartes
# ----------------------------------------------------------------------------
elif page == "Cartes":
    st.title("Distribution géographique des cas")
    cartes = sorted(CARTES.glob("carte_*.png"))
    filtre = st.radio("Maladie", ["Toutes", "Dengue", "Chikungunya", "Rift"], horizontal=True)
    cles = {"Dengue": "dengue", "Chikungunya": "chik", "Rift": "rift"}
    if filtre != "Toutes":
        cartes = [c for c in cartes if cles[filtre] in c.stem]
    galerie(cartes)


# ----------------------------------------------------------------------------
# Page 4 — Modèle IA
# ----------------------------------------------------------------------------
elif page == "Modèle IA":
    st.title("Modèle de prédiction du diagnostic")
    st.markdown(
        "**Random Forest multi-classes** (400 arbres, pondération des classes, imputation par "
        "la médiane avec indicateurs de valeurs manquantes), entraîné sur la base fusionnée. "
        "Détails dans `modele1_arbovirus.ipynb`."
    )
    c = st.columns(4)
    c[0].metric("Accuracy équilibrée (test)", "0,63")
    c[0].caption("Hasard : 0,25")
    c[1].metric("F1 macro (test)", "0,47")
    c[2].metric("Rappel Dengue / Chik.", "74 % / 90 %")
    c[3].metric("Rappel Rift", "25 %")

    galerie([CARTES / "ia_matrice_confusion.png"], colonnes=1)
    galerie([CARTES / "ia_importance_globale.png", CARTES / "ia_profil_diagnostic.png"])

    st.subheader("Limites à garder en tête")
    st.warning(
        "- **Effet cohorte** : chaque maladie provient d'une seule enquête, avec un questionnaire "
        "différent. Le modèle reconnaît en partie *l'enquête* plutôt que *la maladie* : avec les "
        "seules variables communes à toutes les enquêtes, l'accuracy équilibrée tombe de 0,57 à 0,37.\n"
        "- **Signes peu spécifiques** : au sein d'une même épidémie, les symptômes distinguent "
        "modestement positifs et négatifs (AUC de 0,58 à 0,70).\n"
        "- **Nombreux faux positifs** : environ 4 négatifs sur 10 sont classés malades.\n\n"
        "→ Outil d'**aide à l'orientation**, pas de diagnostic : la confirmation biologique (PCR / IgM) reste indispensable."
    )
    galerie([CARTES / "ia_remplissage_cohortes.png"], colonnes=1)


# ----------------------------------------------------------------------------
# Page 5 — Prédiction
# ----------------------------------------------------------------------------
elif page == "Prédiction":
    st.title("Prédiction pour un patient")
    st.caption(
        "Outil pédagogique d'aide à l'orientation. Il ne remplace pas la confirmation biologique."
    )
    modele, origine = charger_modele()

    OPTIONS = {"Non renseigné": np.nan, "Oui": 1.0, "Non": 0.0}

    with st.form("patient"):
        st.markdown("**Identité et constantes**")
        c1, c2, c3 = st.columns(3)
        sexe = c1.selectbox("Sexe", ["Non renseigné", "Homme", "Femme"])
        age_connu = c2.checkbox("Âge connu", value=True)
        age = c2.number_input("Âge (années)", 0.0, 110.0, 25.0, 1.0, disabled=not age_connu)
        temp_connue = c3.checkbox("Température mesurée", value=True)
        temp = c3.number_input("Température (°C)", 35.0, 42.5, 38.8, 0.1, disabled=not temp_connue)

        st.markdown("**Signes cliniques**")
        signes = ["Fievre", "Cephalees", "Arthralgies", "Myalgies", "Asthenie", "Vomissements",
                  "Douleurs_retro_orbitaires", "Douleurs_abdominales", "Eruption_cutanee",
                  "Signes_hemorragiques"]
        reponses = {}
        cols = st.columns(5)
        for i, v in enumerate(signes):
            reponses[v] = cols[i % 5].selectbox(LIBELLES[v], list(OPTIONS), key=v)

        st.markdown("**Expositions et biologie**")
        cols = st.columns(4)
        for i, v in enumerate(["Voyage", "Paludisme", "Eleveur", "Contact_animaux"]):
            reponses[v] = cols[i].selectbox(LIBELLES[v], list(OPTIONS), key=v)

        valider = st.form_submit_button("Prédire", type="primary")

    if valider:
        patient = {v: OPTIONS[r] for v, r in reponses.items()}
        patient["Sexe_H"] = {"Homme": 1.0, "Femme": 0.0}.get(sexe, np.nan)
        patient["Age"] = age if age_connu else np.nan
        patient["Temperature"] = temp if temp_connue else np.nan
        X = pd.DataFrame([patient])[VARIABLES]

        proba = pd.Series(modele.predict_proba(X)[0], index=modele.classes_).reindex(CLASSES)
        pred = proba.idxmax()

        c1, c2 = st.columns([1, 2])
        with c1:
            libelle = "Négatif" if pred == "Negatif" else pred
            st.metric("Orientation la plus probable", libelle)
            st.caption(f"Probabilité estimée : {proba[pred]:.0%}")
            if pred != "Negatif":
                st.info("Profil évocateur : prélèvement pour confirmation biologique recommandé.")
        with c2:
            fig = px.bar(
                x=proba.values * 100, y=proba.index, orientation="h",
                color=proba.index, color_discrete_map=COULEURS, text=[f"{p:.0%}" for p in proba.values],
            )
            fig.update_layout(showlegend=False, xaxis_title="Probabilité (%)", yaxis_title="",
                              xaxis_range=[0, 100], height=260, margin=dict(t=10))
            _large(st.plotly_chart, fig)

        st.caption(f"Modèle {origine}.")
