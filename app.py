#python
"""
PALUCARE - Application de démonstration du risque de paludisme
Deux modèles : femme enceinte et enfant de 6 à 59 mois.

Lancement :
    streamlit run app.py

Entraînement initial :
    python entrainer_tout.py
"""

import os
import json
import joblib

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. CONFIGURATION GENERALE
# ============================================================

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="PALUCARE | Tableau de bord",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. STYLE GRAPHIQUE MEDICAL
# ============================================================

st.markdown("""
<style>

/* Fond général */
.stApp {
    background-color: #F4F8FC;
}

/* Zone principale */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Barre latérale */
section[data-testid="stSidebar"] {
    background-color: #EAF2F8;
    border-right: 1px solid #D8E5F0;
}

/* Titres */
h1, h2, h3 {
    color: #123B5D !important;
    font-weight: 700 !important;
}

/* Texte */
p, label, span {
    color: #34495E;
}

/* Cartes */
div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #DCE8F1;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20, 60, 90, 0.05);
}

/* Conteneurs */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border: 1px solid #DCE8F1;
    border-radius: 15px;
    padding: 12px;
}

/* Boutons */
.stButton > button {
    background-color: #087E8B;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.4rem;
    font-weight: 600;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #06636E;
    color: white;
    border: none;
}

/* Texte des boutons : la règle générale « p, label, span » le rendait sombre
   (illisible sur le fond vert-bleu) ; on le remet en blanc comme prévu */
.stButton > button p,
.stButton > button span,
.stButton > button div,
.stButton > button:hover p,
.stButton > button:hover span,
.stButton > button:hover div {
    color: white !important;
}

/* Champs de saisie */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 8px;
}

/* Onglets */
button[data-baseweb="tab"] {
    font-weight: 600;
    color: #45647D;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #087E8B;
}

/* Alertes */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Séparateurs */
hr {
    border-color: #DCE8F1;
}

/* En-tête personnalisé */
.hero {
    background: linear-gradient(120deg, #123B5D, #087E8B);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #E4F3F8 !important;
    font-size: 15px;
    margin-bottom: 0;
}

/* Petites cartes */
.info-card {
    background: white;
    border: 1px solid #DCE8F1;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.info-card h3 {
    margin-top: 0;
    font-size: 19px;
}

.info-card p {
    color: #60788C;
    font-size: 14px;
}

/* Pied de page */
.footer {
    text-align: center;
    color: #71869A;
    font-size: 12px;
    padding: 25px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CONFIGURATION DES DEUX POPULATIONS
# ============================================================

POP = {

    "grossesse": {
        "tab": "🤰 Femme enceinte",
        "outcome": "positivité",
        "headline": "Probabilité estimée d'un test positif au paludisme",

        "subtitle": (
            "Femmes enceintes en consultation prénatale (goutte épaisse). "
            "Effets : mémoire de Balde (Bissau, Guinée-Bissau) ; "
            "niveau de base : thèse d'Abdou Razac Kéré (Nanoro, Burkina Faso)."
        ),

        "labels": {
            "age": "Âge (ans)",
            "gestite": "Gestité",
            "moustiquaire_recue": "Moustiquaire imprégnée reçue",
            "sp_doses": "Doses de SP reçues pendant la grossesse",
            "statut_matrimonial": "Statut matrimonial",
            "instruction": "Scolarisée",
            "sp_cpn": "SP prise pendant la CPN"
        },

        "order": {
            "gestite": [
                "Primigeste",
                "Paucigeste",
                "Multigeste",
                "Grande multigeste"
            ],

            "moustiquaire_recue": ["Oui", "Non"],

            "sp_doses": [
                "Moins de 3 doses",
                "3 doses ou plus"
            ],

            "statut_matrimonial": [
                "Mariee",
                "Celibataire"
            ],

            "instruction": ["Oui", "Non"],
            "sp_cpn": ["Oui", "Non"]
        },

        "defaults": {
            "gestite": "Primigeste",
            "moustiquaire_recue": "Oui",
            "sp_doses": "Moins de 3 doses",
            "statut_matrimonial": "Mariee",
            "instruction": "Oui"
        },

        "display": {
            "Mariee": "Mariée",
            "Celibataire": "Célibataire"
        },

        "age_check": (
            "gestite",
            {
                "Primigeste": 15,
                "Paucigeste": 16,
                "Multigeste": 22,
                "Grande multigeste": 27
            }
        )
    },


    "enfants": {
        "tab": "👶 Nourrisson / enfant",
        "outcome": "positivité",

        "headline": "Probabilité estimée d'un test positif au paludisme",

        "subtitle": (
            "Enfants de 6 à 59 mois testés pour le paludisme "
            "(microscopie), enquête démographique et de santé "
            "2021, Burkina Faso."
        ),

        "labels": {
            "age_enfant": "Âge de l'enfant",
            "zone": "Zone de résidence",
            "taille_menage": "Taille du ménage",
            "quintile": "Niveau de bien-être économique du ménage",
            "moustiquaire": "Utilisation d'une moustiquaire",
            "toilettes": "Type de toilettes",
            "source_eau": "Source d'eau",
            "evacuation_eaux": "Évacuation des eaux usées",
            "logement": "Qualité du logement"
        },

        "order": {
            "age_enfant": ["6-35 mois", "36-59 mois"],
            "zone": ["Urbaine", "Rurale"],
            "taille_menage": [
                "6 personnes ou moins",
                "Plus de 6 personnes"
            ],
            "quintile": ["Bas", "Moyen", "Eleve"],
            "moustiquaire": ["Oui", "Non"],
            "toilettes": [
                "Chasse d'eau",
                "Latrine a fosse",
                "Aucune installation"
            ],
            "source_eau": [
                "Eau courante",
                "Eau protegee",
                "Eau non protegee"
            ],
            "evacuation_eaux": [
                "Bonne methode",
                "Mauvaise methode"
            ],
            "logement": ["Moderne", "Traditionnel"]
        },

        "defaults": {
            "age_enfant": "6-35 mois",
            "zone": "Rurale",
            "taille_menage": "Plus de 6 personnes",
            "quintile": "Bas",
            "moustiquaire": "Oui",
            "toilettes": "Latrine a fosse",
            "source_eau": "Eau protegee",
            "evacuation_eaux": "Mauvaise methode",
            "logement": "Traditionnel"
        },

        "note": (
            "Les variables du ménage sont liées entre elles "
            "(zone, richesse, toilettes, eau, logement). "
            "Les combinaisons rares peuvent donner des estimations "
            "peu fiables."
        ),

        "display": {
            "Eleve": "Élevé",
            "Latrine a fosse": "Latrine à fosse",
            "Eau protegee": "Eau protégée",
            "Eau non protegee": "Eau non protégée",
            "Bonne methode": "Bonne méthode",
            "Mauvaise methode": "Mauvaise méthode"
        }
    }
}


# ============================================================
# 4. CHARGEMENT DES MODELES
# ============================================================

def _stamp(folder):
    """Date de dernière modification du modèle : sert à recharger
    automatiquement les chiffres après un réentraînement."""

    path = os.path.join(BASE, folder, "models", "meta.json")

    return os.path.getmtime(path) if os.path.isfile(path) else 0.0


@st.cache_resource
def _load(folder, stamp):

    model_path = os.path.join(
        BASE, folder, "models", "model.joblib"
    )

    meta_path = os.path.join(
        BASE, folder, "models", "meta.json"
    )

    try:
        model = joblib.load(model_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        return model, meta, None

    except Exception as e:
        return None, None, str(e)


def load(folder):

    return _load(folder, _stamp(folder))


# ============================================================
# 5. CLASSIFICATION DU NIVEAU DE RISQUE
# ============================================================

def risk_level(p, prev):

    if p < prev:
        level = "Faible"
        color = "green"

    elif p < 2 * prev:
        level = "Moyen"
        color = "orange"

    else:
        level = "Élevé"
        color = "red"

    rule = (
        f"Estimation : {p:.0%} | "
        f"Moyenne de la série : {prev:.0%}. "
        f"Faible : moins de {prev:.0%} ; "
        f"Moyen : de {prev:.0%} à {2 * prev:.0%} ; "
        f"Élevé : plus de {2 * prev:.0%}."
    )

    return level, color, rule


# ============================================================
# 6. CALCUL DES EFFETS DES VARIABLES
# ============================================================

def calculate_effects(model, vals, meta):

    rows = []

    for c in vals:

        if c in meta["numeric"]:

            lo, hi = meta["numeric"][c][:2]

            alternatives = np.linspace(
                float(lo),
                float(hi),
                15
            )

        else:

            alternatives = meta["categorical"][c]

        df = pd.DataFrame([
            {**vals, c: a}
            for a in alternatives
        ])

        probabilities = model.predict_proba(df)[:, 1]

        mean_probability = float(probabilities.mean())

        current_probability = float(
            model.predict_proba(pd.DataFrame([vals]))[0, 1]
        )

        difference = (
            current_probability - mean_probability
        ) * 100

        rows.append((c, difference))

    return sorted(
        rows,
        key=lambda x: -abs(x[1])
    )


# ============================================================
# 7. FORMULAIRE ET ESTIMATION
# ============================================================

def render_population(key, cfg):

    model, meta, error = load(key)

    if model is None:

        st.error(
            f"Impossible de charger le modèle : {key}"
        )

        st.caption(
            "Vérifiez les fichiers model.joblib et meta.json "
            "dans le dossier models."
        )

        if error:
            with st.expander("Détails de l'erreur"):
                st.code(error)

        return

    label = lambda c: cfg["labels"].get(
        c,
        c.replace("_", " ").capitalize()
    )

    show = lambda v: cfg["display"].get(v, v)

    ordered = lambda c, options: (
        [
            x for x in cfg["order"].get(c, [])
            if x in options
        ]
        +
        [
            x for x in options
            if x not in cfg["order"].get(c, [])
        ]
    )

    prev = float(meta.get("prevalence", 0.14))

    # Présentation de la population

    st.markdown(
        f"### {cfg['tab']}"
    )

    st.caption(cfg["subtitle"])

    # Avertissement

    if meta.get("synthetic", False):

        st.warning(
            "⚠️ Modèle entraîné sur des données synthétiques. "
            "Cette application est une démonstration technique "
            "et ne doit pas être utilisée pour une décision médicale."
        )

    else:

        st.info(
            "Prototype étudiant : cet outil ne remplace pas "
            "un examen médical ni l'avis d'un professionnel de santé."
        )

    # Indicateurs du modèle

    st.markdown("#### Vue d'ensemble du modèle")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Observations d'entraînement",
            f"{meta.get('n_rows', 0):,}".replace(",", " ")
        )

    with c2:
        st.metric(
            "Prévalence de la série",
            f"{prev:.1%}"
        )

    with c3:
        st.metric(
            "Modèle retenu",
            meta.get("best_model", "Non disponible")
        )

    st.divider()

    # Formulaire

    st.markdown("#### Saisie des informations")

    st.write(
        "Renseignez les informations pour effectuer "
        "une estimation à partir du modèle."
    )

    vals = {}

    numeric = meta.get("numeric", {})
    categorical = meta.get("categorical", {})

    col1, col2 = st.columns(2, gap="large")

    # Variables numériques

    for i, (c, values) in enumerate(numeric.items()):

        lo, hi, med = values[:3]

        column = col1 if i % 2 == 0 else col2

        with column:

            vals[c] = st.number_input(
                label(c),
                min_value=int(lo),
                max_value=int(hi),
                value=int(med),
                key=f"{key}_{c}"
            )

    # Variables catégorielles

    for j, (c, options) in enumerate(categorical.items()):

        options_ordered = ordered(c, options)

        default = cfg.get("defaults", {}).get(c)

        index = (
            options_ordered.index(default)
            if default in options_ordered
            else 0
        )

        column_index = (len(numeric) + j) % 2

        column = col1 if column_index == 0 else col2

        with column:

            vals[c] = st.selectbox(
                label(c),
                options_ordered,
                index=index,
                format_func=show,
                key=f"{key}_{c}"
            )

    if cfg.get("note"):

        st.info(cfg["note"])

    # Vérification de cohérence de l'âge

    if cfg.get("age_check"):

        var, minimums = cfg["age_check"]

        minimum_age = minimums.get(vals.get(var))

        if minimum_age and vals.get("age", 99) < minimum_age:

            st.warning(
                f"Combinaison peu plausible : "
                f"{vals['age']} ans avec la modalité "
                f"« {show(vals[var])} »."
            )

    st.divider()

    # Bouton d'estimation

    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])

    with col_btn2:

        estimate = st.button(
            "🩺  ESTIMER",
            type="primary",
            use_container_width=True,
            key=f"{key}_go"
        )

    # Résultats

    if estimate:

        try:

            input_df = pd.DataFrame([vals])

            probability = float(
                model.predict_proba(input_df)[0, 1]
            )

            level, color, rule = risk_level(
                probability,
                prev
            )

            st.markdown("### Résultat de l'estimation")

            st.markdown(
                """
                <div style="
                    background: linear-gradient(120deg, #123B5D, #087E8B);
                    padding: 22px;
                    border-radius: 15px;
                    color: white;
                    text-align: center;
                    margin-bottom: 15px;
                ">
                    <div style="font-size:15px;color:#E4F3F8;">
                        PROBABILITÉ ESTIMÉE
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            r1, r2 = st.columns(2)

            with r1:

                st.metric(
                    "Test positif estimé",
                    f"{probability:.1%}"
                )

            with r2:

                st.metric(
                    "Test négatif estimé",
                    f"{1 - probability:.1%}"
                )

            st.progress(
                min(max(probability, 0.0), 1.0)
            )

            # Niveau de risque

            if color == "green":

                st.success(
                    f"Niveau relatif : {level}"
                )

            elif color == "orange":

                st.warning(
                    f"Niveau relatif : {level}"
                )

            else:

                st.error(
                    f"Niveau relatif : {level}"
                )

            st.caption(rule)

            st.caption(
                "Cette catégorie est une classification technique "
                "fondée sur la prévalence de la série. "
                "Ce n'est pas un seuil médical validé."
            )

            st.divider()

            # Analyse des variables

            st.markdown(
                "### Analyse des variables"
            )

            effects = calculate_effects(
                model,
                vals,
                meta
            )

            up = [
                (c, d)
                for c, d in effects
                if d >= 1
            ][:3]

            down = [
                (c, d)
                for c, d in effects
                if d <= -1
            ][:3]

            def description(c):

                value = (
                    vals[c]
                    if c in numeric
                    else show(vals[c])
                )

                return f"{label(c)} : {value}"

            left, right = st.columns(2)

            with left:

                st.markdown("#### Facteurs associés à une hausse")

                if up:

                    for c, d in up:

                        st.write(
                            f"🔺 {description(c)} "
                            f"(+{d:.1f} points)"
                        )

                else:

                    st.write(
                        "Aucune variable ne se démarque."
                    )

            with right:

                st.markdown("#### Facteurs associés à une baisse")

                if down:

                    for c, d in down:

                        st.write(
                            f"🔻 {description(c)} "
                            f"({d:.1f} points)"
                        )

                else:

                    st.write(
                        "Aucune variable ne se démarque."
                    )

            st.caption(
                "Les écarts sont calculés en faisant varier "
                "une variable à la fois. Ils décrivent le comportement "
                "du modèle et ne démontrent pas une relation de cause à effet."
            )

            # Graphique des effets

            chart_data = pd.Series(
                {
                    label(c): d
                    for c, d in effects
                }
            ).sort_values()

            st.markdown(
                "#### Comparaison des variables"
            )

            st.bar_chart(
                chart_data,
                horizontal=True
            )

        except Exception as e:

            st.error(
                "Une erreur est survenue pendant l'estimation."
            )

            st.code(str(e))

    # ========================================================
    # 8. PERFORMANCES ET IMPORTANCE DES VARIABLES
    # ========================================================

    st.divider()

    with st.expander(
        "📊 Performances et variables importantes",
        expanded=False
    ):

        st.markdown("### Informations sur l'entraînement")

        st.write(
            f"**Modèle retenu :** {meta.get('best_model', 'Non disponible')}"
        )

        st.write(
            f"**Nombre de lignes :** {meta.get('n_rows', 'Non disponible')}"
        )

        st.write(
            f"**Taux de positivité :** {prev:.1%}"
        )

        if meta.get("test_metrics"):

            st.markdown("#### Performances sur le jeu de test")

            st.dataframe(
                pd.DataFrame(
                    [meta["test_metrics"]]
                ),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.warning(
                "Pas de jeu de test disponible. "
                "Les performances de validation croisée peuvent être "
                "instables, notamment si le nombre de cas positifs est faible."
            )

        # Validation croisée

        st.markdown(
            "#### Validation croisée"
        )

        if meta.get("cv_results"):

            cv_df = pd.DataFrame(
                meta["cv_results"]
            )

            st.dataframe(
                cv_df,
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info(
                "Aucun résultat de validation croisée disponible."
            )

        # Importance des variables

        st.markdown(
            "#### Importance des variables"
        )

        if meta.get("importances"):

            importance = pd.Series(
                {
                    label(k): v
                    for k, v in meta["importances"].items()
                }
            ).sort_values()

            st.bar_chart(
                importance,
                horizontal=True
            )

            st.caption(
                "Importance par permutation : baisse de l'AUC "
                "lorsqu'une variable est mélangée."
                +
                (
                    " Calculée sur les données d'entraînement."
                    if meta.get("importance_in_sample")
                    else "."
                )
            )

        else:

            st.info(
                "Aucune importance de variable disponible."
            )


# ============================================================
# 9. EN-TETE DE L'APPLICATION
# ============================================================

st.markdown("""
<div class="hero">
<h1>🩺 PALUCARE</h1>
<p>Tableau de bord intelligent de démonstration pour l'estimation du paludisme chez les populations vulnérables.</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 10. MENU LATERAL
# ============================================================

PAGE_ACCUEIL = "🏠 Tableau de bord"
PAGE_GROSSESSE = "🤰 Femme enceinte"
PAGE_ENFANTS = "👶 Nourrisson / enfant"


def aller_a(rubrique):
    """Appelée au clic sur « Accéder au modèle » : sélectionne la rubrique
    dans le menu latéral (clé « page »). C'est ce lien qui manquait."""

    st.session_state["page"] = rubrique


with st.sidebar:

    st.markdown("## 🩺 PALUCARE")

    st.caption(
        "Plateforme de démonstration"
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choisir une rubrique",
        [
            PAGE_ACCUEIL,
            PAGE_GROSSESSE,
            PAGE_ENFANTS
        ],
        key="page",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### À propos")

    st.write(
        "Cette application présente deux modèles "
        "de Machine Learning distincts."
    )

    st.caption(
        "Projet académique - Démonstration technique"
    )


# ============================================================
# 11. TABLEAU DE BORD PRINCIPAL
# ============================================================

if page == PAGE_ACCUEIL:

    st.markdown(
        "## Tableau de bord"
    )

    st.write(
        "Bienvenue dans PALUCARE. "
        "Sélectionnez une population pour accéder à son modèle."
    )

    # Deux cartes principales

    col1, col2 = st.columns(2, gap="large")

    with col1:

        with st.container(border=True):

            st.markdown("## 🤰")

            st.markdown(
                "### Femme enceinte"
            )

            st.write(
                "Modèle destiné à l'étude des femmes enceintes "
                "suivies en consultation prénatale."
            )

            model, meta, error = load("grossesse")

            if meta:

                st.success("Modèle chargé")

                st.metric(
                    "Observations",
                    f"{meta.get('n_rows', 0):,}".replace(",", " ")
                )

                st.caption(
                    f"Prévalence : "
                    f"{meta.get('prevalence', 0):.1%}"
                )

            else:

                st.error("Modèle non disponible")

            st.button(
                "Accéder au modèle →",
                key="go_grossesse",
                use_container_width=True,
                on_click=aller_a,
                args=(PAGE_GROSSESSE,)
            )

    with col2:

        with st.container(border=True):

            st.markdown("## 👶")

            st.markdown(
                "### Enfant de 6 à 59 mois"
            )

            st.write(
                "Modèle destiné à l'étude des enfants "
                "âgés de 6 à 59 mois."
            )

            model, meta, error = load("enfants")

            if meta:

                st.success("Modèle chargé")

                st.metric(
                    "Observations",
                    f"{meta.get('n_rows', 0):,}".replace(",", " ")
                )

                st.caption(
                    f"Prévalence : "
                    f"{meta.get('prevalence', 0):.1%}"
                )

            else:

                st.error("Modèle non disponible")

            st.button(
                "Accéder au modèle →",
                key="go_enfants",
                use_container_width=True,
                on_click=aller_a,
                args=(PAGE_ENFANTS,)
            )

    st.divider()

    # Informations générales

    st.markdown(
        "### Présentation du projet"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            """
            <div class="info-card">
                <h3>🤰 Grossesse</h3>
                <p>Un modèle dédié aux femmes enceintes.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            """
            <div class="info-card">
                <h3>👶 Enfance</h3>
                <p>Un modèle dédié aux enfants de 6 à 59 mois.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            """
            <div class="info-card">
                <h3>📊 Analyse</h3>
                <p>Performances, estimations et importance des variables.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "Important : les modèles entraînés sur des données synthétiques "
        "servent uniquement à une démonstration technique. "
        "Les résultats ne constituent pas un diagnostic médical."
    )


# ============================================================
# 12. PAGES DES MODELES
# ============================================================

elif page == PAGE_GROSSESSE:

    render_population(
        "grossesse",
        POP["grossesse"]
    )


elif page == PAGE_ENFANTS:

    render_population(
        "enfants",
        POP["enfants"]
    )


# ============================================================
# 13. PIED DE PAGE
# ============================================================

st.markdown("""
<div class="footer">
    PALUCARE · Projet académique · Démonstration technique sur données synthétiques
</div>
""", unsafe_allow_html=True)