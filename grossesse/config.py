"""Paramètres du générateur de données synthétiques (Groupe 1 : FEMMES ENCEINTES, RISQUE DE PALUDISME POSITIF).

SOURCE : mémoire « Facteurs associés aux décès liés au paludisme chez les femmes enceintes » (Balde Ansumane, cote 9851),
analyse rétrospective d'une étude transversale sur 792 femmes enceintes vues en consultation prénatale (CPN) dans le secteur
autonome de Bissau (GUINÉE-BISSAU), 2023. La variable étudiée est la goutte épaisse positive (oui/non) : 99 positives (12,5 %),
693 négatives (tableau 4).

COMMENT LE JEU EST FABRIQUÉ : (1) chaque variable est tirée selon sa répartition publiée (tableaux 2 à 4) ; (2) le résultat
(positive / négative) est tiré avec un modèle logistique dont les effets sont les ODDS RATIOS BRUTS publiés (tableaux 5 et 6) ;
l'ordonnée à l'origine est calibrée pour retrouver 12,5 % de positives. Les effets viennent donc de la thèse.

LIMITES : (1) la thèse ne publie PAS d'effectifs de positives par catégorie, seulement des odds ratios : les variables sont tirées
indépendamment, et les effets sont supposés s'additionner sur l'échelle logit ; (2) le mémoire est incohérent : titre et plusieurs
tableaux parlent de « décès liés au paludisme » alors que la variable est la goutte épaisse ; (3) certaines valeurs sont douteuses :
SP à la CPN OR = 0,16 avec un intervalle [0,006-0,038] qui ne contient pas l'estimation (exclu par défaut, voir INCLURE_SP_CPN) ;
primigeste OR = 1,65 (tableau 5) ou 2,41 (tableau 6) ; les effets de l'âge (>= 25 ans plus à risque) et de la primigestité vont
dans des sens qui se contredisent en partie ; seuls la gestité, l'âge et (selon le texte) la SP sont significatifs ;
(4) contexte guinéen, pas burkinabè ; (5) le test est une goutte épaisse (parasite), pas une sérologie.
"""
import math

TARGET = "paludisme_positif"      # 1 = goutte épaisse positive
N_STUDY = 792                    # taille de l'étude de Balde
PREVALENCE = 584 / 3475          # 16,8 % de gouttes épaisses positives (Nanoro, Burkina Faso)

INCLURE_SP_CPN = False            # OR = 0,16 à intervalle incohérent : mettre True pour l'inclure malgré tout

# Répartitions publiées (effectifs sur 792)
CATEGORICAL = {
    "gestite": {"Paucigeste": 252, "Primigeste": 343, "Multigeste": 147, "Grande multigeste": 40},     # tableau 3
    "moustiquaire_recue": {"Oui": 699, "Non": 93},                                                      # tableau 4
    "sp_doses": {"Moins de 3 doses": 588, "3 doses ou plus": 204},                                      # tableau 4
    "statut_matrimonial": {"Celibataire": 156, "Mariee": 636},                                          # tableau 2
    "instruction": {"Oui": 622, "Non": 170},                                                            # tableau 2
}
if INCLURE_SP_CPN:
    CATEGORICAL["sp_cpn"] = {"Oui": 683, "Non": 109}                                                    # tableau 4

# Âge : moyenne 26,9, écart-type 5,93, extrêmes 15-49 (tableau 2)
AGE = {"mean": 26.9, "sd": 5.93, "min": 15, "max": 49}
# Cohérence minimale âge/gestité (bon sens, pas une donnée de la thèse)
AGE_MIN_BY_GESTITE = {"Primigeste": 15, "Paucigeste": 16, "Multigeste": 22, "Grande multigeste": 27}

# Effets (log des odds ratios BRUTS publiés), ajoutés au logit du risque de positivité
AGE_25_PLUS_EFFECT = math.log(1.96)          # tableau 5 : >= 25 ans vs < 25 ans
EFFECTS = {
    ("gestite", "Primigeste"): math.log(1.646),         # tableau 5 (2,41 au tableau 6)
    ("moustiquaire_recue", "Oui"): math.log(0.58),      # tableau 6 (p = 0,08)
    ("sp_doses", "3 doses ou plus"): math.log(0.37),    # tableau 6 (p = 0,126)
    ("statut_matrimonial", "Mariee"): math.log(0.75),   # tableau 5 (non significatif)
    ("instruction", "Oui"): math.log(1.134),            # tableau 5 (non significatif)
}
if INCLURE_SP_CPN:
    EFFECTS[("sp_cpn", "Oui")] = math.log(0.16)         # tableau 6
# Non retenus : trimestre, CPN tardive, nombre de visites CPN (pas d'effet brut publié exploitable).
