"""Paramètres du générateur de données synthétiques (Groupe 1 : enfants de 6 à 59 mois, RISQUE DE PALUDISME POSITIF).

SOURCE : thèse « Influence de l'assainissement dans les ménages sur la transmission du paludisme chez les enfants
de 06 à 59 mois au Burkina Faso en 2021 : analyse secondaire des données de l'enquête démographique de santé 2021 »
(Nassouri Yemboaro Ismaël, thèse n° 3259, UFR/SDS, 2025). Enfants testés par microscopie ; prévalence ~14 %.

Le tableau XII de la thèse (analyse univariée) publie, pour chaque variable, le nombre d'enfants POSITIFS et NÉGATIFS
par modalité. On en déduit P(modalité | positif) et P(modalité | négatif), puis on tire chaque variable selon ces
proportions. Le signal vient donc de chiffres publiés, sur un grand effectif (795 positifs, 4 874 négatifs).

LIMITES : (1) variables supposées INDÉPENDANTES sachant le résultat (Bayes naïf) alors qu'elles sont très liées
(zone rurale, pauvreté, type de toilettes, source d'eau, logement) : le signal du jeu synthétique est donc probablement
SURESTIMÉ par rapport à de vraies données ; (2) les chiffres publiés sont des effectifs bruts d'une enquête par sondage
(pas de pondération) ; (3) le test est une microscopie (parasite), pas une sérologie (anticorps) ; (4) quelques valeurs
manquent (5 669 enfants avec données complètes sur 5 715 testés).
"""

TARGET = "paludisme_positif"      # 1 = test positif, 0 = négatif
N_POS, N_NEG = 795, 4874          # effectifs du tableau XII

# {variable: {modalité: (positifs, négatifs)}}, tableaux XII et XIV de la thèse
TABLE_XII = {
    "age_enfant": {"6-35 mois": (357, 2538), "36-59 mois": (438, 2336)},
    "zone": {"Urbaine": (57, 1320), "Rurale": (738, 3554)},
    "taille_menage": {"6 personnes ou moins": (242, 1949), "Plus de 6 personnes": (552, 2926)},
    "quintile": {"Bas": (484, 1867), "Moyen": (168, 1081), "Eleve": (143, 1926)},
    "moustiquaire": {"Non": (296, 1465), "Oui": (499, 3409)},
    "toilettes": {"Chasse d'eau": (2, 92), "Latrine a fosse": (365, 3067), "Aucune installation": (428, 1715)},
    "source_eau": {"Eau courante": (84, 1358), "Eau protegee": (498, 2612), "Eau non protegee": (213, 904)},
    "evacuation_eaux": {"Bonne methode": (10, 185), "Mauvaise methode": (785, 4689)},
    "logement": {"Moderne": (454, 2188), "Traditionnel": (341, 2686)},
}
# Non retenues car non associées au paludisme dans la thèse : sexe de l'enfant (p = 0,835), âge du chef de ménage
# (p = 0,629), niveau d'instruction du chef de ménage (p = 0,714).
