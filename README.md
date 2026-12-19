# IHM combinée v2 : paludisme chez les personnes vulnérables

Une application, deux onglets, **deux modèles distincts** (variables et cibles différentes) :

| Onglet | Cible | Source | Correspond à l'énoncé ? |
|---|---|---|---|
| Enfant (6-59 mois) | **test positif / négatif** au paludisme | thèse Nassouri (EDS 2021, Burkina Faso, 5 669 enfants, 795 positifs) | **Oui** |
| Femme enceinte | **goutte épaisse positive / négative** | mémoire Balde (Bissau, Guinée-Bissau, 792 gestantes, 99 positives) | **Oui**, avec réserves (voir ci-dessous) |

## Lancer
```bash
pip install -r requirements.txt
python entrainer_tout.py
streamlit run app.py
```
Sous Windows : `& "D:\Machine Learning p\venv\Scripts\python.exe" entrainer_tout.py`, puis `... -m streamlit run app.py`.

## À savoir
- **Toutes les données sont synthétiques** : tirées de proportions publiées (voir `config.py` de chaque dossier pour les sources et les limites).
- Enfants : variables supposées indépendantes sachant le résultat alors qu'elles sont liées (zone rurale, pauvreté, toilettes, eau, logement) : les AUC (~0,77) sont probablement **optimistes** par rapport à de vraies données.
- Le test du paludisme dans la thèse est une microscopie (parasite), pas une sérologie (anticorps).
- Femmes enceintes : le mémoire de Balde est incohérent (titre sur les « décès », variable étudiée = goutte épaisse), publie des odds ratios (pas d'effectifs de positives par catégorie), certains douteux (SP : OR 0,16 à intervalle incohérent, exclu par défaut, voir `INCLURE_SP_CPN` dans `grossesse/config.py`), et concerne la Guinée-Bissau. Les effets du jeu synthétique sont les odds ratios BRUTS publiés ; l'AUC maximale atteignable est d'environ 0,65 (0,67 en validation croisée sur 792 lignes).
- Vraies données : `python train.py --data mon_fichier.csv` dans le dossier concerné (mêmes noms de colonnes).

## Si Windows bloque un fichier de scikit-learn
Message « Une stratégie de contrôle d'application a bloqué ce fichier » : `train.py` continue alors avec la régression logistique seule
et l'indique à l'écran (Random Forest et Gradient Boosting sont ignorés). Pour comparer les trois algorithmes, entraînez dans WSL
(Ubuntu) ou Google Colab, ou essayez `pip install --force-reinstall --no-cache-dir scikit-learn` dans le venv.
Les avertissements « InconsistentVersionWarning » au chargement des modèles fournis sont sans gravité ; ils disparaissent après `entrainer_tout.py`.
