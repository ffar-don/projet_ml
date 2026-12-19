"""Entraîne et compare des modèles, sauvegarde le meilleur (AUC en validation croisée).

    python train.py                                   # jeu synthétique par défaut
    python train.py --data mes_donnees.csv            # vraies données (mêmes noms de colonnes)
Cible : paludisme_positif (0/1). Classe minoritaire (~18 %) : pas de pondération des classes, pour garder des probabilités
interprétables ; rappel, précision et F1 sont calculés avec un seuil égal au taux de positivité du jeu d'entraînement.

RÉPARTITION DES DONNÉES (affichée à chaque exécution)
  - Test        : 20 % des lignes, mis de côté et utilisé UNE SEULE FOIS pour évaluer le modèle retenu.
                  (seulement si le fichier a au moins 500 lignes ; sinon pas de jeu de test)
  - Entraînement: les 80 % restants. Ils servent à comparer les modèles par validation croisée :
      * chaque pli de validation = 1/5 de ces 80 % (soit 16 % du total) ;
      * chaque pli d'entraînement = 4/5 de ces 80 % (soit 64 % du total).
    Puis le meilleur modèle est réentraîné sur la totalité des 80 %.
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
except ImportError as e:   # ex. Windows bloque un fichier compilé de scikit-learn (stratégie de contrôle d'application)
    GradientBoostingClassifier = RandomForestClassifier = None
    print(f"/!\\ Random Forest et Gradient Boosting indisponibles ({str(e)[:90]}...). Seule la régression logistique est comparée.")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import config as C          # fichier config.py du dossier : fournit le nom de la colonne cible (C.TARGET)
warnings.filterwarnings("ignore")


def fmt(n):
    """Écrit un entier avec une espace pour les milliers (5669 -> '5 669')."""
    return f"{int(n):,}".replace(",", " ")


def permutation_importance_auc(pipe, X, y, n_repeats=20, seed=0):
    """Importance par permutation (baisse moyenne d'AUC) : version maison, sans sklearn.inspection.
    On mélange une colonne à la fois ; plus l'AUC baisse, plus la variable compte pour le modèle."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, pipe.predict_proba(X)[:, 1]); out = {}
    for c in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy(); Xp[c] = rng.permutation(Xp[c].to_numpy())      # casse le lien entre la variable et la cible
            drops.append(base - roc_auc_score(y, pipe.predict_proba(Xp)[:, 1]))
        out[c] = float(np.mean(drops))
    return out


def build_models():
    """Modèles comparés. Pas de pondération des classes : on garde des probabilités interprétables."""
    models = {
        "Regression logistique": LogisticRegression(max_iter=2000),     # référence simple et interprétable
    }
    if RandomForestClassifier is not None:                               # absents si scikit-learn est bloqué par Windows
        models["Random Forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0)
        models["Gradient Boosting"] = GradientBoostingClassifier(random_state=0)
    try:
        from xgboost import XGBClassifier                                # optionnel : seulement si le paquet est installé
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          eval_metric="logloss", random_state=0)
    except ImportError:
        pass
    return models


def metrics(y, proba, thr):
    """AUC (indépendante du seuil) puis rappel, précision et F1 pour un seuil de décision `thr`."""
    pred = (proba >= thr).astype(int)
    return {"auc": roc_auc_score(y, proba), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}


def split_summary(n_total, n_pos, Xtr, ytr, Xte, yte, has_test, cv):
    """Calcule et affiche les effectifs d'entraînement, de validation et de test. Renvoie un dictionnaire (sauvegardé dans meta.json)."""
    folds = [(len(tr), len(va), int(ytr.iloc[va].sum())) for tr, va in cv.split(Xtr, ytr)]   # les 25 plis (5 x 5)
    tr_sz = [f[0] for f in folds]; va_sz = [f[1] for f in folds]; va_pos = [f[2] for f in folds]
    s = {"total": int(n_total), "total_positifs": int(n_pos),
         "train": int(len(Xtr)), "train_positifs": int(ytr.sum()),
         "test": int(len(Xte)) if has_test else 0, "test_positifs": int(yte.sum()) if has_test else 0,
         "pli_entrainement": [int(min(tr_sz)), int(max(tr_sz))], "pli_validation": [int(min(va_sz)), int(max(va_sz))],
         "pli_validation_positifs": [int(min(va_pos)), int(max(va_pos))]}
    rng_ = lambda lo_hi: fmt(lo_hi[0]) if lo_hi[0] == lo_hi[1] else f"{fmt(lo_hi[0])} à {fmt(lo_hi[1])}"
    print("\n" + "=" * 78)
    print(f"RÉPARTITION DES DONNÉES : {fmt(n_total)} lignes, dont {fmt(n_pos)} positives ({n_pos / n_total:.1%})")
    print("=" * 78)
    print(f"  Entraînement + validation : {fmt(s['train'])} lignes ({s['train'] / n_total:.0%}), dont {fmt(s['train_positifs'])} positives")
    print(f"     validation croisée {cv.cvargs['n_splits']} plis x {cv.n_repeats} répétitions = {len(folds)} entraînements par modèle")
    print(f"     - pli d'entraînement : {rng_(s['pli_entrainement'])} lignes ({np.mean(tr_sz) / n_total:.0%} du total)")
    print(f"     - pli de validation  : {rng_(s['pli_validation'])} lignes ({np.mean(va_sz) / n_total:.0%} du total), "
          f"dont {rng_(s['pli_validation_positifs'])} positives")
    if has_test:
        print(f"  Test (utilisé une seule fois) : {fmt(s['test'])} lignes ({s['test'] / n_total:.0%}), dont {fmt(s['test_positifs'])} positives")
    else:
        print("  Test : AUCUN (moins de 500 lignes : trop peu de cas positifs pour en réserver) ; on se fie à la validation croisée.")
    print("=" * 78)
    return s


def main():
    ap = argparse.ArgumentParser()
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_DATA = os.path.join(BASE_DIR, "data", "synthetic_femme_enc.csv")
    DEFAULT_OUT = os.path.join(BASE_DIR, "models")
    ap.add_argument("--data", default=DEFAULT_DATA)                  # version GESTANTES ; pour les enfants : data/synthetic_enf.csv
    ap.add_argument("--target", default=C.TARGET)                               # colonne à prédire (0/1)
    ap.add_argument("--shuffle-target", action="store_true", help="contrôle : mélange la cible (AUC attendue ~ 0,5)")
    ap.add_argument("--outdir", default=DEFAULT_OUT)                               # dossier de sortie (modèle + métriques)
    ap.add_argument("--test-size", type=float, default=None,
                    help="part réservée au test ; par défaut 0,2 si >= 500 lignes, sinon aucune (trop peu de cas positifs)")
    a = ap.parse_args()

    # ---------- 1. Lecture des données et séparation variables / cible ----------
    df = pd.read_csv(a.data)
    synthetic = bool(df["synthetique"].all()) if "synthetique" in df else False   # drapeau « données fictives »
    y = df[a.target].astype(int)
    X = df.drop(columns=[a.target, "synthetique"], errors="ignore")
    if a.shuffle_target:                                                          # contrôle : sans lien, l'AUC doit tomber vers 0,5
        y = y.sample(frac=1, random_state=0).reset_index(drop=True)
    num = X.select_dtypes("number").columns.tolist()                              # variables numériques : standardisées
    cat = [c for c in X.columns if c not in num]                                  # variables catégorielles : one-hot (0/1)
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

    # ---------- 2. Séparation entraînement / test ----------
    ts = a.test_size if a.test_size is not None else (0.2 if len(X) >= 500 else 0.0)
    if ts > 0:
        # stratify=y : la proportion de positifs est la même dans l'entraînement et dans le test
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, stratify=y, random_state=0)
    else:   # peu de données : pas de jeu de test (trop peu de cas positifs), on s'appuie sur la validation croisée
        Xtr, ytr, Xte, yte = X, y, X, y
    thr = float(ytr.mean())     # seuil de décision = taux de positivité (les classes sont déséquilibrées)

    # ---------- 3. Validation croisée stratifiée, répétée : 5 plis x 5 répétitions, sur le jeu d'entraînement ----------
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    split = split_summary(len(X), int(y.sum()), Xtr, ytr, Xte, yte, ts > 0, cv)   # affiche les effectifs

    rows, pipes = [], {}
    for name, est in build_models().items():
        pipe = Pipeline([("pre", pre), ("clf", est)]); res_folds = []             # prétraitement + modèle dans un même pipeline
        for tr, va in cv.split(Xtr, ytr):
            m = clone(pipe).fit(Xtr.iloc[tr], ytr.iloc[tr])                       # entraîne sur le pli d'entraînement
            res_folds.append(metrics(ytr.iloc[va], m.predict_proba(Xtr.iloc[va])[:, 1],   # évalue sur le pli de validation
                                     float(ytr.iloc[tr].mean())))
        f = pd.DataFrame(res_folds)
        rows.append({"modele": name, **{k: round(float(f[k].mean()), 3) for k in f}, "auc_ecart_type": round(float(f["auc"].std()), 3)})
        pipes[name] = pipe
    res = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)   # classement par AUC moyenne
    print(f"\nValidation croisée (5 plis x 5 répétitions, seuil = taux de positivité {thr:.1%}) :\n", res.to_string(index=False))

    # ---------- 4. Meilleur modèle : réentraînement sur tout le jeu d'entraînement, puis test unique ----------
    best = res.loc[0, "modele"]; pipe = pipes[best].fit(Xtr, ytr)
    if ts > 0:
        test = {k: round(float(v), 3) for k, v in metrics(yte, pipe.predict_proba(Xte)[:, 1], thr).items()}
        print(f"\nMeilleur modèle : {best} | jeu de test ({ts:.0%}, {int(yte.sum())} positifs) : {test}")
    else:
        test = None
        print(f"\nMeilleur modèle : {best} | pas de jeu de test (données trop peu nombreuses) : se fier à la validation croisée")
    # importance mesurée sur le test s'il existe, sinon sur les données d'entraînement (alors optimiste)
    importances = dict(sorted(permutation_importance_auc(pipe, Xte, yte).items(), key=lambda t: -t[1]))

    # ---------- 5. Sauvegarde : modèle, métadonnées pour l'IHM (dont les effectifs) et tableau de résultats ----------
    os.makedirs(a.outdir, exist_ok=True)
    joblib.dump(pipe, os.path.join(a.outdir, "model.joblib"))
    meta = {"best_model": best, "synthetic": synthetic, "target": a.target, "n_rows": int(len(df)),
            "prevalence": float(y.mean()),
            "numeric": {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())] for c in num},
            "categorical": {c: sorted(X[c].dropna().unique().tolist()) for c in cat},
            "cv_results": res.to_dict("records"), "test_metrics": test, "importance_in_sample": ts == 0,
            "importances": importances, "split": split}
    json.dump(meta, open(os.path.join(a.outdir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    res.to_csv(os.path.join(a.outdir, "cv_results.csv"), index=False)
    if synthetic:
        print("\n/!\\ Données SYNTHÉTIQUES : les scores ne valent que pour ces proportions publiées et l'hypothèse d'indépendance.")


if __name__ == "__main__":
    main()