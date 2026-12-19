"""Génère un jeu SYNTHÉTIQUE de femmes enceintes à partir du mémoire de Balde (voir config.py).

    python generate_synthetic.py                 # 792 lignes, ~12,5 % de positives
    python generate_synthetic.py --n 5000        # plus de lignes N'AJOUTE PAS d'information
Principe : variables tirées selon les répartitions publiées ; résultat tiré par un modèle logistique dont les effets sont
les odds ratios bruts publiés, l'ordonnée à l'origine étant calibrée sur la prévalence de 12,5 %.
"""
import argparse, os
import numpy as np, pandas as pd
import config as C

def _calibrate_intercept(score, prevalence):
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(mid + score)))).mean() < prevalence else (lo, mid)
    return (lo + hi) / 2

def generate(n=C.N_STUDY, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for col, dist in C.CATEGORICAL.items():
        mods = list(dist); p = np.array(list(dist.values()), float); p /= p.sum()
        df[col] = rng.choice(mods, size=n, p=p)
    a = C.AGE
    draw = lambda k: np.clip(np.round(rng.normal(a["mean"], a["sd"], k)), a["min"], a["max"]).astype(int)
    age = draw(n); amin = df["gestite"].map(C.AGE_MIN_BY_GESTITE).to_numpy()
    for _ in range(100):
        bad = age < amin
        if not bad.any(): break
        age[bad] = draw(int(bad.sum()))
    age = np.maximum(age, amin)
    df.insert(0, "age", age)
    score = C.AGE_25_PLUS_EFFECT * (df["age"] >= 25).to_numpy().astype(float)
    for (col, mod), eff in C.EFFECTS.items():
        score += eff * (df[col] == mod).to_numpy()
    b0 = _calibrate_intercept(score, C.PREVALENCE)
    df[C.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-(b0 + score)))).astype(int)
    df["synthetique"] = True
    return df[[c for c in df.columns if c != C.TARGET] + [C.TARGET]]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=C.N_STUDY)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/synthetic_pg.csv")
    a = ap.parse_args()
    df = generate(a.n, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    with open(os.path.join(os.path.dirname(a.out) or ".", "DATA_WARNING.txt"), "w", encoding="utf-8") as f:
        f.write("DONNÉES SYNTHÉTIQUES : répartitions et odds ratios bruts publiés dans le mémoire de Balde (Bissau, n=792), "
                "variables supposées indépendantes. Ne pas présenter comme des données réelles.\n")
    print(f"{len(df)} lignes -> {a.out} | positives = {df[C.TARGET].sum()} ({df[C.TARGET].mean():.1%})")
