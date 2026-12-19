"""Génère un jeu SYNTHÉTIQUE d'enfants (6-59 mois) à partir du tableau XII de la thèse (voir config.py).

    python generate_synthetic.py                 # 5 669 lignes, 795 positifs (comme l'étude)
Principe : on fixe le résultat (positif / négatif) puis on tire chaque variable selon P(modalité | résultat).
"""
import argparse, os
import numpy as np, pandas as pd
import config as C

def generate(n=C.N_POS + C.N_NEG, seed=42):
    rng = np.random.default_rng(seed)
    n_pos = int(round(n * C.N_POS / (C.N_POS + C.N_NEG)))
    y = np.array([1] * n_pos + [0] * (n - n_pos))
    df = pd.DataFrame({C.TARGET: y})
    for var, levels in C.TABLE_XII.items():
        mods = list(levels)
        p_pos = np.array([levels[m][0] for m in mods], float); p_pos /= p_pos.sum()
        p_neg = np.array([levels[m][1] for m in mods], float); p_neg /= p_neg.sum()
        col = np.empty(n, dtype=object)
        col[y == 1] = rng.choice(mods, size=n_pos, p=p_pos)
        col[y == 0] = rng.choice(mods, size=n - n_pos, p=p_neg)
        df[var] = col
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df["synthetique"] = True
    return df[[c for c in df.columns if c != C.TARGET] + [C.TARGET]]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=C.N_POS + C.N_NEG)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/synthetic_enf.csv")
    a = ap.parse_args()
    df = generate(a.n, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    with open(os.path.join(os.path.dirname(a.out) or ".", "DATA_WARNING.txt"), "w", encoding="utf-8") as f:
        f.write("DONNÉES SYNTHÉTIQUES : tirées des proportions publiées (thèse Nassouri, tableau XII, EDS 2021) "
                "en supposant les variables indépendantes sachant le résultat. Ne pas présenter comme des données réelles.\n")
    print(f"{len(df)} lignes -> {a.out} | positifs = {df[C.TARGET].sum()} ({df[C.TARGET].mean():.1%})")
