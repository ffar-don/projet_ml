"""Prépare les fichiers de données pour le code d'entraînement, SANS changer leurs noms.

    python preparer_donnees.py
    python preparer_donnees.py --enfants enfants/data/synthetic_enfant.csv --grossesse grossesse/data/synthetic_femmes_enceintes.csv

Pour chaque fichier :
  - si c'est la version « complète » (colonnes en plus, cases vides), elle est sauvegardée à côté sous le nom
    <nom>_complet.csv, puis le fichier est remplacé par la version attendue par le code (colonnes d'origine, sans case vide) ;
  - si le fichier est déjà bon, il n'est pas modifié.
"""
import argparse, os, sys
import pandas as pd

ATTENDU = {
    "enfants": ["age_enfant", "zone", "taille_menage", "quintile", "moustiquaire", "toilettes",
                "source_eau", "evacuation_eaux", "logement", "synthetique", "paludisme_positif"],
    "grossesse": ["age", "gestite", "moustiquaire_recue", "sp_doses", "statut_matrimonial", "instruction",
                  "synthetique", "paludisme_positif"],
}

def preparer(nom, chemin):
    print(f"\n=== {nom} : {chemin}")
    if not os.path.isfile(chemin):
        dossier = os.path.dirname(chemin) or "."
        dispo = [f for f in os.listdir(dossier) if f.lower().endswith(".csv")] if os.path.isdir(dossier) else []
        sys.exit(f"Fichier introuvable. Fichiers CSV présents dans {dossier} : {dispo or 'aucun'}\n"
                 f"Relancez avec --{nom} <chemin du bon fichier>.")
    d = pd.read_csv(chemin, encoding="utf-8-sig")
    cols = ATTENDU[nom]
    manquantes = [c for c in cols if c not in d.columns]
    if manquantes:
        sys.exit(f"Colonnes attendues absentes : {manquantes}. Ce n'est pas le bon fichier ({nom}).")
    propre = d[cols].dropna(subset=cols)
    deja_bon = list(d.columns) == cols and len(propre) == len(d)
    if deja_bon:
        print(f"Déjà au bon format : {len(d)} lignes, {len(cols)} colonnes. Fichier non modifié.")
        return
    sauvegarde = os.path.splitext(chemin)[0] + "_complet.csv"
    if not os.path.exists(sauvegarde):
        d.to_csv(sauvegarde, index=False, encoding="utf-8-sig")
        print(f"Version complète sauvegardée : {sauvegarde} ({len(d)} lignes, {d.shape[1]} colonnes)")
    for c in ("paludisme_positif",):
        propre[c] = propre[c].astype(int)
    propre.to_csv(chemin, index=False)
    print(f"Fichier remplacé par la version pour le code : {len(propre)} lignes, {len(cols)} colonnes "
          f"({len(d) - len(propre)} ligne(s) incomplète(s) retirée(s) : elles n'ont pas les variables du code).")

ap = argparse.ArgumentParser()
ap.add_argument("--enfants", default=os.path.join("enfants", "data", "synthetic_enfant.csv"))
ap.add_argument("--grossesse", default=os.path.join("grossesse", "data", "synthetic_femmes_enceintes.csv"))
a = ap.parse_args()
preparer("enfants", a.enfants)
preparer("grossesse", a.grossesse)
print("\nTerminé. Lancez maintenant : python entrainer_tout.py")
