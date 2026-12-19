"""Entraîne les deux modèles SANS écraser les données.

Exécution :
    python entrainer_tout.py                 # utilise les fichiers data/ tels quels (conserve les données enrichies)
    python entrainer_tout.py --regenerer     # régénère d'abord les données synthétiques d'origine (ÉCRASE data/)

generate_synthetic.py n'est lancé que si --regenerer est donné, ou si le fichier de données n'existe pas encore.
"""

import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

populations = ("grossesse", "enfants")
DONNEES = {
    "grossesse": "synthetic_femme_enc_complet.csv",
    "enfants": "synthetic_enfant.csv"
}

parser = argparse.ArgumentParser()
parser.add_argument("--regenerer", action="store_true",
                    help="régénère les données synthétiques d'origine (écrase les fichiers data/)")
args = parser.parse_args()

for population in populations:
    dossier = os.path.join(BASE_DIR, population)
    fichier_donnees = os.path.join(dossier, "data", DONNEES[population])

    print(f"\n{'=' * 60}")
    print(f"TRAITEMENT : {population.upper()}")
    print(f"{'=' * 60}")

    # la génération n'a lieu que sur demande, ou si le fichier de données est absent
    scripts = []
    if args.regenerer or not os.path.isfile(fichier_donnees):
        scripts.append(("generate_synthetic.py", []))
    else:
        with open(fichier_donnees, encoding="utf-8-sig") as f:
            n_lignes = sum(1 for _ in f) - 1
        print(f"Données conservées : {fichier_donnees} ({n_lignes} lignes)")
    scripts.append(("train.py", ["--data", os.path.join("data", DONNEES[population])]))

    for script, options in scripts:
        chemin = os.path.join(dossier, script)

        if not os.path.isfile(chemin):
            raise FileNotFoundError(f"Script introuvable : {chemin}")

        print(f"\nExécution : {script}")

        subprocess.run(
            [sys.executable, chemin, *options],
            cwd=dossier,
            check=True
        )

print("\nTous les entraînements sont terminés.")
print("Vous pouvez lancer : streamlit run app.py")