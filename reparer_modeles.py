"""Répare les modèles en une seule commande : contrôle des fichiers, préparation, entraînement, vérification.

    python reparer_modeles.py

Il s'arrête avec un message clair au premier problème trouvé. À lancer depuis le dossier qui contient app.py.
"""
import argparse, csv, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--grossesse", default="synthetic_femmes_enceintes.csv", help="nom du fichier des gestantes (dossier grossesse/data)")
ap.add_argument("--enfants", default="synthetic_enfant.csv", help="nom du fichier des enfants (dossier enfants/data)")
ap.add_argument("--lignes-grossesse", type=int, default=1584)
ap.add_argument("--lignes-enfants", type=int, default=5764)
a = ap.parse_args()
BASE = os.path.dirname(os.path.abspath(__file__))
POP = {"grossesse": (a.grossesse, a.lignes_grossesse), "enfants": (a.enfants, a.lignes_enfants)}

def stop(msg):
    print("\n[ARRÊT] " + msg); sys.exit(1)

def lignes(chemin):
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1

print("=== 1. Contrôle des fichiers ===")
for nom in ("entrainer_tout.py", "preparer_donnees.py", "app.py"):
    if not os.path.isfile(os.path.join(BASE, nom)): stop(f"{nom} est absent du dossier {BASE}.")
txt = open(os.path.join(BASE, "entrainer_tout.py"), encoding="utf-8").read()
if "--regenerer" not in txt:
    stop("entrainer_tout.py est l'ANCIENNE version : elle régénère les données et écrase les vôtres. "
         "Remplacez-le par la version corrigée (dossier scripts_noms_personnalises).")
print("entrainer_tout.py : version corrigée.")
for pop, (fichier, attendu) in POP.items():
    chemin = os.path.join(BASE, pop, "data", fichier)
    if not os.path.isfile(chemin):
        dispo = sorted(f for f in os.listdir(os.path.dirname(chemin)) if f.lower().endswith(".csv")) if os.path.isdir(os.path.dirname(chemin)) else []
        stop(f"Fichier introuvable : {chemin}\n         CSV présents : {dispo}\n         Relancez avec --{pop} <nom du bon fichier>.")
    n = lignes(chemin)
    print(f"{pop:10s}: {fichier} = {n} lignes (attendu {attendu})")
    if n != attendu:
        indice = {792: "version régénérée d'origine", 793 - 1: "version régénérée d'origine", 5669: "version sans les enfants de Bouda"}.get(n, "contenu différent")
        stop(f"{fichier} contient {n} lignes au lieu de {attendu} ({indice}). Copiez le bon fichier, puis relancez.")

print("\n=== 2. Préparation des données (colonnes du code, sans case vide) ===")
subprocess.run([sys.executable, "preparer_donnees.py",
                "--enfants", os.path.join("enfants", "data", a.enfants),
                "--grossesse", os.path.join("grossesse", "data", a.grossesse)], cwd=BASE, check=True)

print("\n=== 3. Entraînement ===")
subprocess.run([sys.executable, "entrainer_tout.py", "--donnees-grossesse", a.grossesse, "--donnees-enfants", a.enfants], cwd=BASE, check=True)

print("\n=== 4. Vérification : les modèles correspondent-ils aux données ? ===")
ok = True
for pop, (fichier, attendu) in POP.items():
    meta = json.load(open(os.path.join(BASE, pop, "models", "meta.json"), encoding="utf-8"))
    n = lignes(os.path.join(BASE, pop, "data", fichier))
    bon = meta["n_rows"] == n == attendu
    ok &= bon
    cv = meta["cv_results"][0]
    print(f"{pop:10s}: modèle entraîné sur {meta['n_rows']} lignes | prévalence {meta['prevalence']:.1%} | "
          f"meilleur : {meta['best_model']} (AUC {cv['auc']}) -> {'OK' if bon else 'PAS COHÉRENT'}")
print("\nTOUT EST OK : vous pouvez lancer l'application." if ok else "\nPROBLÈME : les modèles ne correspondent pas aux données attendues.")
sys.exit(0 if ok else 1)
