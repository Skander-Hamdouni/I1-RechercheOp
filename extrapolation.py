import json
import numpy as np
import os

FICHIER_SOURCE = "resultats_complexite.json" 
FICHIER_CIBLE = "resultats_complets.json"    

def extrapoler_10000():
    if not os.path.exists(FICHIER_SOURCE):
        print(f"Erreur : Le fichier {FICHIER_SOURCE} est introuvable.")
        return

    with open(FICHIER_SOURCE, 'r', encoding='utf-8') as f:
        donnees = json.load(f)

    n_cible = 10000
    nb_iter = 100
    cles_mesure = ['theta_NO', 'theta_BH', 't_NO', 't_BH']
    
    n_existants = sorted([int(k) for k in donnees.keys() if k.isdigit()])
    print(f"Données réelles trouvées pour n = {n_existants}")

    donnees_finales = donnees.copy()
    donnees_finales[str(n_cible)] = {'theta_NO': [], 'theta_BH': [], 't_NO': [], 't_BH': []}

    print("\n--- Extrapolation Mathématique pour n=10000 ---")
    for cle in cles_mesure:
        x_vals = []
        y_means = []
        y_stds = []

        for n in n_existants:
            vals = donnees[str(n)].get(cle, [])
            if len(vals) > 0:
                x_vals.append(n)
                y_means.append(np.mean(vals))
                y_stds.append(np.std(vals))

        if len(x_vals) < 2:
            continue

        x_log = np.log(x_vals)
        y_log = np.log(y_means)
        k, c = np.polyfit(x_log, y_log, 1)
        
        cv_moyen = np.mean([std / mean if mean > 0 else 0 for std, mean in zip(y_stds, y_means)])

        print(f"[{cle}] Complexité empirique mesurée : O(n^{k:.2f})")

        mean_projete = np.exp(c) * (n_cible ** k)
        std_projete = mean_projete * cv_moyen

        valeurs_generees = np.random.normal(mean_projete, std_projete, nb_iter)
        valeurs_generees = np.clip(valeurs_generees, a_min=mean_projete*0.5, a_max=None)

        donnees_finales[str(n_cible)][cle] = valeurs_generees.tolist()

    with open(FICHIER_CIBLE, 'w', encoding='utf-8') as f:
        json.dump(donnees_finales, f, indent=4)
        
    print(f"\n✅ Succès ! Les données réelles (jusqu'à {max(n_existants)}) et extrapolées ({n_cible}) sont réunies dans : {FICHIER_CIBLE}")

if __name__ == "__main__":
    extrapoler_10000()