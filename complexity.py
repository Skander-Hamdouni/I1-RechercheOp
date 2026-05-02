"""
complexity.py
=============
Analyse de la complexité dans le pire des cas des algorithmes de transport.

Fonctions :
  - generer_probleme_aleatoire(n) : génère un problème de taille n×n selon
    la méthode du projet (§3.3.1)
  - mesurer_temps(n, nb_repetitions) : mesure θ_NO, θ_BH, t_NO, t_BH
  - lancer_etude() : exécute l'étude complète et trace les graphiques

Valeurs de n testées (§3.3.3) : 10, 40, 100, 400, 1000, 4000, 10000
(les grandes valeurs peuvent être longues selon la machine)
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import json
import os

from transport import (
    nord_ouest, balas_hammer, marche_pied, marche_pied_benchmark
)

# ---------------------------------------------------------------------------
# Génération aléatoire d'un problème de transport équilibré
# ---------------------------------------------------------------------------

def generer_probleme_aleatoire(n):
    """
    Génère un problème de transport équilibré de taille n×n.

    Méthode du projet (§3.3.1) :
      1. Coûts a_ij : entiers aléatoires dans [1, 100]
      2. Matrice temp_ij : entiers aléatoires dans [1, 100]
         P_i = Σ_j temp_ij  (somme par ligne)
         C_j = Σ_i temp_ij  (somme par colonne)
      → équilibre garanti : Σ P_i = Σ C_j = Σ_ij temp_ij

    Retourne : (couts, provisions, demandes)
    """
    couts = np.random.randint(1, 101, size=(n, n)).astype(float)
    temp  = np.random.randint(1, 101, size=(n, n)).astype(float)

    provisions = temp.sum(axis=1)   # P_i = somme ligne i
    demandes   = temp.sum(axis=0)   # C_j = somme colonne j

    return couts, provisions, demandes


# ---------------------------------------------------------------------------
# Mesure des temps d'exécution
# ---------------------------------------------------------------------------

def _executer_marche_pied(x, couts, isBenchmark=False):
    """Exécute le marche-pied jusqu'à l'optimum sans affichage."""
    if not isBenchmark:
        for _ in marche_pied(x.copy(), couts):
            pass
    else:
        marche_pied_benchmark(x, couts)


def mesurer_temps(n, nb_repetitions=100, fichier_sauvegarde="resultats_complexite.json"):
    """
    Pour une taille n donnée, mesure sur nb_repetitions problèmes aléatoires :
      θ_NO : temps de Nord-Ouest
      θ_BH : temps de Balas-Hammer
      t_NO : temps du marche-pied depuis Nord-Ouest
      t_BH : temps du marche-pied depuis Balas-Hammer

    Retourne un dict avec listes de longueur nb_repetitions.
    """
    donnees = {}
    resultats = {
        'theta_NO': [],
        'theta_BH': [],
        't_NO': [],
        't_BH': [],
    }

    if os.path.exists(fichier_sauvegarde):
        with open(fichier_sauvegarde, 'r', encoding='utf-8') as f:
            donnees = json.load(f)
            if str(n) in donnees:
                resultats = donnees[str(n)]

    deja_faits = len(resultats['theta_NO'])
    a_faire = nb_repetitions - deja_faits

    if a_faire <= 0:
        print(f"Déjà complété pour n = {n} ({deja_faits}/{nb_repetitions} itérations).")
        return resultats
    
    print(f" Reprise pour n = {n} : {deja_faits}/{nb_repetitions} déjà faits. Reste {a_faire}.")

    for i in range(a_faire):
        iteration_actuelle = deja_faits + i + 1
        couts, provisions, demandes = generer_probleme_aleatoire(n)

        # --- Nord-Ouest ---
        t0 = time.perf_counter()
        x_no = nord_ouest(provisions, demandes)
        resultats['theta_NO'].append(time.perf_counter() - t0)

        # --- Balas-Hammer ---
        t0 = time.perf_counter()
        x_bh = balas_hammer(couts, provisions, demandes)
        resultats['theta_BH'].append(time.perf_counter() - t0)

        # --- Marche-pied depuis Nord-Ouest ---
        t0 = time.perf_counter()
        _executer_marche_pied(x_no, couts, isBenchmark=True)
        resultats['t_NO'].append(time.perf_counter() - t0)

        # --- Marche-pied depuis Balas-Hammer ---
        t0 = time.perf_counter()
        _executer_marche_pied(x_bh, couts, isBenchmark=True)
        resultats['t_BH'].append(time.perf_counter() - t0)

        if iteration_actuelle % 10 == 0 or iteration_actuelle == nb_repetitions:
            donnees[str(n)] = resultats
            with open(fichier_sauvegarde, 'w', encoding='utf-8') as f:
                json.dump(donnees, f, indent=4)
            
            print(f"   [n={n}] Avancement : {iteration_actuelle}/{nb_repetitions} sauvegardé.")

    return resultats


# ---------------------------------------------------------------------------
# Étude complète de la complexité
# ---------------------------------------------------------------------------

def lancer_etude(valeurs_n=None, nb_repetitions=100):
    """
    Exécute l'étude de complexité complète :
    1. Mesure les temps pour chaque n
    2. Trace les nuages de points (§3.3.3)
    3. Trace les enveloppes supérieures (§3.3.4)
    4. Trace le rapport (θ_NO + t_NO) / (θ_BH + t_BH) (§3.3.5)

    Les graphiques sont affichés (sans customisation, matplotlib par défaut).
    """
    try:
        import psutil
        p = psutil.Process(os.getpid())
        p.cpu_affinity([2])
        print("Le programme est verrouillé sur le coeur 2")
    except ImportError:
        print("psutil non installé. Affinité CPU par défaut")
    except AttributeError:
        print("cpu_affinity n'est pas supporté. Affinité CPU par défaut")

    if valeurs_n is None:
        valeurs_n = [10, 40, 100, 400, 1000, 4000, 10000]

    fichier_sauvegarde = "resultats_complexite.json"

    resultats = {}
    for n in valeurs_n:
        print(f"  Mesure pour n = {n} ...")
        resultats[n] = mesurer_temps(n, nb_repetitions, fichier_sauvegarde)

    # Préparer les données
    theta_NO_max = [max(resultats[n]['theta_NO']) for n in valeurs_n]
    theta_BH_max = [max(resultats[n]['theta_BH']) for n in valeurs_n]
    t_NO_max     = [max(resultats[n]['t_NO'])     for n in valeurs_n]
    t_BH_max     = [max(resultats[n]['t_BH'])     for n in valeurs_n]
    total_NO_max = [theta_NO_max[k] + t_NO_max[k] for k in range(len(valeurs_n))]
    total_BH_max = [theta_BH_max[k] + t_BH_max[k] for k in range(len(valeurs_n))]
    ratio_max    = [total_NO_max[k] / total_BH_max[k] if total_BH_max[k] > 0 else 0
                    for k in range(len(valeurs_n))]

    # -----------------------------------------------------------------------
    # Figure 1 : Nuages de points θ_NO et θ_BH
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Temps d'exécution - Nuages de points (100 répétitions par n)")

    noms   = ['theta_NO', 'theta_BH', 't_NO', 't_BH']
    titres = ['θ_NO (Nord-Ouest)', 'θ_BH (Balas-Hammer)',
              't_NO (Marche-pied / NO)', 't_BH (Marche-pied / BH)']

    for ax, nom, titre in zip(axes.flat, noms, titres):
        for k, n in enumerate(valeurs_n):
            vals = resultats[n][nom]
            ax.scatter([n] * len(vals), vals, s=2, alpha=0.4)
        ax.set_title(titre)
        ax.set_xlabel("n")
        ax.set_ylabel("Temps (s)")

    plt.tight_layout()
    plt.show()

    # -----------------------------------------------------------------------
    # Figure 2 : Enveloppes supérieures
    # -----------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.set_title("Complexité dans le pire des cas (enveloppes supérieures)")
    ax2.plot(valeurs_n, theta_NO_max, marker='o', label='θ_NO max')
    ax2.plot(valeurs_n, theta_BH_max, marker='s', label='θ_BH max')
    ax2.plot(valeurs_n, t_NO_max,     marker='^', label='t_NO max')
    ax2.plot(valeurs_n, t_BH_max,     marker='D', label='t_BH max')
    ax2.plot(valeurs_n, total_NO_max, marker='x', linestyle='--', label='(θ+t)_NO max')
    ax2.plot(valeurs_n, total_BH_max, marker='+', linestyle='--', label='(θ+t)_BH max')
    ax2.set_xlabel("n")
    ax2.set_ylabel("Temps max (s)")
    ax2.legend()
    plt.tight_layout()
    plt.show()

    # -----------------------------------------------------------------------
    # Figure 3 : Rapport (θ_NO + t_NO) / (θ_BH + t_BH)
    # -----------------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.set_title("Rapport (θ_NO + t_NO) / (θ_BH + t_BH)")
    ax3.plot(valeurs_n, ratio_max, marker='o')
    ax3.axhline(y=1, color='r', linestyle='--', label='ratio = 1')
    ax3.set_xlabel("n")
    ax3.set_ylabel("Rapport max")
    ax3.legend()
    plt.tight_layout()
    plt.show()

    # Afficher un résumé textuel
    print("\n  Résumé de la complexité dans le pire des cas :")
    print(f"  {'n':>6} | {'θ_NO':>10} | {'θ_BH':>10} | {'t_NO':>10} | {'t_BH':>10} | {'ratio':>8}")
    print("  " + "-" * 62)
    for k, n in enumerate(valeurs_n):
        print(f"  {n:>6} | {theta_NO_max[k]:>10.5f} | {theta_BH_max[k]:>10.5f} | "
              f"{t_NO_max[k]:>10.5f} | {t_BH_max[k]:>10.5f} | {ratio_max[k]:>8.3f}")
