"""
generer_graphiques.py
=====================
Génère les six figures nécessaires au rapport LaTeX de complexité :

  - nuage_theta_NO.pdf  : nuage de points de theta_NO(n)
  - nuage_theta_BH.pdf  : nuage de points de theta_BH(n)
  - nuage_t_NO.pdf      : nuage de points de t_NO(n)
  - nuage_t_BH.pdf      : nuage de points de t_BH(n)
  - enveloppes.pdf      : enveloppes supérieures des six courbes
  - ratio.pdf           : rapport (theta_NO + t_NO) / (theta_BH + t_BH)

Les fichiers sont écrits dans le répertoire courant (celui du script).
Charger resultats_complets.json (données réelles + extrapolées pour n=10000).

Usage :
    python generer_graphiques.py
"""

import json
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

matplotlib.use("Agg")


COULEUR_NO    = "#1f77b4"   
COULEUR_BH    = "#d62728"  
COULEUR_TOTAL = "#2ca02c"   
ALPHA_NUAGE   = 0.35
TAILLE_POINT  = 4

FICHIER_DONNEES = "resultats_complets.json"

VALEURS_N_REELLES = [10, 40, 100, 400, 1000, 4000]
N_EXTRAPOLE = 10000


def charger_donnees(chemin_fichier):
    """
    Charge le fichier JSON de résultats et retourne un dict
    {n (int) : {'theta_NO': [...], 'theta_BH': [...], 't_NO': [...], 't_BH': [...]}}.
    """
    if not os.path.exists(chemin_fichier):
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin_fichier}\n"
            "Lancez d'abord complexity.py puis extrapolation.py."
        )
    with open(chemin_fichier, "r", encoding="utf-8") as f:
        brut = json.load(f)

    donnees = {}
    for cle, val in brut.items():
        if cle.isdigit():
            donnees[int(cle)] = val
    return donnees


def valeurs_maximales(donnees, valeurs_n, cle):
    """Retourne la liste des maxima pour une clé donnée, dans l'ordre de valeurs_n."""
    return [max(donnees[n][cle]) for n in valeurs_n]


def ajuster_puissance(valeurs_n, valeurs_y):
    """
    Ajustement log-log : y = c * n^k.
    Retourne (k, c, valeurs_ajustees) où valeurs_ajustees = c * n^k pour chaque n.
    """
    x_log = np.log(valeurs_n)
    y_log = np.log(valeurs_y)
    k, log_c = np.polyfit(x_log, y_log, 1)
    c = np.exp(log_c)
    valeurs_ajustees = [c * (n ** k) for n in valeurs_n]
    return k, c, valeurs_ajustees


def formater_axe_temps(ax):
    """Applique un formatage lisible sur l'axe Y (secondes)."""
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.4g"))


def sauvegarder(fig, nom_fichier):
    """Sauvegarde la figure en PDF et ferme proprement."""
    fig.savefig(nom_fichier, bbox_inches="tight")
    plt.close(fig)
    print(f"  Sauvegardé : {nom_fichier}")


def _tracer_nuage(donnees, valeurs_n, cle, titre, couleur, nom_fichier):
    """
    Trace le nuage de points pour une mesure donnée :
    100 valeurs par abscisse, enveloppe supérieure en trait plein.
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    maxima = []
    for n in valeurs_n:
        vals = donnees[n][cle]
        maxima.append(max(vals))
        ax.scatter(
            [n] * len(vals), vals,
            s=TAILLE_POINT, alpha=ALPHA_NUAGE, color=couleur, linewidths=0
        )

    ax.plot(valeurs_n, maxima, color=couleur, linewidth=1.5,
            marker="o", markersize=4, label="Enveloppe supérieure")

    k, _, _ = ajuster_puissance(valeurs_n[:-1], maxima[:-1])  # hors extrapolation
    ax.annotate(
        f"$O(n^{{{k:.2f}}})$",
        xy=(valeurs_n[-2], maxima[-2]),
        xytext=(8, 4), textcoords="offset points",
        fontsize=9, color=couleur
    )

    ax.set_title(titre, fontsize=10)
    ax.set_xlabel("$n$", fontsize=9)
    ax.set_ylabel("Temps (s)", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
    formater_axe_temps(ax)

    if N_EXTRAPOLE in donnees and N_EXTRAPOLE in valeurs_n:
        idx_ext = valeurs_n.index(N_EXTRAPOLE)
        ax.axvline(x=N_EXTRAPOLE, linestyle=":", linewidth=0.8,
                   color="gray", alpha=0.7)
        ax.annotate("extrap.", xy=(N_EXTRAPOLE, maxima[idx_ext]),
                    xytext=(-30, 6), textcoords="offset points",
                    fontsize=7, color="gray")

    sauvegarder(fig, nom_fichier)


def tracer_nuages(donnees):
    """Génère les quatre fichiers de nuages de points."""
    toutes_valeurs_n = sorted(donnees.keys())

    configs = [
        ("theta_NO", r"$\theta_{NO}$ — Nord-Ouest",       COULEUR_NO,  "nuage_theta_NO.pdf"),
        ("theta_BH", r"$\theta_{BH}$ — Balas-Hammer",     COULEUR_BH,  "nuage_theta_BH.pdf"),
        ("t_NO",     r"$t_{NO}$ — Marche-pied (départ NO)", COULEUR_NO, "nuage_t_NO.pdf"),
        ("t_BH",     r"$t_{BH}$ — Marche-pied (départ BH)", COULEUR_BH, "nuage_t_BH.pdf"),
    ]

    for cle, titre, couleur, nom_fichier in configs:
        _tracer_nuage(donnees, toutes_valeurs_n, cle, titre, couleur, nom_fichier)


def tracer_enveloppes(donnees):
    """
    Trace les six enveloppes supérieures sur un même graphe :
    theta_NO, theta_BH, t_NO, t_BH, (theta_NO + t_NO), (theta_BH + t_BH).
    """
    valeurs_n = sorted(donnees.keys())

    theta_NO_max = valeurs_maximales(donnees, valeurs_n, "theta_NO")
    theta_BH_max = valeurs_maximales(donnees, valeurs_n, "theta_BH")
    t_NO_max     = valeurs_maximales(donnees, valeurs_n, "t_NO")
    t_BH_max     = valeurs_maximales(donnees, valeurs_n, "t_BH")
    total_NO_max = [theta_NO_max[k] + t_NO_max[k] for k in range(len(valeurs_n))]
    total_BH_max = [theta_BH_max[k] + t_BH_max[k] for k in range(len(valeurs_n))]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    courbes = [
        (valeurs_n, theta_NO_max, COULEUR_NO,    "o",  "-",  r"$\theta_{NO}^{\max}$"),
        (valeurs_n, theta_BH_max, COULEUR_BH,    "s",  "-",  r"$\theta_{BH}^{\max}$"),
        (valeurs_n, t_NO_max,     COULEUR_NO,    "^",  "--", r"$t_{NO}^{\max}$"),
        (valeurs_n, t_BH_max,     COULEUR_BH,    "D",  "--", r"$t_{BH}^{\max}$"),
        (valeurs_n, total_NO_max, COULEUR_TOTAL, "x",  "-",  r"$(\theta_{NO}+t_{NO})^{\max}$"),
        (valeurs_n, total_BH_max, "#ff7f0e",     "+",  "-",  r"$(\theta_{BH}+t_{BH})^{\max}$"),
    ]

    for ns, ys, couleur, marqueur, style, label in courbes:
        ax.plot(ns, ys, color=couleur, marker=marqueur,
                linestyle=style, linewidth=1.4, markersize=5, label=label)

    if N_EXTRAPOLE in valeurs_n:
        ax.axvline(x=N_EXTRAPOLE, linestyle=":", linewidth=0.8,
                   color="gray", alpha=0.7)
        ax.text(N_EXTRAPOLE * 1.02, ax.get_ylim()[0] * 1.5,
                "extrap.", fontsize=7, color="gray", va="bottom")

    ax.set_title("Complexité dans le pire des cas — enveloppes supérieures", fontsize=10)
    ax.set_xlabel("$n$", fontsize=9)
    ax.set_ylabel("Temps max (s)", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
    formater_axe_temps(ax)

    sauvegarder(fig, "enveloppes.pdf")


def tracer_ratio(donnees):
    """
    Trace le rapport maximal (theta_NO + t_NO) / (theta_BH + t_BH) en fonction de n.
    Une ligne horizontale en y=1 sert de référence.
    """
    valeurs_n = sorted(donnees.keys())

    theta_NO_max = valeurs_maximales(donnees, valeurs_n, "theta_NO")
    theta_BH_max = valeurs_maximales(donnees, valeurs_n, "theta_BH")
    t_NO_max     = valeurs_maximales(donnees, valeurs_n, "t_NO")
    t_BH_max     = valeurs_maximales(donnees, valeurs_n, "t_BH")

    ratio_max = [
        (theta_NO_max[k] + t_NO_max[k]) / (theta_BH_max[k] + t_BH_max[k])
        if (theta_BH_max[k] + t_BH_max[k]) > 0 else 0
        for k in range(len(valeurs_n))
    ]

    fig, ax = plt.subplots(figsize=(6, 3.8))

    ax.plot(valeurs_n, ratio_max, color=COULEUR_NO, marker="o",
            linewidth=1.5, markersize=5, label="Rapport max")
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1.0, label="Ratio = 1")

    for k in range(len(ratio_max) - 1):
        if ratio_max[k] >= 1.0 > ratio_max[k + 1]:
            x_crois = valeurs_n[k]
            ax.annotate(
                f"Croisement\n$n \\approx {x_crois}$",
                xy=(x_crois, 1.0),
                xytext=(10, 12), textcoords="offset points",
                fontsize=8, color="gray",
                arrowprops=dict(arrowstyle="->", color="gray", lw=0.8)
            )
            break

    if N_EXTRAPOLE in valeurs_n:
        ax.axvline(x=N_EXTRAPOLE, linestyle=":", linewidth=0.8,
                   color="gray", alpha=0.7)
        ax.text(N_EXTRAPOLE * 1.02, min(ratio_max) * 1.05,
                "extrap.", fontsize=7, color="gray", va="bottom")

    ax.set_title(
        r"Rapport $\frac{(\theta_{NO}+t_{NO})^{\max}}{(\theta_{BH}+t_{BH})^{\max}}$",
        fontsize=10
    )
    ax.set_xlabel("$n$", fontsize=9)
    ax.set_ylabel("Rapport", fontsize=9)
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)

    sauvegarder(fig, "ratio.pdf")


def generer_tous_les_graphiques(chemin_fichier=FICHIER_DONNEES):
    """
    Fonction principale : charge les données et génère les six fichiers PDF.
    """
    print(f"Chargement de {chemin_fichier} ...")
    donnees = charger_donnees(chemin_fichier)

    valeurs_n_trouvees = sorted(donnees.keys())
    print(f"Valeurs de n disponibles : {valeurs_n_trouvees}")

    print("\nGénération des nuages de points ...")
    tracer_nuages(donnees)

    print("\nGénération de l'enveloppe supérieure ...")
    tracer_enveloppes(donnees)

    print("\nGénération du graphique de rapport ...")
    tracer_ratio(donnees)

    print("\nTerminé. Placez les fichiers PDF générés dans le même dossier que rapport_RO.tex.")


if __name__ == "__main__":
    generer_tous_les_graphiques()
