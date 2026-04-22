"""
utils.py
========
Fonctions d'affichage soigné pour :
  - Matrice des coûts
  - Proposition de transport (matrice x)
  - Table des coûts potentiels
  - Table des coûts marginaux
  - Potentiels par sommet

Toutes les colonnes sont alignées avec une largeur fixe.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Constantes d'affichage
# ---------------------------------------------------------------------------

COL_WIDTH = 8   # Largeur de chaque cellule


def _entete_colonnes(m, label="C"):
    """Génère la ligne d'en-tête des colonnes : C1, C2, ..., Cm."""
    return [f"{label}{j+1}" for j in range(m)]


def _formater_val(v, decimales=1):
    """Formate un nombre : entier si possible, sinon avec décimales."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "?"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.{decimales}f}"


def _ligne_separateur(nb_cols, largeur=COL_WIDTH):
    return "+" + (("-" * largeur + "+") * nb_cols)


def _cellule(texte, largeur=COL_WIDTH):
    return f" {str(texte).center(largeur - 2)} "


# ---------------------------------------------------------------------------
# Affichage : matrice des coûts
# ---------------------------------------------------------------------------

def afficher_couts(couts, label_lignes=None, label_cols=None):
    """
    Affiche la matrice des coûts unitaires de transport.

    Exemple :
        ┌─────────┬────┬────┬────┐
        │         │ C1 │ C2 │ C3 │
        ├─────────┼────┼────┼────┤
        │   S1    │ 30 │ 20 │ 20 │
        │   S2    │ 10 │ 50 │ 20 │
        └─────────┴────┴────┴────┘
    """
    n, m = couts.shape
    if label_lignes is None:
        label_lignes = [f"S{i+1}" for i in range(n)]
    if label_cols is None:
        label_cols = _entete_colonnes(m)

    W  = COL_WIDTH
    W0 = W + 2   # largeur de la colonne des étiquettes lignes

    sep    = "+" + "-" * W0 + "+" + (("-" * W + "+") * m)
    entete = "|" + " " * W0 + "|" + "".join(f"{_cellule(c, W)}|" for c in label_cols)

    print("\n  Matrice des coûts :")
    print(sep)
    print(entete)
    print(sep)
    for i in range(n):
        row = f"|{_cellule(label_lignes[i], W0)}|"
        for j in range(m):
            row += f"{_cellule(_formater_val(couts[i][j]), W)}|"
        print(row)
    print(sep)


# ---------------------------------------------------------------------------
# Affichage : proposition de transport
# ---------------------------------------------------------------------------

def afficher_transport(x, couts, provisions, demandes, label_lignes=None, label_cols=None):
    """
    Affiche la matrice de transport avec coûts unitaires (petits) + flux (grands).

    Pour chaque cellule on affiche : coût unitaire / flux alloué
    Exemple (deux lignes par case comme dans le cours) :
        | c_ij |
        | x_ij |
    """
    n, m = x.shape
    if label_lignes is None:
        label_lignes = [f"S{i+1}" for i in range(n)]
    if label_cols is None:
        label_cols = _entete_colonnes(m)

    W  = COL_WIDTH
    W0 = W + 2

    sep    = "+" + "-" * W0 + "+" + (("-" * W + "+") * (m + 1))
    entete = ("|" + " " * W0 + "|"
              + "".join(f"{_cellule(c, W)}|" for c in label_cols)
              + f"{_cellule('Prov', W)}|")

    print("\n  Proposition de transport :")
    print(sep)
    print(entete)
    print(sep)

    for i in range(n):
        # Ligne 1 : coûts unitaires (petits)
        row1 = f"|{_cellule('', W0)}|"
        for j in range(m):
            row1 += f"{_cellule('c=' + _formater_val(couts[i][j]), W)}|"
        row1 += f"{_cellule('', W)}|"
        # Ligne 2 : flux + provision
        row2 = f"|{_cellule(label_lignes[i], W0)}|"
        for j in range(m):
            row2 += f"{_cellule(_formater_val(x[i][j]), W)}|"
        row2 += f"{_cellule(_formater_val(provisions[i]), W)}|"
        print(row1)
        print(row2)
        print(sep)

    # Ligne des commandes
    row_cmd = f"|{'Commande'.center(W0)}|"
    for j in range(m):
        row_cmd += f"{_cellule(_formater_val(demandes[j]), W)}|"
    row_cmd += f"{_cellule(_formater_val(np.sum(provisions)), W)}|"
    print(row_cmd)
    print(sep)


# ---------------------------------------------------------------------------
# Affichage : table des coûts potentiels
# ---------------------------------------------------------------------------

def afficher_couts_potentiels(couts_pot, label_lignes=None, label_cols=None):
    """
    Affiche la table des coûts potentiels E(i) - E(j) pour chaque (i,j).
    """
    n, m = couts_pot.shape
    if label_lignes is None:
        label_lignes = [f"S{i+1}" for i in range(n)]
    if label_cols is None:
        label_cols = _entete_colonnes(m)

    W  = COL_WIDTH
    W0 = W + 2

    sep    = "+" + "-" * W0 + "+" + (("-" * W + "+") * m)
    entete = "|" + " " * W0 + "|" + "".join(f"{_cellule(c, W)}|" for c in label_cols)

    print("\n  Table des coûts potentiels :")
    print(sep)
    print(entete)
    print(sep)
    for i in range(n):
        row = f"|{_cellule(label_lignes[i], W0)}|"
        for j in range(m):
            row += f"{_cellule(_formater_val(couts_pot[i][j]), W)}|"
        print(row)
    print(sep)


# ---------------------------------------------------------------------------
# Affichage : table des coûts marginaux
# ---------------------------------------------------------------------------

def afficher_couts_marginaux(d, x, label_lignes=None, label_cols=None):
    """
    Affiche la table des coûts marginaux.
    Les arêtes basiques (x != 0) affichent 0.
    Les coûts négatifs sont signalés avec (*).
    """
    n, m = d.shape
    if label_lignes is None:
        label_lignes = [f"S{i+1}" for i in range(n)]
    if label_cols is None:
        label_cols = _entete_colonnes(m)

    W  = COL_WIDTH
    W0 = W + 2

    sep    = "+" + "-" * W0 + "+" + (("-" * W + "+") * m)
    entete = "|" + " " * W0 + "|" + "".join(f"{_cellule(c, W)}|" for c in label_cols)

    print("\n  Table des coûts marginaux :")
    print(sep)
    print(entete)
    print(sep)
    for i in range(n):
        row = f"|{_cellule(label_lignes[i], W0)}|"
        for j in range(m):
            if x[i][j] != 0:
                val = "  0  "
            else:
                v   = d[i][j]
                txt = _formater_val(v)
                if v < -1e-9:
                    txt = txt + "*"
                val = txt
            row += f"{_cellule(val, W)}|"
        print(row)
    print(sep)


# ---------------------------------------------------------------------------
# Affichage : potentiels par sommet
# ---------------------------------------------------------------------------

def afficher_potentiels(E, n, m):
    """
    Affiche les potentiels E(Si) et E(Cj) sous forme de liste.
    """
    print("\n  Potentiels :")
    for i in range(n):
        print(f"    E(S{i+1}) = {_formater_val(E[i])}")
    for j in range(m):
        print(f"    E(C{j+1}) = {_formater_val(E[n+j])}")


# ---------------------------------------------------------------------------
# Affichage : coût total
# ---------------------------------------------------------------------------

def afficher_cout_total(cout):
    print(f"\n  Coût total de transport : {_formater_val(cout, 2)}")


# ---------------------------------------------------------------------------
# Affichage : pénalités Balas-Hammer
# ---------------------------------------------------------------------------

def afficher_penalites(pen_lignes, pen_cols, n, m):
    """Affiche les pénalités calculées lors de Balas-Hammer."""
    print("\n  Pénalités :")
    for i in range(n):
        if i in pen_lignes:
            print(f"    Ligne S{i+1} : {_formater_val(pen_lignes[i])}")
    for j in range(m):
        if j in pen_cols:
            print(f"    Col  C{j+1} : {_formater_val(pen_cols[j])}")


# ---------------------------------------------------------------------------
# Affichage : cycle
# ---------------------------------------------------------------------------

def afficher_cycle(cycle, n):
    """
    Affiche le cycle du marche-pied avec les signes + et -.
    cycle : liste de (i, j, signe)
    """
    if cycle is None:
        print("  Aucun cycle détecté.")
        return
    print("\n  Cycle du marche-pied :")
    parties = []
    for (i, j, signe) in cycle:
        parties.append(f"  {signe}(S{i+1},C{j+1})")
    print(" -> ".join(parties))


# ---------------------------------------------------------------------------
# Affichage : composantes connexes
# ---------------------------------------------------------------------------

def afficher_composantes(composantes, n):
    """Affiche les sous-graphes connexes détectés."""
    print(f"\n  Graphe non connexe : {len(composantes)} composante(s) :")
    for k, comp in enumerate(composantes):
        noms = []
        for v in comp:
            noms.append(f"S{v+1}" if v < n else f"C{v-n+1}")
        print(f"    Composante {k+1} : {', '.join(noms)}")
