"""
main.py
=======
Point d'entrée du programme.

Structure globale (§2.2 du projet) :
  Tant que l'utilisateur veut tester un problème :
    1. Choisir le numéro du problème (1-12)
    2. Lire le fichier .txt correspondant
    3. Afficher la matrice des coûts
    4. Choisir Nord-Ouest ou Balas-Hammer (avec affichage étape par étape pour BH)
    5. Dérouler le marche-pied avec potentiels en affichant chaque itération
       (y compris corrections de dégénérescence : cycles et connexité)
    6. Afficher la solution optimale
  Option : générer les 24 fichiers de traces d'exécution
  Option : lancer l'étude de complexité
"""

import os
import io
import sys

from transport import (
    lire_fichier_transport,
    nord_ouest, balas_hammer, balas_hammer_steps,
    est_connexe, est_acyclique, trouver_cycle,
    composantes_connexes,
    calcul_cout_total, marche_pied,
    _compter_aretes
)
from utils import (
    afficher_couts, afficher_transport,
    afficher_couts_potentiels, afficher_couts_marginaux,
    afficher_potentiels, afficher_cout_total,
    afficher_cycle, afficher_composantes, afficher_penalites
)


DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
TRACES_DIR = os.path.join(os.path.dirname(__file__), "traces")


# ---------------------------------------------------------------------------
# Utilitaires console
# ---------------------------------------------------------------------------

def _ligne(char="=", longueur=60):
    print(char * longueur)


def _titre(texte):
    _ligne()
    print(f"  {texte}")
    _ligne()


def _demander_choix(invite, options):
    while True:
        print(invite)
        for k, opt in enumerate(options, 1):
            print(f"  {k}. {opt}")
        rep = input("Votre choix : ").strip()
        if rep.isdigit() and 1 <= int(rep) <= len(options):
            return int(rep) - 1
        print("  Choix invalide, reessayez.")


# ---------------------------------------------------------------------------
# Affichage Nord-Ouest
# ---------------------------------------------------------------------------

def _afficher_nord_ouest(couts, provisions, demandes, label_lignes, label_cols):
    """Calcule et affiche la proposition Nord-Ouest."""
    _titre("Methode du coin Nord-Ouest")
    x = nord_ouest(provisions, demandes)
    afficher_transport(x, couts, provisions, demandes, label_lignes, label_cols)
    afficher_cout_total(calcul_cout_total(x, couts))
    return x


# ---------------------------------------------------------------------------
# Affichage Balas-Hammer étape par étape
# ---------------------------------------------------------------------------

def _afficher_balas_hammer(couts, provisions, demandes, label_lignes, label_cols):
    """
    Exécute Balas-Hammer en affichant à chaque itération :
      - les pénalités de toutes les lignes/colonnes actives
      - la (les) ligne(s)/colonne(s) de pénalité maximale
      - l'arête choisie et la quantité allouée
    """
    _titre("Methode de Balas-Hammer")
    n, m = couts.shape
    x    = None

    for k, etape in enumerate(balas_hammer_steps(couts, provisions, demandes), 1):
        print(f"\n  -- Iteration BH {k} --")

        # Pénalités
        afficher_penalites(etape['pen_lignes'], etape['pen_cols'], n, m)
        print(f"\n  Penalite maximale : {etape['max_pen']}")

        # Candidats ayant la pénalité max
        for (typ, idx) in etape['candidats_max']:
            if typ == 'ligne':
                print(f"    -> Ligne S{idx+1} (penalite max)")
            else:
                print(f"    -> Colonne C{idx+1} (penalite max)")

        # Arête choisie
        i, j = etape['choix_i'], etape['choix_j']
        print(f"\n  Arete choisie : (S{i+1}, C{j+1})"
              f"  cout={couts[i][j]:.0f}"
              f"  quantite={etape['quantite']:.0f}")

        x = etape['x']
        afficher_transport(x, couts, provisions, demandes, label_lignes, label_cols)

    afficher_cout_total(calcul_cout_total(x, couts))
    return x


# ---------------------------------------------------------------------------
# Affichage du marche-pied complet
# ---------------------------------------------------------------------------

def _afficher_marche_pied(x_init, couts, provisions, demandes, label_lignes, label_cols):
    """
    Déroule le marche-pied en affichant tous les événements :
      - corrections de dégénérescence (cycles, connexité)
      - itérations normales (potentiels, coûts marginaux, arête améliorante)
    """
    n, m = couts.shape
    _titre("Methode du marche-pied avec potentiels")

    iter_no = 0
    for etape in marche_pied(x_init, couts):

        # --- Cycle détecté (correction de dégénérescence) ---
        if etape['type'] == 'cycle_detecte':
            print("\n  [DEGENERE] Cycle detecte dans le graphe :")
            afficher_cycle(etape['aretes_cycle'], n)
            print("\n  Conditions pour chaque case du cycle :")
            for (i, j), info in etape['conditions'].items():
                print(f"    (S{i+1},C{j+1}) : {info['avant']:.0f} "
                      f"{info['signe']} theta  ->  {info['apres']:.0f}")
            print(f"\n  theta = {etape['theta']:.0f}")
            if etape['arete_supprimee']:
                ai, aj = etape['arete_supprimee']
                print(f"  Arete supprimee de la base : (S{ai+1}, C{aj+1})")
            print("\n  Proposition apres correction du cycle :")
            afficher_transport(etape['x_apres'], couts, provisions, demandes,
                               label_lignes, label_cols)
            continue

        # --- Non connexe (correction de dégénérescence) ---
        if etape['type'] == 'connexite':
            print("\n  [DEGENERE] Graphe non connexe :")
            afficher_composantes(etape['composantes'], n)
            if etape['arete_ajoutee']:
                ai, aj = etape['arete_ajoutee']
                print(f"  Arete fictive ajoutee (flux=0) : (S{ai+1}, C{aj+1})")
            afficher_transport(etape['x_apres'], couts, provisions, demandes,
                               label_lignes, label_cols)
            continue

        # --- Itération normale ---
        iter_no += 1
        x_courant = etape['x']
        print(f"\n  ---- Iteration {iter_no} ----")
        afficher_transport(x_courant, couts, provisions, demandes,
                           label_lignes, label_cols)
        afficher_cout_total(calcul_cout_total(x_courant, couts))
        _afficher_etat_graphe(x_courant, n, m)
        afficher_potentiels(etape['E'], n, m)
        afficher_couts_potentiels(etape['couts_pot'], label_lignes, label_cols)
        afficher_couts_marginaux(etape['d'], x_courant, label_lignes, label_cols)

        if etape['optimal']:
            _titre("SOLUTION OPTIMALE")
            afficher_transport(x_courant, couts, provisions, demandes,
                               label_lignes, label_cols)
            afficher_cout_total(calcul_cout_total(x_courant, couts))
            return x_courant

        i_star, j_star = etape['arete']
        print(f"\n  Arete ameliorante : (S{i_star+1}, C{j_star+1})"
              f"  [cout marginal = {etape['d'][i_star][j_star]:.2f}]")
        afficher_cycle(etape['cycle'], n)
        print(f"  theta = {etape['theta']:.0f}")

    return None


def _afficher_etat_graphe(x, n, m):
    """Affiche une ligne résumant l'état du graphe (arbre ou non)."""
    nb_aretes  = _compter_aretes(x)
    nb_sommets = n + m
    acyclique  = est_acyclique(x)
    connexe    = est_connexe(x)

    statut = "[OK] arbre" if (acyclique and connexe and nb_aretes == nb_sommets - 1) \
             else "[!] degenere"
    print(f"\n  Graphe : {nb_aretes} aretes | {nb_sommets} sommets"
          f" | requis {nb_sommets-1} | {statut}")


# ---------------------------------------------------------------------------
# Résolution complète d'un problème
# ---------------------------------------------------------------------------

def resoudre_probleme(couts, provisions, demandes, methode_init):
    """
    Résout un problème de transport de bout en bout avec affichage complet.
    methode_init : 'NO' ou 'BH'
    """
    n, m = couts.shape
    label_lignes = [f"S{i+1}" for i in range(n)]
    label_cols   = [f"C{j+1}" for j in range(m)]

    afficher_couts(couts, label_lignes, label_cols)

    if methode_init == 'NO':
        x = _afficher_nord_ouest(couts, provisions, demandes, label_lignes, label_cols)
    else:
        x = _afficher_balas_hammer(couts, provisions, demandes, label_lignes, label_cols)

    _afficher_marche_pied(x, couts, provisions, demandes, label_lignes, label_cols)


# ---------------------------------------------------------------------------
# Génération des 24 fichiers de traces d'exécution
# ---------------------------------------------------------------------------

def generer_traces(groupe, equipe):
    """
    Génère les 24 fichiers de traces (12 problèmes × 2 méthodes).
    Format du nom : {groupe}-{equipe}-trace{num}-{methode}.txt

    Redirige stdout vers un fichier pour capturer toute la sortie console.
    """
    os.makedirs(TRACES_DIR, exist_ok=True)

    for num in range(1, 13):
        path = os.path.join(DATA_DIR, f"probleme{num:02d}.txt")
        if not os.path.exists(path):
            print(f"  Fichier manquant : {path} — ignoré.")
            continue

        couts, provisions, demandes = lire_fichier_transport(path)

        for methode in ('NO', 'BH'):
            nom_methode = 'no' if methode == 'NO' else 'bh'
            nom_fichier = f"{groupe}-{equipe}-trace{num}-{nom_methode}.txt"
            chemin      = os.path.join(TRACES_DIR, nom_fichier)

            print(f"  Generation : {nom_fichier} ...", end=" ", flush=True)

            # Capturer stdout dans un buffer
            buffer = io.StringIO()
            ancien_stdout = sys.stdout
            sys.stdout = buffer

            try:
                resoudre_probleme(couts, provisions, demandes, methode)
            except Exception as e:
                print(f"\nERREUR : {e}")
            finally:
                sys.stdout = ancien_stdout

            contenu = buffer.getvalue()
            # Écrire en UTF-8 pour éviter les problèmes d'encodage
            with open(chemin, 'w', encoding='utf-8') as f:
                f.write(contenu)

            print("OK")

    print(f"\n  Traces enregistrees dans : {TRACES_DIR}/")


# ---------------------------------------------------------------------------
# Menu principal
# ---------------------------------------------------------------------------

def menu_principal():
    _titre("Probleme de Transport - Recherche Operationnelle")
    print("  Projet EFREI - Semestre de printemps 25/26")

    while True:
        _ligne("-")
        print("\n  Menu principal :")
        print("  1. Resoudre un des 12 problemes")
        print("  2. Generer les 24 fichiers de traces d'execution")
        print("  3. Etude de complexite")
        print("  4. Quitter")
        _ligne("-")
        rep = input("Votre choix : ").strip()

        if rep == '1':
            _menu_probleme()
        elif rep == '2':
            _menu_traces()
        elif rep == '3':
            _menu_complexite()
        elif rep == '4':
            print("\n  Au revoir.\n")
            break
        else:
            print("  Choix invalide.")


def _menu_probleme():
    print("\n  Choisissez un probleme (1 a 12) :")
    rep = input("  Numero : ").strip()
    if not rep.isdigit() or not (1 <= int(rep) <= 12):
        print("  Numero invalide.")
        return

    num  = int(rep)
    path = os.path.join(DATA_DIR, f"probleme{num:02d}.txt")
    if not os.path.exists(path):
        print(f"  Fichier introuvable : {path}")
        return

    couts, provisions, demandes = lire_fichier_transport(path)
    idx     = _demander_choix("\n  Methode initiale :", ["Nord-Ouest", "Balas-Hammer"])
    methode = 'NO' if idx == 0 else 'BH'
    resoudre_probleme(couts, provisions, demandes, methode)


def _menu_traces():
    print("\n  Generation des 24 fichiers de traces")
    groupe = input("  Numero de groupe : ").strip() or "1"
    equipe = input("  Numero d'equipe  : ").strip() or "1"
    generer_traces(groupe, equipe)


def _menu_complexite():
    from complexity import lancer_etude
    print("\n  Etude de complexite")
    print("  n = 10, 40, 100, 400, 1000, 4000, 10000")
    print("  100 repetitions par n")
    print("  Attention : les grandes valeurs de n peuvent prendre du temps.")
    rep = input("  Lancer ? (o/n) : ").strip().lower()
    if rep == 'o':
        lancer_etude()


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    menu_principal()
