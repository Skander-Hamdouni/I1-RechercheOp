#!/usr/bin/env python3
"""
test_complet.py
===============
Tests complets du projet de transport - Validation avant soumission.

Exécution : python test_complet.py
"""

import os
import sys
import numpy as np
from datetime import datetime

# Imports du projet
try:
    from transport import (
        lire_fichier_transport,
        nord_ouest, balas_hammer, est_acyclique, est_connexe,
        calcul_cout_total, calcul_potentiels, calcul_couts_marginaux,
        trouver_cycle, maximiser_sur_cycle, marche_pied
    )
    from utils import afficher_couts, afficher_transport, afficher_cout_total
    print("✓ Tous les imports réussis")
except ImportError as e:
    print(f"✗ Erreur d'import : {e}")
    sys.exit(1)


def test_lecture_fichiers():
    """Test 1 : Lecture des fichiers de données."""
    print("\n" + "="*60)
    print("TEST 1 : LECTURE DES FICHIERS DE DONNÉES")
    print("="*60)
    
    data_dir = 'data'
    
    if not os.path.exists(data_dir):
        print(f"✗ Répertoire {data_dir} introuvable")
        return False
    
    fichiers = sorted([f for f in os.listdir(data_dir) if f.endswith('.txt')])
    
    if len(fichiers) != 12:
        print(f"✗ {len(fichiers)} fichiers trouvés (12 attendus)")
        return False
    
    print(f"✓ {len(fichiers)} fichiers données trouvés")
    
    # Tester la lecture de 3 problèmes
    for i in [1, 6, 12]:
        try:
            path = os.path.join(data_dir, f'probleme{i:02d}.txt')
            couts, provisions, demandes = lire_fichier_transport(path)
            
            # Vérifier l'équilibre
            somme_prov = provisions.sum()
            somme_dem = demandes.sum()
            
            if abs(somme_prov - somme_dem) > 1e-6:
                print(f"  ✗ Problème {i} : non équilibré ({somme_prov} ≠ {somme_dem})")
                return False
            
            print(f"  ✓ Problème {i:2d} : {couts.shape[0]:2d}×{couts.shape[1]:2d} | "
                  f"ΣP={int(somme_prov)} | ΣD={int(somme_dem)}")
        except Exception as e:
            print(f"  ✗ Problème {i} : {e}")
            return False
    
    return True


def test_nord_ouest():
    """Test 2 : Algorithme Nord-Ouest."""
    print("\n" + "="*60)
    print("TEST 2 : ALGORITHME NORD-OUEST")
    print("="*60)
    
    try:
        couts, prov, dem = lire_fichier_transport('data/probleme01.txt')
        x = nord_ouest(prov, dem)
        
        # Vérifier les contraintes
        for i in range(len(prov)):
            somme_ligne = x[i].sum()
            if abs(somme_ligne - prov[i]) > 1e-6:
                print(f"  ✗ Provision ligne {i} non respectée")
                return False
        
        for j in range(len(dem)):
            somme_col = x[:, j].sum()
            if abs(somme_col - dem[j]) > 1e-6:
                print(f"  ✗ Demande colonne {j} non respectée")
                return False
        
        cout = calcul_cout_total(x, couts)
        print(f"✓ Nord-Ouest exécuté")
        print(f"  Proposition : {x.astype(int)}")
        print(f"  Coût total : {cout:.0f}")
        return True
    except Exception as e:
        print(f"✗ Erreur : {e}")
        return False


def test_balas_hammer():
    """Test 3 : Algorithme Balas-Hammer."""
    print("\n" + "="*60)
    print("TEST 3 : ALGORITHME BALAS-HAMMER")
    print("="*60)
    
    try:
        couts, prov, dem = lire_fichier_transport('data/probleme03.txt')
        x = balas_hammer(couts, prov, dem)
        
        # Vérifier les contraintes
        for i in range(len(prov)):
            somme_ligne = x[i].sum()
            if abs(somme_ligne - prov[i]) > 1e-6:
                print(f"  ✗ Provision ligne {i} non respectée")
                return False
        
        cout = calcul_cout_total(x, couts)
        print(f"✓ Balas-Hammer exécuté")
        print(f"  Coût total : {cout:.0f}")
        
        # Comparer avec Nord-Ouest
        x_no = nord_ouest(prov, dem)
        cout_no = calcul_cout_total(x_no, couts)
        
        comparaison = "mieux" if cout < cout_no else "moins bien"
        print(f"  Nord-Ouest : {cout_no:.0f}")
        print(f"  Balas-Hammer : {cout:.0f} ({comparaison})")
        return True
    except Exception as e:
        print(f"✗ Erreur : {e}")
        return False


def test_graphe_operations():
    """Test 4 : Opérations sur le graphe (acyclicité, connexité)."""
    print("\n" + "="*60)
    print("TEST 4 : OPÉRATIONS SUR LE GRAPHE")
    print("="*60)
    
    try:
        couts, prov, dem = lire_fichier_transport('data/probleme02.txt')
        x = nord_ouest(prov, dem)
        
        acyclique = est_acyclique(x)
        connexe = est_connexe(x)
        
        print(f"✓ État du graphe initial (Nord-Ouest) :")
        print(f"  Acyclique : {acyclique}")
        print(f"  Connexe : {connexe}")
        
        n, m = x.shape
        nb_aretes = np.count_nonzero(x)
        nb_sommets = n + m
        nb_requis = nb_sommets - 1
        
        print(f"  Arêtes : {nb_aretes} (requis pour arbre : {nb_requis})")
        
        return True
    except Exception as e:
        print(f"✗ Erreur : {e}")
        return False


def test_potentiels_marginaux():
    """Test 5 : Calcul des potentiels et coûts marginaux."""
    print("\n" + "="*60)
    print("TEST 5 : POTENTIELS ET COÛTS MARGINAUX")
    print("="*60)
    
    try:
        couts, prov, dem = lire_fichier_transport('data/probleme04.txt')
        x = nord_ouest(prov, dem)
        
        E = calcul_potentiels(x, couts)
        d = calcul_couts_marginaux(x, couts, E)
        
        print(f"✓ Potentiels calculés : {E}")
        print(f"✓ Coûts marginaux calculés")
        
        # Vérifier optimalité
        min_marginal = d[x == 0].min() if np.any(x == 0) else 0
        optimal = min_marginal >= -1e-9
        print(f"  Marginal min (non-basique) : {min_marginal:.2f}")
        print(f"  Optimal ? {optimal}")
        return True
    except Exception as e:
        print(f"✗ Erreur : {e}")
        return False


def test_marche_pied():
    """Test 6 : Marche-pied jusqu'à l'optimalité."""
    print("\n" + "="*60)
    print("TEST 6 : MARCHE-PIED AVEC POTENTIELS")
    print("="*60)
    
    try:
        couts, prov, dem = lire_fichier_transport('data/probleme05.txt')
        x_init = nord_ouest(prov, dem)
        cout_init = calcul_cout_total(x_init, couts)
        
        iterations = 0
        x_final = None
        
        for etape in marche_pied(x_init, couts):
            iterations += 1
            if etape['type'] == 'iteration' and etape.get('optimal'):
                x_final = etape['x']
                break
        
        if x_final is not None:
            cout_final = calcul_cout_total(x_final, couts)
            print(f"✓ Marche-pied convergé en {iterations} étapes")
            print(f"  Coût initial (Nord-Ouest) : {cout_init:.0f}")
            print(f"  Coût final (optimal) : {cout_final:.0f}")
            print(f"  Amélioration : {cout_init - cout_final:.0f}")
            return True
        else:
            print(f"✗ Marche-pied n'a pas trouvé optimal après {iterations} itérations")
            return False
    except Exception as e:
        print(f"✗ Erreur : {e}")
        import traceback
        traceback.print_exc()
        return False


def test_traces_directory():
    """Test 7 : Vérifier le répertoire des traces."""
    print("\n" + "="*60)
    print("TEST 7 : RÉPERTOIRE DES TRACES D'EXÉCUTION")
    print("="*60)
    
    trace_dir = 'traces'
    
    if not os.path.exists(trace_dir):
        print(f"✓ Répertoire {trace_dir} n'existe pas (créé à la génération)")
        return True
    
    fichiers = sorted([f for f in os.listdir(trace_dir) if f.endswith('.txt')])
    
    if len(fichiers) == 0:
        print(f"⚠ Aucune trace présente (à générer via main.py menu option 2)")
        return True
    
    print(f"✓ {len(fichiers)} fichiers traces trouvés :")
    
    for i, f in enumerate(fichiers[:5]):
        print(f"  - {f}")
    
    if len(fichiers) > 5:
        print(f"  ... et {len(fichiers) - 5} autres")
    
    return True


def run_all_tests():
    """Exécute tous les tests."""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  TESTS COMPLETS DU PROJET DE TRANSPORT".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nDate : {timestamp}")
    
    tests = [
        ("Lecture fichiers", test_lecture_fichiers),
        ("Nord-Ouest", test_nord_ouest),
        ("Balas-Hammer", test_balas_hammer),
        ("Graphe (BFS)", test_graphe_operations),
        ("Potentiels/Marginaux", test_potentiels_marginaux),
        ("Marche-pied", test_marche_pied),
        ("Traces", test_traces_directory),
    ]
    
    resultats = []
    for nom, test_func in tests:
        try:
            resultat = test_func()
            resultats.append((nom, resultat))
        except Exception as e:
            print(f"\n✗ Erreur non gérée dans {nom} : {e}")
            resultats.append((nom, False))
    
    print("\n" + "="*60)
    print("RÉSUMÉ DES RÉSULTATS")
    print("="*60)
    
    for nom, resultat in resultats:
        status = "✓ PASS" if resultat else "✗ FAIL"
        print(f"{status} : {nom}")
    
    passes = sum(1 for _, r in resultats if r)
    total = len(resultats)
    
    print("\n" + "-"*60)
    print(f"RÉSULTAT : {passes}/{total} tests réussis")
    print("-"*60)
    
    if passes == total:
        print("\n✓✓✓ TOUS LES TESTS RÉUSSIS ✓✓✓")
        print("\nLe projet est prêt pour la soumission.")
        return True
    else:
        print(f"\n✗ {total - passes} test(s) échoué(s)")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
