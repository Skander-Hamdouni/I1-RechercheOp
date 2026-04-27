"""
transport.py
============
Contient toutes les fonctions de résolution du problème de transport :
  - Lecture de fichier
  - Nord-Ouest
  - Balas-Hammer
  - Gestion du graphe (connexité BFS, détection de cycle BFS, correction)
  - Calcul des potentiels
  - Calcul des coûts marginaux
  - Méthode du marche-pied avec potentiels
  - Calcul du coût total

Notations du cours :
  - E(i) : potentiel d'une source Si  (équivalent u_i)
  - E(j) : potentiel d'une cible  Tj  (équivalent v_j)
  - c(s,t) = E(s) - E(t) pour chaque arête basique
  - d(s,t) = c(s,t) - (E(s) - E(t)) : coût marginal
"""

import numpy as np
from collections import deque


# ---------------------------------------------------------------------------
# 1. LECTURE DU FICHIER
# ---------------------------------------------------------------------------

def lire_fichier_transport(path):
    """
    Lit un fichier .txt au format :
        n m
        a11 a12 ... a1m  P1
        ...
        an1 an2 ... anm  Pn
        C1  C2  ... Cm

    Retourne : (couts, provisions, demandes)
      - couts      : numpy array (n, m) des coûts unitaires
      - provisions : numpy array (n,)   des offres
      - demandes   : numpy array (m,)   des commandes

    Pseudo-code :
        lire n, m
        pour i de 0 à n-1 :
            lire les m coûts + la provision Pi
        lire les m commandes
    """
    with open(path, 'r') as f:
        lignes = [l.strip() for l in f if l.strip()]

    tokens = lignes[0].split()
    n, m = int(tokens[0]), int(tokens[1])

    couts      = np.zeros((n, m), dtype=float)
    provisions = np.zeros(n, dtype=float)

    for i in range(n):
        vals = lignes[1 + i].split()
        for j in range(m):
            couts[i][j] = float(vals[j])
        provisions[i] = float(vals[m])

    demandes = np.array([float(v) for v in lignes[1 + n].split()], dtype=float)

    return couts, provisions, demandes


# ---------------------------------------------------------------------------
# 2. MÉTHODE DU COIN NORD-OUEST
# ---------------------------------------------------------------------------

def nord_ouest(provisions, demandes):
    """
    Construit une proposition initiale en remplissant depuis le coin Nord-Ouest.

    Pseudo-code :
        i ← 0, j ← 0
        tant que i < n et j < m :
            q ← min(prov[i], dem[j])
            x[i][j] ← q
            prov[i] -= q ; dem[j] -= q
            si prov[i] = 0 et dem[j] = 0 : i++, j++  (cas dégénéré)
            sinon si prov[i] = 0 : i++
            sinon : j++
        retourner x

    Lien avec le cours (§1.3.1) : on part du coin supérieur gauche et on
    descend/avance selon la contrainte qui est saturée en premier.
    """
    n, m  = len(provisions), len(demandes)
    x     = np.zeros((n, m), dtype=float)
    prov  = provisions.copy().astype(float)
    dem   = demandes.copy().astype(float)

    i, j = 0, 0
    while i < n and j < m:
        q = min(prov[i], dem[j])
        x[i][j] = q
        prov[i] -= q
        dem[j]  -= q

        if prov[i] == 0 and dem[j] == 0:
            # Cas dégénéré : les deux contraintes saturées simultanément
            i += 1
            j += 1
        elif prov[i] == 0:
            i += 1
        else:
            j += 1

    return x


# ---------------------------------------------------------------------------
# 3. MÉTHODE DE BALAS-HAMMER
# ---------------------------------------------------------------------------

def _calcul_penalites(couts, lignes_actives, colonnes_actives):
    """
    Calcule les pénalités (différence entre les deux plus petits coûts)
    pour chaque ligne et colonne encore actives.

    Retourne deux dicts : pen_lignes[i], pen_cols[j]

    Pseudo-code :
        pour chaque ligne i active :
            trier les coûts disponibles
            pénalité = 2e_min - 1er_min  (ou 1er_min si une seule colonne)
        idem pour colonnes
    """
    pen_lignes = {}
    pen_cols   = {}

    for i in lignes_actives:
        vals = sorted(couts[i][j] for j in colonnes_actives)
        if len(vals) >= 2:
            pen_lignes[i] = vals[1] - vals[0]
        else:
            pen_lignes[i] = vals[0]

    for j in colonnes_actives:
        vals = sorted(couts[i][j] for i in lignes_actives)
        if len(vals) >= 2:
            pen_cols[j] = vals[1] - vals[0]
        else:
            pen_cols[j] = vals[0]

    return pen_lignes, pen_cols


def balas_hammer_steps(couts, provisions, demandes):
    """
    Générateur : exécute Balas-Hammer en yieldant chaque itération.

    Chaque étape yielde un dict :
      - 'x'              : proposition courante après allocation
      - 'pen_lignes'     : dict pénalités lignes actives
      - 'pen_cols'       : dict pénalités colonnes actives
      - 'max_pen'        : valeur de la pénalité maximale
      - 'candidats_max'  : liste de (type, idx) ayant la pénalité max
      - 'choix_type'     : 'ligne' ou 'col'
      - 'choix_i'        : indice source choisie
      - 'choix_j'        : indice cible choisie
      - 'quantite'       : quantité allouée
      - 'lignes_actives' : lignes restantes après allocation
      - 'colonnes_actives': colonnes restantes après allocation

    Pseudo-code :
        tant que des lignes/colonnes actives existent :
            calculer pénalités
            choisir ligne/colonne de pénalité max
            allouer le max sur la case de coût min
            yield l'état courant

    Lien avec le cours (§1.3.2).
    """
    n, m  = couts.shape
    x     = np.zeros((n, m), dtype=float)
    prov  = provisions.copy().astype(float)
    dem   = demandes.copy().astype(float)

    lignes_actives   = list(range(n))
    colonnes_actives = list(range(m))

    while lignes_actives and colonnes_actives:
        pen_l, pen_c = _calcul_penalites(couts, lignes_actives, colonnes_actives)

        max_pen = max(max(pen_l.values()), max(pen_c.values()))

        # Candidats ayant la pénalité maximale
        candidats = []
        for i in lignes_actives:
            if pen_l[i] == max_pen:
                j_min = min(colonnes_actives, key=lambda j: couts[i][j])
                cap   = min(prov[i], dem[j_min])
                candidats.append(('ligne', i, j_min, cap))
        for j in colonnes_actives:
            if pen_c[j] == max_pen:
                i_min = min(lignes_actives, key=lambda ii: couts[ii][j])
                cap   = min(prov[i_min], dem[j])
                candidats.append(('col', j, i_min, cap))

        candidats_max_info = [
            ('ligne', c[1]) if c[0] == 'ligne' else ('col', c[1])
            for c in candidats
        ]

        # En cas d'égalité : plus grande capacité
        candidats.sort(key=lambda c: -c[3])
        choix = candidats[0]

        if choix[0] == 'ligne':
            _, i, j, _ = choix
        else:
            _, j, i, _ = choix

        q = min(prov[i], dem[j])
        x[i][j] += q
        prov[i] -= q
        dem[j]  -= q

        if prov[i] == 0:
            lignes_actives.remove(i)
        if dem[j] == 0 and j in colonnes_actives:
            colonnes_actives.remove(j)

        yield {
            'x':               x.copy(),
            'pen_lignes':      dict(pen_l),
            'pen_cols':        dict(pen_c),
            'max_pen':         max_pen,
            'candidats_max':   candidats_max_info,
            'choix_type':      choix[0],
            'choix_i':         i,
            'choix_j':         j,
            'quantite':        q,
            'lignes_actives':  list(lignes_actives),
            'colonnes_actives': list(colonnes_actives),
        }


def balas_hammer(couts, provisions, demandes):
    """
    Wrapper non-verbeux : retourne directement la proposition finale.
    Utilisé en interne (complexité, marche-pied).

    Lien avec le cours (§1.3.2).
    """
    x = None
    for etape in balas_hammer_steps(couts, provisions, demandes):
        x = etape['x']
    return x


# ---------------------------------------------------------------------------
# 4. STRUCTURE DU GRAPHE BIPARTI
# ---------------------------------------------------------------------------

def _construire_adjacence(x, n, m):
    """
    Construit la liste d'adjacence du graphe biparti à partir de x.
    Sommets : 0..n-1 pour sources, n..n+m-1 pour cibles.
    Une arête (i, j) existe si x[i][j] != 0.
    """
    adj = {v: [] for v in range(n + m)}
    sources, cibles = np.nonzero(x)
    for i, j in zip(sources, cibles):
        cible_index = n + j
        adj[i].append(cible_index)
        adj[cible_index].append(i)
    return adj


def est_connexe(x):
    """
    Vérifie si le graphe biparti associé à x est connexe via un BFS.

    Pseudo-code :
        construire l'adjacence
        BFS depuis le sommet 0
        si tous les sommets ayant au moins une arête sont visités → connexe

    Lien avec le cours (§1.4.2) : une proposition non dégénérée doit être un arbre,
    donc connexe avec |E| = |V| - 1.
    """
    n, m = x.shape
    adj  = _construire_adjacence(x, n, m)

    # Sommets ayant au moins une arête
    sommets_actifs = {v for v in range(n + m) if adj[v]}
    if not sommets_actifs:
        return True

    depart = next(iter(sommets_actifs))
    visites = {depart}
    file = deque([depart])

    while file:
        v = file.popleft()
        for w in adj[v]:
            if w not in visites:
                visites.add(w)
                file.append(w)

    return sommets_actifs.issubset(visites)


def composantes_connexes(x):
    """
    Retourne la liste des composantes connexes (chacune = liste de sommets).
    Utilisé quand le graphe est non connexe pour afficher les sous-graphes.
    """
    n, m = x.shape
    adj  = _construire_adjacence(x, n, m)

    sommets_actifs = {v for v in range(n + m) if adj[v]}
    visites        = set()
    composantes    = []

    for depart in sommets_actifs:
        if depart in visites:
            continue
        composante = []
        file = deque([depart])
        visites.add(depart)
        while file:
            v = file.popleft()
            composante.append(v)
            for w in adj[v]:
                if w not in visites:
                    visites.add(w)
                    file.append(w)
        composantes.append(composante)

    return composantes


def trouver_cycle(x):
    """
    Détecte un cycle dans le graphe biparti par BFS.
    Retourne le cycle sous forme de liste de sommets, ou None si acyclique.

    Pseudo-code (BFS) :
        pour chaque sommet non visité :
            BFS ; si on atteint un sommet déjà visité ≠ parent → cycle détecté
            reconstruire le cycle via les parents

    Lien avec le cours (§2.1 projet) : on utilise un parcours en largeur (BFS).
    On vérifie si on retourne sur un sommet déjà visité ≠ parent.
    """
    n, m = x.shape
    adj  = _construire_adjacence(x, n, m)

    visites = {}   # sommet → parent
    for depart in range(n + m):
        if depart in visites or not adj[depart]:
            continue

        file = deque([(depart, -1)])
        visites[depart] = -1

        while file:
            v, parent = file.popleft()
            for w in adj[v]:
                if w not in visites:
                    visites[w] = v
                    file.append((w, v))
                elif w != parent:
                    # Cycle détecté : reconstruire le chemin
                    return _reconstruire_cycle(visites, v, w)

    return None


def _reconstruire_cycle(parents, v, w):
    """
    Reconstruit le cycle à partir des deux sommets v et w qui forment une
    "back-edge" dans le BFS.
    Retourne la liste ordonnée des sommets du cycle.
    """
    # Remonter depuis v jusqu'à la racine
    chemin_v = []
    cur = v
    while cur != -1:
        chemin_v.append(cur)
        cur = parents[cur]

    # Remonter depuis w jusqu'à la racine
    chemin_w = []
    cur = w
    while cur != -1:
        chemin_w.append(cur)
        cur = parents[cur]

    # Trouver l'ancêtre commun (LCA)
    set_v = set(chemin_v)
    lca   = next(s for s in chemin_w if s in set_v)

    # Construire le cycle : v → lca + lca → w
    partie_v = chemin_v[:chemin_v.index(lca) + 1]
    partie_w = chemin_w[:chemin_w.index(lca)]

    cycle = partie_v + list(reversed(partie_w))
    # Fermer le cycle : le dernier sommet doit revenir au premier
    if cycle[0] != cycle[-1]:
        cycle.append(cycle[0])
    return cycle


def est_acyclique(x):
    """Retourne True si le graphe associé à x ne contient pas de cycle."""
    return trouver_cycle(x) is None


# ---------------------------------------------------------------------------
# 5. CORRECTION DE LA DÉGÉNÉRESCENCE
# ---------------------------------------------------------------------------

def maximiser_sur_cycle(x, cycle, n):
    """
    Applique la règle de maximisation sur un cycle détecté :
    - Alterner les signes + et - sur les arêtes du cycle
    - θ = min des flux sur les arêtes "-"
    - Ajuster les flux

    Retourne (x_nouveau, arete_supprimee)

    Pseudo-code :
        marquer les arêtes + et - en alternant (la première est "+")
        θ = min(x[i][j]) sur les arêtes "-"
        pour chaque arête du cycle :
            si "+" : x[i][j] += θ
            si "-" : x[i][j] -= θ
        l'arête "-" qui atteint 0 sort de la base

    Lien avec le cours (Proposition 1.1, §1.4.1).
    """
    x = x.copy()
    aretes = []   # liste de (i, j, signe) en alternant + et -

    for k in range(len(cycle) - 1):
        u, v = cycle[k], cycle[k + 1]
        # Convertir sommets graphe → indices (i, j)
        if u < n:
            i, j = u, v - n
        else:
            i, j = v, u - n
        signe = '+' if k % 2 == 0 else '-'
        aretes.append((i, j, signe))

    # θ = minimum des flux sur les arêtes négatives
    flux_negatifs = [x[i][j] for (i, j, s) in aretes if s == '-']
    if not flux_negatifs:
        return x, None

    theta = min(flux_negatifs)

    arete_supprimee = None
    for (i, j, signe) in aretes:
        if signe == '+':
            x[i][j] += theta
        else:
            x[i][j] -= theta
            if x[i][j] == 0 and arete_supprimee is None:
                arete_supprimee = (i, j)

    return x, arete_supprimee


def rendre_non_degenere(x, couts):
    """
    Transforme la proposition en une proposition non dégénérée (arbre) :
    1. Supprimer les cycles par maximisation
    2. Ajouter des arêtes fictives (flux = 0) si pas assez d'arêtes

    Lien avec le cours (§1.4.3) :
    - Si cycle → maximiser pour l'éliminer
    - Si |E| < |V| - 1 → ajouter des arêtes de coût minimal sans créer de cycle
    """
    n, m = x.shape

    # Étape 1 : éliminer tous les cycles
    cycle = trouver_cycle(x)
    while cycle is not None:
        x, _ = maximiser_sur_cycle(x, cycle, n)
        cycle = trouver_cycle(x)

    # Étape 2 : ajouter des arêtes fictives si le graphe est non connexe
    nb_aretes_requises = n + m - 1
    while not est_connexe(x) or _compter_aretes(x) < nb_aretes_requises:
        # Trier les arêtes non basiques par coût croissant
        non_basiques = [(couts[i][j], i, j)
                        for i in range(n) for j in range(m)
                        if x[i][j] == 0]
        non_basiques.sort()

        for (cout, i, j) in non_basiques:
            # Tester si l'ajout de cette arête crée un cycle
            x_test = x.copy()
            x_test[i][j] = 0.0   # flux fictif (epsilon = 0)
            # On marque comme "basique" en mettant une valeur symbolique non nulle
            x[i][j] = 1e-10      # epsilon pour signaler l'arête fictive
            if est_acyclique(x):
                break             # bonne arête trouvée
            else:
                x[i][j] = 0      # cette arête crée un cycle, on l'ignore

    return x


def _compter_aretes(x):
    """Compte le nombre d'arêtes basiques (x[i][j] != 0)."""
    return np.count_nonzero(x)


# ---------------------------------------------------------------------------
# 6. CALCUL DES POTENTIELS
# ---------------------------------------------------------------------------

def calcul_potentiels(x, couts):
    """
    Calcule les potentiels E(i) pour les sources et E(j+n) pour les cibles.
    Condition : c(i,j) = E(i) - E(j) pour chaque arête basique.
    On fixe E(0) = 0 (premier sommet source).

    Pseudo-code :
        E[0] ← 0 ; marquer E[0] comme connu
        BFS sur l'arbre basique :
            si E[i] connu et (i,j) basique → E[j] = E[i] - c(i,j)
            si E[j] connu et (i,j) basique → E[i] = E[j] + c(i,j)

    Lien avec le cours (§1.4.4, Définition 1.6) :
    c(s,t) = E(s) - E(t)  pour toute arête basique.
    """
    n, m = x.shape
    N    = n + m
    E    = np.full(N, np.nan)
    E[0] = 0.0

    adj = _construire_adjacence(x, n, m)

    # BFS sur l'arbre basique pour propager les potentiels
    file = deque([0])
    while file:
        v = file.popleft()
        for w in adj[v]:
            if np.isnan(E[w]):
                if v < n:
                    # v est une source, w est une cible
                    E[w] = E[v] - couts[v][w - n]
                else:
                    # v est une cible, w est une source
                    E[w] = E[v] + couts[w][v - n]
                file.append(w)

    return E


# ---------------------------------------------------------------------------
# 7. CALCUL DES COÛTS MARGINAUX
# ---------------------------------------------------------------------------

def calcul_couts_marginaux(x, couts, E):
    """
    Calcule d(i,j) = c(i,j) - (E(i) - E(j)) pour les arêtes non basiques.
    Pour les arêtes basiques, d(i,j) = 0 par définition.

    Lien avec le cours (§1.4.4, Définition 1.7 + Théorème 1.3) :
    d(s,t) correspond au coût du cycle du marche-pied.
    Si tous d(s,t) ≥ 0 → proposition optimale.
    """
    n, m = x.shape

    E_sources = E[:n].reshape(-1, 1) # Colonne
    E_cibles = E[n:].reshape(1, -1) # Ligne

    d = couts - (E_sources - E_cibles)

    d[x != 0] = 0.0

    return d


# ---------------------------------------------------------------------------
# 8. TROUVER LE CYCLE DU MARCHE-PIED
# ---------------------------------------------------------------------------

def trouver_cycle_marche_pied(x, i_star, j_star, n):
    """
    Trouve l'unique cycle formé en ajoutant l'arête (i_star, j_star) à l'arbre basique.

    Pseudo-code :
        ajouter temporairement l'arête (i*, j*) avec flux epsilon
        trouver le cycle contenant (i*, j*)
        retourner le cycle avec les signes alternés (+ pour l'arête entrante)

    Lien avec le cours (§1.4.2) : dans un arbre, l'ajout d'une arête crée
    un unique cycle.
    """
    x[i_star][j_star] = 1e-10  # Ajouter temporairement l'arête

    cycle_sommets = trouver_cycle(x)

    x[i_star][j_star] = 0.0   # Retirer l'arête temporaire

    if cycle_sommets is None:
        return None

    # Convertir en arêtes (i, j, signe)
    # La première arête du cycle qui correspond à (i_star, j_star) reçoit "+"
    aretes = []
    for k in range(len(cycle_sommets) - 1):
        u, v = cycle_sommets[k], cycle_sommets[k + 1]
        if u < n:
            i, j = u, v - n
        else:
            i, j = v, u - n
        aretes.append((i, j))

    # Trouver la position de (i_star, j_star) pour assigner le premier signe
    idx_star = next((k for k, (i, j) in enumerate(aretes)
                     if i == i_star and j == j_star), None)
    if idx_star is None:
        # L'arête peut apparaître dans le sens inverse dans le cycle
        idx_star = 0

    # Assigner les signes en alternant à partir de l'arête entrante (+)
    aretes_signees = []
    for k, (i, j) in enumerate(aretes):
        signe = '+' if (k - idx_star) % 2 == 0 else '-'
        aretes_signees.append((i, j, signe))

    return aretes_signees


# ---------------------------------------------------------------------------
# 9. MÉTHODE DU MARCHE-PIED AVEC POTENTIELS (boucle principale)
# ---------------------------------------------------------------------------

def marche_pied(x, couts):
    """
    Applique la méthode du marche-pied avec potentiels jusqu'à l'optimalité.
    Générateur yieldant chaque événement pour affichage pas à pas.

    Types d'étapes yieldées :
      'cycle_detecte'  : un cycle a été détecté avant l'optimisation
          - 'cycle_sommets' : cycle en sommets bruts
          - 'aretes_cycle'  : arêtes (i,j,signe) du cycle
          - 'theta'         : valeur θ appliquée
          - 'arete_supprimee': arête sortant de la base
          - 'x_avant'       : x avant correction
          - 'x_apres'       : x après correction
          - 'conditions'    : dict (i,j) -> flux avant/signe/flux après

      'connexite'      : le graphe est non connexe, on ajoute une arête fictive
          - 'composantes'   : liste de composantes
          - 'arete_ajoutee' : (i, j) ajoutée
          - 'x_apres'       : x après ajout

      'iteration'      : une itération normale du marche-pied
          - 'x', 'E', 'couts_pot', 'd'
          - 'optimal' : bool
          - 'arete'   : arête améliorante (ou None)
          - 'theta'   : θ appliqué (ou None)
          - 'cycle'   : cycle avec signes (ou None)

    Lien avec le cours (§1.4.4, algorithme complet page 20).
    """
    n, m = couts.shape

    # Étape 0 : corriger la dégénérescence en yieldant chaque action
    x = yield from _corriger_degenere(x, couts, n, m)

    while True:
        E = calcul_potentiels(x, couts)
        couts_pot = np.array([[E[i] - E[n + j] for j in range(m)]
                              for i in range(n)])
        d = calcul_couts_marginaux(x, couts, E)

        d_min = np.min(d[x == 0]) if np.any(x == 0) else 0
        if d_min >= -1e-9:
            yield {
                'type': 'iteration',
                'x': x.copy(), 'E': E, 'couts_pot': couts_pot,
                'd': d, 'optimal': True,
                'arete': None, 'theta': None, 'cycle': None
            }
            return

        # Arête de coût marginal le plus négatif
        masque   = (x == 0)
        d_masked = np.where(masque, d, np.inf)
        idx      = np.unravel_index(np.argmin(d_masked), d.shape)
        i_star, j_star = int(idx[0]), int(idx[1])

        cycle = trouver_cycle_marche_pied(x, i_star, j_star, n)
        flux_neg = [x[i][j] for (i, j, s) in cycle if s == '-']
        theta    = min(flux_neg) if flux_neg else 0

        yield {
            'type': 'iteration',
            'x': x.copy(), 'E': E, 'couts_pot': couts_pot,
            'd': d, 'optimal': False,
            'arete': (i_star, j_star), 'theta': theta, 'cycle': cycle
        }

        # Appliquer θ
        for (i, j, signe) in cycle:
            if signe == '+':
                x[i][j] += theta
            else:
                x[i][j] -= theta
                if abs(x[i][j]) < 1e-9:
                    x[i][j] = 0.0

        # Re-corriger si nécessaire
        x = yield from _corriger_degenere(x, couts, n, m)


def marche_pied_benchmark(x, couts):
    """
    Version sans yield ni copy() pour benchmarker la méthode du marche-pied.
    """
    n, m = couts.shape

    while True:
        cycle = trouver_cycle(x)
        if cycle is None:
            break
        x, _ = maximiser_sur_cycle(x, cycle, n)

    nb_requis = n + m - 1
    while np.count_nonzero(x) < nb_requis:
        comps = composantes_connexes(x)
        comp_map = np.zeros(n + m, dtype=int)
        for c_idx, comp in enumerate(comps):
            for v in comp:
                comp_map[v] = c_idx
        comp_sources = comp_map[:n].reshape(-1, 1)
        comp_cibles = comp_map[n:].reshape(1, -1)
        
        # On relie uniquement des composantes différentes pour ne PAS créer de cycle
        valid_edges = (x == 0) & (comp_sources != comp_cibles)
        if not np.any(valid_edges):
            valid_edges = (x == 0)
            
        couts_masked = np.where(valid_edges, couts, np.inf)
        idx = np.unravel_index(np.argmin(couts_masked), couts_masked.shape)
        x[idx] = 1e-10

    while True:
        E = calcul_potentiels(x, couts)
        d = calcul_couts_marginaux(x, couts, E)
        
        d_min = np.min(d[x == 0]) if np.any(x == 0) else 0
        if d_min >= -1e-9:
            return x # Optimum trouvé !
            
        masque = (x == 0)
        d_masked = np.where(masque, d, np.inf)
        idx = np.unravel_index(np.argmin(d_masked), d.shape)
        i_star, j_star = int(idx[0]), int(idx[1])
        
        x[i_star][j_star] = 1e-10
        cycle_sommets = trouver_cycle(x)
        x[i_star][j_star] = 0.0
        
        # Sécurité : Si l'arête ne ferme aucun cycle, on l'ajoute comme base et on continue
        if cycle_sommets is None:
            x[i_star][j_star] = 1e-10
            continue
        
        aretes_cycle = []
        for k in range(len(cycle_sommets) - 1):
            u, v = cycle_sommets[k], cycle_sommets[k + 1]
            aretes_cycle.append((u, v - n) if u < n else (v, u - n))
            
        # Sécurité : on ajoute ', 0' à la fin pour éviter le crash StopIteration
        idx_star = next((k for k, (i, j) in enumerate(aretes_cycle) if i == i_star and j == j_star), 0)
        
        cycle_signe = [(i, j, '+' if (k - idx_star) % 2 == 0 else '-') for k, (i, j) in enumerate(aretes_cycle)]
        
        flux_neg = [x[i][j] for (i, j, s) in cycle_signe if s == '-']
        theta = min(flux_neg) if flux_neg else 0
        
        for (i, j, signe) in cycle_signe:
            if signe == '+': 
                x[i][j] += theta
            else: 
                x[i][j] -= theta
                if abs(x[i][j]) < 1e-9: 
                    x[i][j] = 0.0


def _corriger_degenere(x, couts, n, m):
    """
    Sous-générateur : corrige la dégénérescence (cycles puis connexité).
    Yielde des étapes 'cycle_detecte' et 'connexite' si des corrections ont lieu.
    Retourne x corrigé via 'return x' (PEP 380).
    """
    # --- Éliminer les cycles ---
    cycle_sommets = trouver_cycle(x)
    while cycle_sommets is not None:
        # Construire les arêtes du cycle avec signes (alternés depuis la première)
        aretes_brutes = []
        for k in range(len(cycle_sommets) - 1):
            u, v = cycle_sommets[k], cycle_sommets[k + 1]
            if u < n:
                aretes_brutes.append((u, v - n))
            else:
                aretes_brutes.append((v, u - n))

        aretes_cycle = [(i, j, '+' if k % 2 == 0 else '-')
                        for k, (i, j) in enumerate(aretes_brutes)]

        flux_neg  = [x[i][j] for (i, j, s) in aretes_cycle if s == '-']
        theta     = min(flux_neg) if flux_neg else 0

        # Conditions pour chaque case du cycle
        conditions = {}
        for (i, j, signe) in aretes_cycle:
            avant = x[i][j]
            apres = avant + theta if signe == '+' else avant - theta
            conditions[(i, j)] = {'avant': avant, 'signe': signe, 'apres': apres}

        x_avant = x.copy()
        x, arete_supprimee = maximiser_sur_cycle(x, cycle_sommets, n)

        yield {
            'type':             'cycle_detecte',
            'cycle_sommets':    cycle_sommets,
            'aretes_cycle':     aretes_cycle,
            'theta':            theta,
            'arete_supprimee':  arete_supprimee,
            'x_avant':          x_avant,
            'x_apres':          x.copy(),
            'conditions':       conditions,
        }
        cycle_sommets = trouver_cycle(x)

    # --- Rétablir la connexité ---
    nb_requis = n + m - 1
    while not est_connexe(x) or _compter_aretes(x) < nb_requis:
        comps = composantes_connexes(x)

        comp_map = np.zeros(n + m, dtype=int)
        for c_idx, comp in enumerate(comps):
            for v in comp:
                comp_map[v] = c_idx

        comp_sources = comp_map[:n].reshape(-1, 1)
        comp_cibles  = comp_map[n:].reshape(1, -1)

        valid_edges = (x == 0) & (comp_sources != comp_cibles)

        if not np.any(valid_edges):
            valid_edges = (x == 0)

        couts_masked = np.where(valid_edges, couts, np.inf)
        idx = np.unravel_index(np.argmin(couts_masked), couts_masked.shape)
        arete_ajoutee = (int(idx[0]), int(idx[1]))

        x[arete_ajoutee[0]][arete_ajoutee[1]] = 1e-10

        yield {
            'type':          'connexite',
            'composantes':   comps,
            'arete_ajoutee': arete_ajoutee,
            'x_apres':       x.copy(),
        }

    return x


# ---------------------------------------------------------------------------
# 10. CALCUL DU COÛT TOTAL
# ---------------------------------------------------------------------------

def calcul_cout_total(x, couts):
    """
    Calcule le coût total c(x) = Σ c(i,j) * x(i,j).

    Lien avec le cours (§1.1) : définition directe du coût d'une proposition.
    """
    return float(np.sum(couts * x))
