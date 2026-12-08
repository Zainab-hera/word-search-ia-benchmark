import random
import string
import sys
import time
import tkinter as tk

# Algorithmes de recherche (modules des autres membres, aucune duplication de code)
from astar_search import solve_word_astar
from gbfs_search import solve_word_gbfs

# ---------------------------------------------------------------- 1. Termes
class Var:
    """Variable logique (comme X en Prolog)."""
    def __init__(self, nom):
        self.nom = nom


def valeur(t, s):
    """Suit les liaisons d'une variable dans la substitution s."""
    while isinstance(t, Var) and t in s:
        t = s[t]
    return t


def unifier(a, b, s):
    """Retourne la substitution qui rend a et b identiques, sinon None."""
    a, b = valeur(a, s), valeur(b, s)
    if a is b:
        return s
    if isinstance(a, Var):
        return {**s, a: b}
    if isinstance(b, Var):
        return {**s, b: a}
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        for x, y in zip(a, b):
            s = unifier(x, y, s)
            if s is None:
                return None
        return s
    return s if a == b else None


# ------------------------------------------------- 2. Base de connaissances
DIRECTIONS = {
    "droite": (0, 1), "gauche": (0, -1), "bas": (1, 0), "haut": (-1, 0),
    "bas-droite": (1, 1), "bas-gauche": (1, -1),
    "haut-droite": (-1, 1), "haut-gauche": (-1, -1),
}

STRATEGIES_LOGIQUES = ["naive", "indexee", "elagage"]


class Moteur:
    """Moteur d'inference : chainage arriere + backtracking."""

    def __init__(self, grille, strategie="elagage"):
        self.n, self.m = len(grille), len(grille[0])
        self.strategie = strategie
        self.unifications = 0
        # Faits : lettre(Caractere, Ligne, Colonne)
        self.faits = [("lettre", c, i, j)
                      for i, ligne in enumerate(grille)
                      for j, c in enumerate(ligne)]
        # Index pour ne pas parcourir toute la base
        self.par_lettre, self.par_case = {}, {}
        for f in self.faits:
            self.par_lettre.setdefault(f[1], []).append(f)
            self.par_case[(f[2], f[3])] = [f]

    def candidats(self, but, s):
        if self.strategie == "naive":
            return self.faits
        c, i, j = (valeur(t, s) for t in but[1:])
        if not isinstance(i, Var) and not isinstance(j, Var):
            return self.par_case.get((i, j), [])
        return self.par_lettre.get(c, [])

    def prouver(self, buts, s):
        """Prouve une liste de buts (resolution SLD, comme Prolog)."""
        if not buts:
            yield s
            return
        but, reste = buts[0], buts[1:]
        nom = but[0]

        if nom == "lettre":
            for fait in self.candidats(but, s):
                self.unifications += 1
                s2 = unifier(but, fait, s)
                if s2 is not None:                 # sinon : backtracking
                    yield from self.prouver(reste, s2)

        elif nom == "direction":
            _, d, dl, dc = but
            for nom_d, (a, b) in DIRECTIONS.items():
                s2 = unifier((d, dl, dc), (nom_d, a, b), s)
                if s2 is not None:
                    yield from self.prouver(reste, s2)

        elif nom == "tient":
            # Contrainte : le mot ne doit pas sortir de la grille
            i, j, dl, dc, k = (valeur(t, s) for t in but[1:])
            if 0 <= i + dl * k < self.n and 0 <= j + dc * k < self.m:
                yield from self.prouver(reste, s)

        elif nom == "suite":
            # suite([], _, _, _, _).
            # suite([X|R], L, C, DL, DC) :- L1 is L+DL, C1 is C+DC,
            #       lettre(X, L1, C1), suite(R, L1, C1, DL, DC).
            _, lettres, i, j, dl, dc = but
            if not lettres:
                yield from self.prouver(reste, s)
                return
            i1 = valeur(i, s) + valeur(dl, s)
            j1 = valeur(j, s) + valeur(dc, s)
            nouveaux = [("lettre", lettres[0], i1, j1),
                        ("suite", lettres[1:], i1, j1, dl, dc)]
            yield from self.prouver(nouveaux + reste, s)

    def chercher(self, mot):
        """trouve(Mot, L, C, D) :- lettre(M1, L, C), direction(D, DL, DC),
                                   [tient], suite(Reste, L, C, DL, DC)."""
        mot = mot.upper()
        if not mot:
            return None
        L, C, D, DL, DC = (Var(x) for x in ("L", "C", "D", "DL", "DC"))
        buts = [("lettre", mot[0], L, C), ("direction", D, DL, DC)]
        if self.strategie == "elagage":
            buts.append(("tient", L, C, DL, DC, len(mot) - 1))
        buts.append(("suite", tuple(mot[1:]), L, C, DL, DC))
        for s in self.prouver(buts, {}):
            return valeur(L, s), valeur(C, s), valeur(D, s)
        return None


# ------------------------- 2b. Algorithmes de recherche : DFS, A* et GBFS
def solve_word_dfs(grille, mot, fixed_direction=True):
    """
    Recherche en profondeur (DFS) avec backtracking pour trouver `mot` dans `grille`.
    - fixed_direction=True  : mode 'ligne droite' (direction maintenue apres le 2e caractere)
    - fixed_direction=False : mode 'libre' (explore les 8 directions a chaque pas)
    """
    mot = (mot or "").upper()
    if not grille or not grille[0] or not mot:
        return {"found": False, "path": [], "steps": 0}

    n, m = len(grille), len(grille[0])
    dirs = list(DIRECTIONS.values())
    steps = 0
    visites_etats = set()
    chemin_courant = set()

    def backtrack(r, c, idx, dir_courante, chemin):
        nonlocal steps
        etat = (r, c, idx, dir_courante)
        if etat in visites_etats:
            return None
        visites_etats.add(etat)

        steps += 1
        if grille[r][c].upper() != mot[idx]:
            return None

        if idx == len(mot) - 1:
            return list(chemin)

        chemin_courant.add((r, c))
        dirs_a_tester = (
            [dir_courante]
            if (fixed_direction and dir_courante is not None)
            else dirs
        )

        for dl, dc in dirs_a_tester:
            nr, nc = r + dl, c + dc
            if 0 <= nr < n and 0 <= nc < m and (nr, nc) not in chemin_courant:
                chemin.append((nr, nc))
                trouve = backtrack(nr, nc, idx + 1, (dl, dc), chemin)
                if trouve is not None:
                    chemin_courant.remove((r, c))
                    return trouve
                chemin.pop()

        chemin_courant.remove((r, c))
        return None

    for i in range(n):
        for j in range(m):
            if grille[i][j].upper() == mot[0]:
                res = backtrack(i, j, 0, None, [(i, j)])
                if res is not None:
                    return {"found": True, "path": res, "steps": steps}

    return {"found": False, "path": [], "steps": steps}


def _appel_gbfs(grille, mot, mode):
    """Appelle solve_word_gbfs avec le mode demande (et repli sur 'basic' si lookahead absent)."""
    try:
        return solve_word_gbfs(grille, mot, heuristic_mode=mode)
    except (ValueError, KeyError):
        if mode == "lookahead":
            return solve_word_gbfs(grille, mot, heuristic_mode="basic")
        raise


def _construire_registre():
    """
    Registre complet de toutes les familles et variantes :
    - Logique : naive, indexee, elagage
    - A*      : directed_bounds, basic h, h=0
    - GBFS    : directed_bounds, basic h, h=0, lookahead
    - DFS     : libre, ligne droite
    """
    return {
        # Logique
        "Logique: naive": ("logique", "naive"),
        "Logique: indexee": ("logique", "indexee"),
        "Logique: elagage": ("logique", "elagage"),
        # A*
        "A*: directed_bounds": (
            "recherche",
            lambda g, m: solve_word_astar(g, m, heuristic_mode="directed_bounds"),
        ),
        "A*: basic h": (
            "recherche",
            lambda g, m: solve_word_astar(g, m, heuristic_mode="basic"),
        ),
        "A*: h=0": (
            "recherche",
            lambda g, m: solve_word_astar(g, m, heuristic_mode="none"),
        ),
        # GBFS
        "GBFS: directed_bounds": (
            "recherche",
            lambda g, m: _appel_gbfs(g, m, "directed_bounds"),
        ),
        "GBFS: basic h": (
            "recherche",
            lambda g, m: _appel_gbfs(g, m, "basic"),
        ),
        "GBFS: h=0": (
            "recherche",
            lambda g, m: _appel_gbfs(g, m, "none"),
        ),
        "GBFS: lookahead": (
            "recherche",
            lambda g, m: _appel_gbfs(g, m, "lookahead"),
        ),
        # DFS
        "DFS: libre": (
            "recherche",
            lambda g, m: solve_word_dfs(g, m, fixed_direction=False),
        ),
        "DFS: ligne droite": (
            "recherche",
            lambda g, m: solve_word_dfs(g, m, fixed_direction=True),
        ),
    }


REGISTRE_STRATEGIES = _construire_registre()
TOUS = list(REGISTRE_STRATEGIES.keys())
NOM_DIRECTION = {v: k for k, v in DIRECTIONS.items()}


def chercher_mot(grille, mot, algo):
    """Interface commune a tous les algorithmes.
    Retourne ((ligne, colonne, direction) ou None, nombre d'etapes).
    Unite des etapes : unifications (logique) ou noeuds traites (DFS, A*, GBFS)."""
    if algo not in REGISTRE_STRATEGIES:
        raise ValueError(f"Strategie inconnue : {algo}")

    kind, payload = REGISTRE_STRATEGIES[algo]
    if kind == "logique":
        moteur = Moteur(grille, payload)
        return moteur.chercher(mot), moteur.unifications

    res = payload(grille, mot)
    if not res["found"]:
        return None, res["steps"]
    (i, j), chemin = res["path"][0], res["path"]
    d = "droite" if len(chemin) == 1 else \
        NOM_DIRECTION[(chemin[1][0] - i, chemin[1][1] - j)]
    return (i, j, d), res["steps"]


# ---------------------------------------------------- 3. Generation grille
MOTS = ["LOGIQUE", "PROLOG", "REGLE", "FAIT", "GRAPHE", "ARBRE",
        "AGENT", "PYTHON", "RECHERCHE", "SYMBOLE"]


def generer(taille, mots, graine=None):
    rnd = random.Random(graine)
    g = [[None] * taille for _ in range(taille)]
    for mot in sorted(mots, key=len, reverse=True):
        for _ in range(500):
            dl, dc = rnd.choice(list(DIRECTIONS.values()))
            i, j = rnd.randrange(taille), rnd.randrange(taille)
            cases = [(i + dl * k, j + dc * k) for k in range(len(mot))]
            if all(0 <= a < taille and 0 <= b < taille
                   and g[a][b] in (None, c)
                   for (a, b), c in zip(cases, mot)):
                for (a, b), c in zip(cases, mot):
                    g[a][b] = c
                break
    return [[c or rnd.choice(string.ascii_uppercase) for c in l] for l in g]


# ----------------------------------------------------------- 4. Comparaison
def comparer(grille, mots):
    resultats = {}
    for nom_strat in TOUS:
        debut = time.perf_counter()
        trouves = etapes = 0
        for m in mots:
            pos, e = chercher_mot(grille, m, nom_strat)
            trouves += pos is not None
            etapes += e
        duree = (time.perf_counter() - debut) * 1000
        resultats[nom_strat] = (trouves, etapes, duree)
    return resultats


# ------------------------------------------------------------- 5. Interface
def interface():
    TAILLE, PX = 12, 42
    COULEURS = ["#ffd166", "#9be564", "#8ecae6", "#ffafcc", "#cdb4db"]
    taille_police = max(11, int(PX * 0.38))
    etat = {}

    fen = tk.Tk()
    fen.title("Mots mêlés — IA logique et symbolique")
    fen.resizable(False, False)

    conteneur = tk.Frame(fen, padx=12, pady=12)
    conteneur.pack()

    # Colonne gauche : grille
    toile = tk.Canvas(
        conteneur,
        width=TAILLE * PX,
        height=TAILLE * PX,
        bg="white",
        highlightthickness=1,
        highlightbackground="#555555",
    )
    toile.grid(row=0, column=0, sticky="n", padx=(0, 16))

    # Colonne droite : contrôles organisés en sections
    panneau = tk.Frame(conteneur, width=360)
    panneau.grid(row=0, column=1, sticky="ns")
    panneau.grid_propagate(False)

    # 1. Stratégies regroupées par famille sur 2x2 pour garder de l'espace
    sec_strat = tk.LabelFrame(panneau, text="Stratégie & variante", padx=8, pady=6)
    sec_strat.pack(fill="x", pady=(0, 10))

    strategie = tk.StringVar(value="Logique: elagage")
    groupes = [
        ("Logique", ["Logique: naive", "Logique: indexee", "Logique: elagage"]),
        ("A*", ["A*: directed_bounds", "A*: basic h", "A*: h=0"]),
        ("GBFS", ["GBFS: directed_bounds", "GBFS: basic h", "GBFS: h=0", "GBFS: lookahead"]),
        ("DFS", ["DFS: libre", "DFS: ligne droite"]),
    ]

    for idx, (titre_grp, options) in enumerate(groupes):
        r, c = divmod(idx, 2)
        bloc = tk.Frame(sec_strat)
        bloc.grid(row=r, column=c, sticky="nw", padx=(0, 14), pady=(0, 6))
        tk.Label(bloc, text=titre_grp, font=("Arial", 10, "bold")).pack(anchor="w")
        for opt in options:
            court = opt.split(": ", 1)[1]
            tk.Radiobutton(
                bloc, text=court, value=opt, variable=strategie, font=("Arial", 10)
            ).pack(anchor="w")

    # 2. Recherche et actions
    sec_actions = tk.LabelFrame(panneau, text="Recherche & actions", padx=8, pady=6)
    sec_actions.pack(fill="x", pady=(0, 10))

    tk.Label(sec_actions, text="Mot à chercher :", font=("Arial", 10)).pack(anchor="w")
    saisie = tk.Entry(sec_actions, font=("Arial", 11))
    saisie.pack(fill="x", pady=(2, 8))

    grille_boutons = tk.Frame(sec_actions)
    grille_boutons.pack(fill="x")
    grille_boutons.columnconfigure(0, weight=1)
    grille_boutons.columnconfigure(1, weight=1)

    # 3. Mots cibles + zone d'information claire
    sec_mots = tk.LabelFrame(panneau, text="Mots de la grille", padx=8, pady=6)
    sec_mots.pack(fill="x", pady=(0, 10))
    tk.Label(
        sec_mots,
        text=", ".join(MOTS),
        wraplength=325,
        justify="left",
        font=("Arial", 9),
    ).pack(anchor="w")

    sec_info = tk.LabelFrame(panneau, text="Résultat / Diagnostic", padx=8, pady=6)
    sec_info.pack(fill="both", expand=True)
    info = tk.Label(
        sec_info,
        text="Initialisation...",
        justify="left",
        anchor="nw",
        font=("Courier", 10),
        wraplength=325,
    )
    info.pack(fill="both", expand=True)

    def dessiner():
        if "grille" not in etat:
            return
        toile.delete("all")
        for i, ligne in enumerate(etat["grille"]):
            for j, c in enumerate(ligne):
                toile.create_text(
                    j * PX + PX / 2,
                    i * PX + PX / 2,
                    text=c,
                    fill="black",
                    font=("Arial", taille_police, "bold"),
                    tags="lettre",
                )
        toile.update_idletasks()

    def nouvelle():
        etat["grille"] = generer(TAILLE, MOTS)
        etat["k"] = 0
        dessiner()
        fen.after(100, dessiner)
        info.config(text="Nouvelle grille prête.")

    def surligner(mot, pos):
        i, j, d = pos
        dl, dc = DIRECTIONS[d]
        couleur = COULEURS[etat["k"] % len(COULEURS)]
        etat["k"] += 1
        for k in range(len(mot)):
            a, b = i + dl * k, j + dc * k
            toile.create_rectangle(
                b * PX + 3,
                a * PX + 3,
                (b + 1) * PX - 3,
                (a + 1) * PX - 3,
                fill=couleur,
                outline="",
            )
        toile.tag_raise("lettre")
        toile.update_idletasks()

    def chercher(mot):
        mot = mot.strip()
        if not mot:
            info.config(text="Veuillez saisir un mot à rechercher.")
            return
        pos, etapes = chercher_mot(etat["grille"], mot, strategie.get())
        if pos:
            surligner(mot, pos)
            texte = (
                f"Mot       : {mot.upper()}\n"
                f"Position  : ligne {pos[0] + 1}, col {pos[1] + 1}\n"
                f"Direction : {pos[2]}"
            )
        else:
            texte = f"Mot       : {mot.upper()}\nStatut    : introuvable"
        info.config(text=f"{texte}\nÉtapes    : {etapes} ({strategie.get()})")

    def tout(reste):
        if reste:
            chercher(reste[0])
            fen.after(650, tout, reste[1:])

    def stats():
        # Ouvre un tableau comparatif lisible pour toutes les stratégies
        comp_win = tk.Toplevel(fen)
        comp_win.title("Comparaison des stratégies")
        comp_win.resizable(False, False)

        cadre = tk.Frame(comp_win, padx=12, pady=12)
        cadre.pack()

        entete = f"{'Stratégie':<22} {'Trouvés':>7} {'Étapes':>9} {'Temps (ms)':>11}"
        tk.Label(cadre, text=entete, font=("Courier", 10, "bold"), anchor="w").pack(anchor="w")
        tk.Frame(cadre, height=1, bg="#888888").pack(fill="x", pady=(2, 6))

        for s, (t, u, ms) in comparer(etat["grille"], MOTS).items():
            ligne = f"{s:<22} {f'{t}/{len(MOTS)}':>7} {u:>9} {ms:>11.2f}"
            tk.Label(cadre, text=ligne, font=("Courier", 10), anchor="w").pack(anchor="w", pady=1)

        info.config(text="Comparaison affichée dans une fenêtre dédiée.")

    saisie.bind("<Return>", lambda _e: chercher(saisie.get()))

    boutons = [
        ("Chercher", lambda: chercher(saisie.get()), 0, 0),
        ("Résoudre tout", lambda: (dessiner(), tout(MOTS)), 0, 1),
        ("Comparer", stats, 1, 0),
        ("Nouvelle grille", nouvelle, 1, 1),
    ]
    for texte, action, r, c in boutons:
        tk.Button(grille_boutons, text=texte, command=action).grid(
            row=r, column=c, sticky="ew", padx=(0, 4) if c == 0 else (4, 0), pady=3
        )

    toile.bind("<Configure>", lambda _e: dessiner(), add="+")
    nouvelle()
    fen.after(100, dessiner)
    fen.mainloop()


if __name__ == "__main__":
    if "--test" in sys.argv:
        for taille in (12, 20, 30):
            print(f"Grille {taille}x{taille}")
            for s, (t, u, ms) in comparer(generer(taille, MOTS, 1),
                                          MOTS).items():
                print(f"  {s:<21} trouves={t}/{len(MOTS)} "
                      f"etapes={u:<7} temps={ms:.1f} ms")
    else:
        interface()