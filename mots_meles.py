import random
import string
import sys
import time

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

STRATEGIES = ["naive", "indexee", "elagage"]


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
    Retourne un dictionnaire compatible avec `chercher_mot` (`found`, `path`, `steps`).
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


# A* : f(n) = g(n) + h(n)      GBFS : f(n) = h(n)
# Modifier le mode ("none", "basic", "directed_bounds", "lookahead" pour GBFS) ici.
ALGOS_RECHERCHE = {
    "DFS": lambda grille, mot: solve_word_dfs(grille, mot, fixed_direction=True),
    "A*": lambda grille, mot: solve_word_astar(
        grille, mot, heuristic_mode="directed_bounds"),
    "GBFS": lambda grille, mot: solve_word_gbfs(
        grille, mot, heuristic_mode="directed_bounds"),
}
TOUS = STRATEGIES + list(ALGOS_RECHERCHE)
# logique + recherche
NOM_DIRECTION = {v: k for k, v in DIRECTIONS.items()}


def chercher_mot(grille, mot, algo):
    """Interface commune a tous les algorithmes.
    Retourne ((ligne, colonne, direction) ou None, nombre d'etapes).
    Unite des etapes : unifications (logique) ou noeuds traites (DFS, A*, GBFS)."""
    if algo in STRATEGIES:
        moteur = Moteur(grille, algo)
        return moteur.chercher(mot), moteur.unifications
    res = ALGOS_RECHERCHE[algo](grille, mot)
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
    for strat in STRATEGIES:
        moteur = Moteur(grille, strat)
        debut = time.perf_counter()
        trouves = sum(moteur.chercher(m) is not None for m in mots)
        duree = (time.perf_counter() - debut) * 1000
        resultats[strat] = (trouves, moteur.unifications, duree)
    for algo in ALGOS_RECHERCHE:                       # DFS, A* et GBFS
        debut = time.perf_counter()
        trouves = etapes = 0
        for m in mots:
            pos, e = chercher_mot(grille, m, algo)
            trouves += pos is not None
            etapes += e
        resultats[algo] = (trouves, etapes, (time.perf_counter() - debut) * 1000)
    return resultats


# ------------------------------------------------------------- 5. Interface
def interface():
    import tkinter as tk
    TAILLE, PX = 12, 40
    COULEURS = ["#ffd166", "#9be564", "#8ecae6", "#ffafcc", "#cdb4db"]
    taille_police = max(10, int(PX * 0.4))
    etat = {}

    fen = tk.Tk()
    fen.title("Mots mêlés - IA logique et symbolique")
    toile = tk.Canvas(fen, width=TAILLE * PX, height=TAILLE * PX,
                      bg="white", highlightthickness=0)
    toile.grid(row=0, column=0, padx=10, pady=10)
    panneau = tk.Frame(fen)
    panneau.grid(row=0, column=1, sticky="n", padx=10, pady=10)

    strategie = tk.StringVar(value="elagage")
    tk.Label(panneau, text="Stratégie").pack(anchor="w")
    for s in TOUS:
        tk.Radiobutton(panneau, text=s, value=s,
                       variable=strategie).pack(anchor="w")
    saisie = tk.Entry(panneau, width=26)
    info = tk.Label(panneau, justify="left", font=("Courier", 10))

    def dessiner():
        if "grille" not in etat:
            return
        toile.delete("all")
        for i, ligne in enumerate(etat["grille"]):
            for j, c in enumerate(ligne):
                toile.create_text(j * PX + PX / 2, i * PX + PX / 2, text=c,
                                  fill="black",
                                  font=("Arial", taille_police, "bold"),
                                  tags="lettre")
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
            toile.create_rectangle(b * PX + 3, a * PX + 3, (b + 1) * PX - 3,
                                   (a + 1) * PX - 3, fill=couleur, outline="")
        toile.tag_raise("lettre")
        toile.update_idletasks()

    def chercher(mot):
        pos, etapes = chercher_mot(etat["grille"], mot, strategie.get())
        unite = "étapes" if strategie.get() in STRATEGIES else "étapes"
        if pos:
            surligner(mot, pos)
            texte = (f"{mot.upper()} : ligne {pos[0] + 1}, "
                     f"colonne {pos[1] + 1}\ndirection : {pos[2]}")
        else:
            texte = f"{mot.upper()} : introuvable"
        info.config(text=f"{texte}\n{unite} : {etapes}")

    def tout(reste):
        if reste:
            chercher(reste[0])
            fen.after(700, tout, reste[1:])

    def stats():
        lignes = ["stratégie  trouvés  étapes   ms"]
        for s, (t, u, ms) in comparer(etat["grille"], MOTS).items():
            lignes.append(f"{s:<10} {t:>4} {u:>8} {ms:>7.1f}")
        info.config(text="\n".join(lignes))

    tk.Label(panneau, text="Mot à chercher").pack(anchor="w", pady=(10, 0))
    saisie.pack(anchor="w")
    saisie.bind("<Return>", lambda e: chercher(saisie.get().strip()))
    for texte, action in [
            ("Chercher", lambda: chercher(saisie.get().strip())),
            ("Résoudre tout", lambda: (dessiner(), tout(MOTS))),
            ("Comparer", stats),
            ("Nouvelle grille", nouvelle)]:
        tk.Button(panneau, text=texte, command=action,
                  width=22).pack(pady=2)
    tk.Label(panneau, text="Liste : " + ", ".join(MOTS),
             wraplength=240, justify="left").pack(anchor="w", pady=8)
    info.pack(anchor="w")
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
                print(f"  {s:<8} trouves={t}/{len(MOTS)} "
                      f"etapes={u:<7} temps={ms:.1f} ms")
    else:
        interface()