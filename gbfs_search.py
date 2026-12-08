"""Recherche gloutonne (GBFS) pour le jeu de recherche de mots.

Meme interface que astar_search.py : run_gbfs_on_words(grid, words, ...)
renvoie une liste de dict {word, found, path, steps, exec_time_ms}.

Modelisation (identique a A*, pour que la comparaison soit equitable) :
  - Etat   : (r, c, dr, dc, idx) = case courante, direction fixee, nb de lettres
             deja validees (idx = indice de la derniere lettre placee).
  - Etat initial : toute case contenant la 1re lettre, avec chacune des 8 directions.
  - Action : avancer d'une case dans la direction (dr, dc) si la lettre suivante correspond.
  - But    : idx == len(mot) - 1.

Difference avec A* : GBFS utilise f(n) = h(n)  (A* : f(n) = g(n) + h(n)).
"""
import heapq
import time

from grid_data import DIRECTIONS_8, normalize_grid, normalize_text

VALID_HEURISTIC_MODES = ("none", "basic", "directed_bounds", "lookahead")
INF = 10**9


def _max_steps_in_direction(r, c, dr, dc, rows, cols):
    """Nombre maximal de deplacements possibles depuis (r, c) dans la direction (dr, dc)."""
    max_r = (rows - 1 - r) // dr if dr > 0 else (r // -dr if dr < 0 else INF)
    max_c = (cols - 1 - c) // dc if dc > 0 else (c // -dc if dc < 0 else INF)
    return min(max_r, max_c)


def _lookahead_matches(grid, target, r, c, dr, dc, idx):
    """Compte (greedy) combien de lettres suivantes correspondent deja, en ligne droite.
    Retourne (nb_correspondances, nb_comparaisons_effectuees)."""
    rows, cols = len(grid), len(grid[0])
    matched = comparisons = 0
    for k in range(1, len(target) - idx):
        nr, nc = r + dr * k, c + dc * k
        if not (0 <= nr < rows and 0 <= nc < cols):
            break
        comparisons += 1
        if grid[nr][nc] != target[idx + k]:
            break
        matched += 1
    return matched, comparisons


def _heuristic(remaining, max_steps, mode, matched=0):
    """h(n) = estimation du travail restant jusqu'au but.

    none            : h = 0 (GBFS sans information -> ordre d'insertion)
    basic           : h = lettres restantes
    directed_bounds : h = lettres restantes, +infini si le mot sort de la grille
    lookahead       : h = lettres restantes - lettres deja alignees devant (0 = mot complet)
    """
    if mode == "none":
        return 0
    if mode == "basic":
        return remaining
    if remaining > max_steps:          # directed_bounds et lookahead : elagage par les bords
        return INF
    if mode == "directed_bounds":
        return remaining
    return remaining - matched         # lookahead


def solve_word_gbfs(grid, word, directions=DIRECTIONS_8, strip_accents=True,
                    heuristic_mode="directed_bounds"):
    if heuristic_mode not in VALID_HEURISTIC_MODES:
        raise ValueError(f"heuristic_mode doit etre dans {VALID_HEURISTIC_MODES}")

    t0 = time.perf_counter()
    g = normalize_grid(grid, strip_accents=strip_accents)
    target = normalize_text(word, strip_accents=strip_accents)
    rows = len(g)
    cols = len(g[0]) if rows else 0
    steps = 0

    def result(found, path):
        return {"found": found, "path": path, "steps": steps,
                "exec_time_ms": (time.perf_counter() - t0) * 1000}

    if not target or rows == 0 or cols == 0:
        return result(False, [])

    last = len(target) - 1

    # Mot d'une seule lettre : simple balayage
    if last == 0:
        for r in range(rows):
            for c in range(cols):
                steps += 1
                if g[r][c] == target:
                    return result(True, [(r, c)])
        return result(False, [])

    # Frontiere : file de priorite ordonnee UNIQUEMENT par h (c'est ca, GBFS)
    frontier = []
    counter = 0  # departage les egalites de facon deterministe (ordre d'insertion)
    for r in range(rows):
        for c in range(cols):
            steps += 1
            if g[r][c] != target[0]:
                continue
            for dr, dc in directions:
                max_steps = _max_steps_in_direction(r, c, dr, dc, rows, cols)
                matched = 0
                if heuristic_mode == "lookahead":
                    matched, cmp_count = _lookahead_matches(g, target, r, c, dr, dc, 0)
                    steps += cmp_count   # le travail de l'heuristique est compte
                h = _heuristic(last, max_steps, heuristic_mode, matched)
                if h < INF:
                    counter += 1
                    heapq.heappush(frontier, (h, counter, r, c, dr, dc, 0, ((r, c),)))

    closed = set()
    while frontier:
        _, _, r, c, dr, dc, idx, path = heapq.heappop(frontier)
        steps += 1
        if idx == last:
            return result(True, list(path))

        key = (r, c, dr, dc, idx)
        if key in closed:
            continue
        closed.add(key)

        nxt = idx + 1
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in path \
                and g[nr][nc] == target[nxt]:
            max_steps = _max_steps_in_direction(nr, nc, dr, dc, rows, cols)
            matched = 0
            if heuristic_mode == "lookahead":
                matched, cmp_count = _lookahead_matches(g, target, nr, nc, dr, dc, nxt)
                steps += cmp_count
            h = _heuristic(last - nxt, max_steps, heuristic_mode, matched)
            if h < INF:
                counter += 1
                heapq.heappush(frontier, (h, counter, nr, nc, dr, dc, nxt,
                                          path + ((nr, nc),)))

    return result(False, [])


def run_gbfs_on_words(grid, words, directions=DIRECTIONS_8, heuristic_mode="directed_bounds"):
    results = []
    for word in words:
        res = solve_word_gbfs(grid, word, directions=directions,
                              heuristic_mode=heuristic_mode)
        res["word"] = word
        results.append(res)
    return results