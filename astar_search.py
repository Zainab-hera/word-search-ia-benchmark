import heapq
import time
from grid_data import DIRECTIONS_8, normalize_grid, normalize_text

VALID_HEURISTIC_MODES = ("none", "basic", "directed_bounds")


def _max_steps_in_direction(r: int, c: int, dr: int, dc: int, rows: int, cols: int) -> int:
    """Calcule le nombre maximal de déplacements possibles depuis (r, c) selon (dr, dc)."""
    if dr > 0:
        max_r = (rows - 1 - r) // dr
    elif dr < 0:
        max_r = r // (-dr)
    else:
        max_r = 10**9

    if dc > 0:
        max_c = (cols - 1 - c) // dc
    elif dc < 0:
        max_c = c // (-dc)
    else:
        max_c = 10**9

    return min(max_r, max_c)


def _heuristic(
    remaining_letters: int,
    max_steps_possible: int,
    heuristic_mode: str = "directed_bounds",
) -> int:
    """Calcule h(n) selon le mode choisi : 'none' (h=0), 'basic' ou 'directed_bounds'."""
    if heuristic_mode == "none":
        return 0
    if heuristic_mode == "basic":
        return remaining_letters
    if heuristic_mode == "directed_bounds":
        if remaining_letters > max_steps_possible:
            return 10**9
        return remaining_letters
    raise ValueError(f"Mode d'heuristique inconnu : {heuristic_mode}")


def solve_word_astar(
    grid: list[list[str]],
    word: str,
    directions: list[tuple[int, int]] = DIRECTIONS_8,
    strip_accents: bool = True,
    heuristic_mode: str = "directed_bounds",
) -> dict:
    """Recherche un mot dans la grille avec A* et retourne les métriques standard."""
    if heuristic_mode not in VALID_HEURISTIC_MODES:
        raise ValueError(
            f"heuristic_mode doit être l'un de {VALID_HEURISTIC_MODES}, reçu : {heuristic_mode}"
        )

    t0 = time.perf_counter()

    norm_grid = normalize_grid(grid, strip_accents=strip_accents)
    target = normalize_text(word, strip_accents=strip_accents)

    rows = len(norm_grid)
    cols = len(norm_grid[0]) if rows > 0 else 0
    steps = 0

    if not target or rows == 0 or cols == 0:
        return {
            "found": False,
            "path": [],
            "steps": steps,
            "exec_time_ms": (time.perf_counter() - t0) * 1000,
        }

    # Cas particulier : mot d'une seule lettre
    if len(target) == 1:
        for r in range(rows):
            for c in range(cols):
                steps += 1
                if norm_grid[r][c] == target:
                    return {
                        "found": True,
                        "path": [(r, c)],
                        "steps": steps,
                        "exec_time_ms": (time.perf_counter() - t0) * 1000,
                    }
        return {
            "found": False,
            "path": [],
            "steps": steps,
            "exec_time_ms": (time.perf_counter() - t0) * 1000,
        }

    # File de priorité : (f_score, g_score, r, c, dr, dc, idx, path_tuple)
    pq: list[tuple] = []
    total_rem_at_start = len(target) - 1

    for r in range(rows):
        for c in range(cols):
            steps += 1
            if norm_grid[r][c] == target[0]:
                for dr, dc in directions:
                    max_steps = _max_steps_in_direction(r, c, dr, dc, rows, cols)
                    h = _heuristic(total_rem_at_start, max_steps, heuristic_mode=heuristic_mode)
                    if h < 10**9:
                        g = 0
                        heapq.heappush(pq, (g + h, g, r, c, dr, dc, 0, ((r, c),)))

    best_g: dict[tuple, int] = {}

    while pq:
        f_score, g_score, r, c, dr, dc, idx, path = heapq.heappop(pq)
        steps += 1

        if idx == len(target) - 1:
            return {
                "found": True,
                "path": list(path),
                "steps": steps,
                "exec_time_ms": (time.perf_counter() - t0) * 1000,
            }

        state_key = (r, c, dr, dc, idx)
        if state_key in best_g and best_g[state_key] <= g_score:
            continue
        best_g[state_key] = g_score

        next_idx = idx + 1
        nr, nc = r + dr, c + dc

        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in path:
            if norm_grid[nr][nc] == target[next_idx]:
                new_g = g_score + 1
                rem = (len(target) - 1) - next_idx
                max_steps = _max_steps_in_direction(nr, nc, dr, dc, rows, cols)
                h = _heuristic(rem, max_steps, heuristic_mode=heuristic_mode)
                if h < 10**9:
                    heapq.heappush(
                        pq,
                        (new_g + h, new_g, nr, nc, dr, dc, next_idx, path + ((nr, nc),)),
                    )

    return {
        "found": False,
        "path": [],
        "steps": steps,
        "exec_time_ms": (time.perf_counter() - t0) * 1000,
    }


def run_astar_on_words(
    grid: list[list[str]],
    words: list[str],
    directions: list[tuple[int, int]] = DIRECTIONS_8,
    heuristic_mode: str = "directed_bounds",
) -> list[dict]:
    """Exécute A* sur une liste de mots avec le mode d'heuristique choisi."""
    results = []
    for word in words:
        res = solve_word_astar(
            grid,
            word,
            directions=directions,
            heuristic_mode=heuristic_mode,
        )
        res["word"] = word
        results.append(res)
    return results