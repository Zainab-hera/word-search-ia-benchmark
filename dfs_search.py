import time
from typing import Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]
Direction = Tuple[int, int]
Path = List[Coord]

DEFAULT_DIRECTIONS: List[Direction] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
]


def _find_single_word_dfs(
    grid: List[List[str]],
    word: str,
    directions: List[Direction],
    fixed_direction: bool = False,
    case_sensitive: bool = False,
) -> Dict[str, object]:
    """
    Recherche d'un mot sur la grille en DFS avec backtracking.
    Retourne les clés attendues par main.py : word, found, path, steps, exec_time_ms.
    """
    t0 = time.perf_counter()

    if not grid or not grid[0] or not word:
        return {
            "word": word,
            "found": False,
            "path": [],
            "steps": 0,
            "exec_time_ms": (time.perf_counter() - t0) * 1000.0,
        }

    target = word if case_sensitive else word.upper()
    rows, cols = len(grid), len(grid[0])

    def cell_char(r: int, c: int) -> str:
        ch = grid[r][c]
        return ch if case_sensitive else ch.upper()

    steps = 0
    visited_states: Set[Tuple[int, int, int, Optional[Direction]]] = set()
    in_current_path: Set[Coord] = set()

    def backtrack(
        r: int,
        c: int,
        idx: int,
        current_dir: Optional[Direction],
        path: Path,
    ) -> Optional[Path]:
        nonlocal steps

        state = (r, c, idx, current_dir)
        if state in visited_states:
            return None
        visited_states.add(state)

        steps += 1

        if cell_char(r, c) != target[idx]:
            return None

        if idx == len(target) - 1:
            return list(path)

        in_current_path.add((r, c))

        dirs_to_try = (
            [current_dir]
            if (fixed_direction and current_dir is not None)
            else directions
        )

        for dr, dc in dirs_to_try:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in in_current_path:
                path.append((nr, nc))
                found_path = backtrack(nr, nc, idx + 1, (dr, dc), path)
                if found_path is not None:
                    in_current_path.remove((r, c))
                    return found_path
                path.pop()

        in_current_path.remove((r, c))
        return None

    for r in range(rows):
        for c in range(cols):
            if cell_char(r, c) == target[0]:
                found = backtrack(r, c, 0, None, [(r, c)])
                if found is not None:
                    return {
                        "word": word,
                        "found": True,
                        "path": found,
                        "steps": steps,
                        "exec_time_ms": (time.perf_counter() - t0) * 1000.0,
                    }

    return {
        "word": word,
        "found": False,
        "path": [],
        "steps": steps,
        "exec_time_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_dfs_on_words(
    grid: List[List[str]],
    words: List[str],
    directions: Optional[List[Direction]] = None,
    fixed_direction: bool = False,
    case_sensitive: bool = False,
) -> List[Dict[str, object]]:
    """
    Point d'entrée attendu par main.py pour exécuter DFS sur une liste de mots.
    """
    active_dirs = directions if directions is not None else DEFAULT_DIRECTIONS
    return [
        _find_single_word_dfs(
            grid=grid,
            word=word,
            directions=active_dirs,
            fixed_direction=fixed_direction,
            case_sensitive=case_sensitive,
        )
        for word in words
    ]