import random
import unicodedata

DIRECTIONS_8 = [
    (-1, 0),  # Haut
    (1, 0),   # Bas
    (0, -1),  # Gauche
    (0, 1),   # Droite
    (-1, -1), # Diagonale haut-gauche
    (-1, 1),  # Diagonale haut-droite
    (1, -1),  # Diagonale bas-gauche
    (1, 1),   # Diagonale bas-droite
]


def normalize_text(text: str, strip_accents: bool = True) -> str:
    """Normalise une chaîne (majuscules, sans espaces superflus, sans accents)."""
    cleaned = text.strip().upper()
    if strip_accents:
        cleaned = "".join(
            ch for ch in unicodedata.normalize("NFKD", cleaned)
            if not unicodedata.combining(ch)
        )
    return cleaned


def normalize_grid(grid: list[list[str]], strip_accents: bool = True) -> list[list[str]]:
    """Normalise toutes les cases d'une grille N x M."""
    return [
        [normalize_text(cell, strip_accents=strip_accents) for cell in row]
        for row in grid
    ]


def _place_word_in_grid(
    grid: list[list[str]],
    word: str,
    start_row: int,
    start_col: int,
    dr: int,
    dc: int,
) -> bool:
    """Place un mot dans la grille si l'espace le permet et sans conflit de lettres."""
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    end_row = start_row + dr * (len(word) - 1)
    end_col = start_col + dc * (len(word) - 1)

    if not (0 <= end_row < rows and 0 <= end_col < cols):
        return False

    for i, ch in enumerate(word):
        r = start_row + dr * i
        c = start_col + dc * i
        if grid[r][c] not in ("", ch):
            return False

    for i, ch in enumerate(word):
        r = start_row + dr * i
        c = start_col + dc * i
        grid[r][c] = ch

    return True


def get_large_dataset(
    rows: int = 20,
    cols: int = 20,
    seed: int = 42,
    strip_accents: bool = True,
    custom_words: list[str] | None = None,
) -> dict:
    """
    Génère une grille 20x20 stable (basée sur le seed) et retourne la liste des mots à tester.
    Modifier ou remplacer un mot dans custom_words ne change pas la grille.
    """
    rng = random.Random(seed)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    grid = [["" for _ in range(cols)] for _ in range(rows)]

    # Mots ancrés dans la grille fixe (ne pas modifier si vous voulez garder la même grille)
    fixed_placements = [
        ("ALGORITHME", 1, 2, 0, 1),      # Horizontal droite
        ("HEURISTIQUE", 4, 15, 1, 0),    # Vertical bas
        ("DIAGONALE", 2, 3, 1, 1),       # Diagonale bas-droite
        ("GRAPHE", 16, 12, 0, -1),       # Horizontal gauche
        ("MATRICE", 14, 2, -1, 1),       # Diagonale haut-droite
        ("OPTIMISATION", 18, 1, -1, 0),  # Vertical haut
        ("RECHERCHE", 10, 19, 1, -1),     # Diagonale bas-gauche
        ("CHELLES", 7, 6, -1, -1),       # Diagonale haut-gauche
    ]

    for raw_w, r, c, dr, dc in fixed_placements:
        w = normalize_text(raw_w, strip_accents=strip_accents)
        _place_word_in_grid(grid, w, r, c, dr, dc)

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "":
                grid[r][c] = rng.choice(alphabet)

    if custom_words is None:
        raw_words = [
            "ALGORITHME",
            "HEURISTIQUE",
            "DIAGONALE",
            "GRAPHE",
            "MATRICE",
            "OPTIMISATION",
            "RECHERCHE",
            "CHELLES",
            "INEXISTANT",
            "FANTOME",
            "QUASAR",
        ]
    else:
        raw_words = custom_words

    words = [normalize_text(w, strip_accents=strip_accents) for w in raw_words]

    return {
        "name": f"Grille_{rows}x{cols}_Test",
        "grid": normalize_grid(grid, strip_accents=strip_accents),
        "words": words,
        "directions": DIRECTIONS_8,
    }


def is_valid_path(grid: list[list[str]], word: str, path: list[tuple[int, int]]) -> bool:
    """Vérifie qu'un chemin correspond bien au mot dans la grille sans réutiliser de case."""
    target = normalize_text(word)
    if not target or len(path) != len(target):
        return False

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    seen = set()

    for idx, pos in enumerate(path):
        if not (isinstance(pos, tuple) and len(pos) == 2):
            return False
        r, c = pos
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        if (r, c) in seen:
            return False
        if grid[r][c] != target[idx]:
            return False
        seen.add((r, c))

    return True


def render_grid_with_paths(grid: list[list[str]], paths: list[list[tuple[int, int]]]) -> str:
    """Retourne une seule représentation texte de la grille mettant en avant tous les chemins."""
    highlighted = set()
    for path in paths:
        for pos in path:
            highlighted.add(pos)

    lines = []
    for r, row in enumerate(grid):
        formatted_cells = []
        for c, cell in enumerate(row):
            if (r, c) in highlighted:
                formatted_cells.append(f"[{cell}]")
            else:
                formatted_cells.append(f" {cell} ")
        lines.append(" ".join(formatted_cells))

    return "\n".join(lines)