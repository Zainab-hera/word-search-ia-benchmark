from astar_search import run_astar_on_words
from dfs_search import run_dfs_on_words
from gbfs_search import run_gbfs_on_words
from grid_data import get_large_dataset, is_valid_path, render_grid_with_paths
from logic_search import run_logic_on_words


def build_algorithms_registry() -> dict:
    """
    Registre des algorithmes et variantes disponibles.
    """
    return {
        "DFS (libre)": lambda grid, words, directions: run_dfs_on_words(
            grid, words, directions=directions, fixed_direction=False
        ),
        "DFS (ligne droite)": lambda grid, words, directions: run_dfs_on_words(
            grid, words, directions=directions, fixed_direction=True
        ),
        "Logique (naive)": lambda grid, words, directions: run_logic_on_words(
            grid, words, strategie="naive"
        ),
        "Logique (indexee)": lambda grid, words, directions: run_logic_on_words(
            grid, words, strategie="indexee"
        ),
        "Logique (elagage)": lambda grid, words, directions: run_logic_on_words(
            grid, words, strategie="elagage"
        ),
        "A_Star (directed_bounds)": lambda grid, words, directions: run_astar_on_words(
            grid, words, directions=directions, heuristic_mode="directed_bounds"
        ),
        "A_Star (basic h)": lambda grid, words, directions: run_astar_on_words(
            grid, words, directions=directions, heuristic_mode="basic"
        ),
        "A_Star (h=0)": lambda grid, words, directions: run_astar_on_words(
            grid, words, directions=directions, heuristic_mode="none"
        ),
        "GBFS (directed_bounds)": lambda grid, words, directions: run_gbfs_on_words(
            grid, words, directions=directions, heuristic_mode="directed_bounds"
        ),
        "GBFS (basic h)": lambda grid, words, directions: run_gbfs_on_words(
            grid, words, directions=directions, heuristic_mode="basic"
        ),
        "GBFS (lookahead)": lambda grid, words, directions: run_gbfs_on_words(
            grid, words, directions=directions, heuristic_mode="lookahead"
        ),
        "GBFS (h=0)": lambda grid, words, directions: run_gbfs_on_words(
            grid, words, directions=directions, heuristic_mode="none"
        ),
    }


def main() -> None:
    # Modifiez cette liste librement : la grille 20x20 restera identique.
    mots_a_tester = [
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

    dataset = get_large_dataset(
        rows=20,
        cols=20,
        seed=42,
        strip_accents=True,
        custom_words=mots_a_tester,
    )
    grid = dataset["grid"]
    words = dataset["words"]
    directions = dataset["directions"]

    algorithms = build_algorithms_registry()

    print(f"=== Benchmark : {dataset['name']} ({len(grid)}x{len(grid[0])}) ===")
    print(f"Mots testés : {', '.join(words)}\n")

    summary_rows = []
    shown_visual_grid = False

    for algo_name, runner in algorithms.items():
        word_results = runner(grid, words, directions)

        total_steps = 0
        total_time_ms = 0.0
        found_count = 0
        valid_paths = []
        found_words = []

        print(f"--- Variante / Algorithme : {algo_name} ---")
        for item in word_results:
            valid = (
                is_valid_path(grid, item["word"], item["path"])
                if item["found"]
                else (item["path"] == [])
            )
            if item["found"] and valid:
                found_count += 1
                valid_paths.append(item["path"])
                found_words.append(item["word"])

            total_steps += item["steps"]
            total_time_ms += item["exec_time_ms"]

            print(
                f"  Mot: {item['word']:12s} | found={str(item['found']):5s} | "
                f"valid={str(valid):5s} | steps={item['steps']:5d} | "
                f"temps={item['exec_time_ms']:.3f} ms | path={item['path']}"
            )

        # Affichage unique de la grille globale surlignant tous les mots trouvés
        if valid_paths and not shown_visual_grid:
            print(f"\n  Grille globale des mots trouvés ({', '.join(found_words)}) :")
            for line in render_grid_with_paths(grid, valid_paths).splitlines():
                print(f"    {line}")
            shown_visual_grid = True
        print()

        summary_rows.append({
            "algo": algo_name,
            "found": f"{found_count}/{len(words)}",
            "total_steps": total_steps,
            "total_time_ms": total_time_ms,
        })

    print("=== Tableau comparatif des heuristiques / algorithmes ===")
    print(
        f"{'Variante / Algorithme':28s} | {'Trouvés':8s} | "
        f"{'Total Steps':12s} | {'Temps Total (ms)':16s}"
    )
    print("-" * 76)
    for row in summary_rows:
        print(
            f"{row['algo']:28s} | {row['found']:8s} | "
            f"{row['total_steps']:12d} | {row['total_time_ms']:16.3f}"
        )


if __name__ == "__main__":
    main()