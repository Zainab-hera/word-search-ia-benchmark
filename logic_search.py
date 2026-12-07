"""Adaptateur : branche le moteur logique (mots_meles.py) sur le benchmark."""
import time

from grid_data import normalize_text
from mots_meles import DIRECTIONS, Moteur


def run_logic_on_words(grid, words, strategie="elagage"):
    resultats = []
    for word in words:
        t0 = time.perf_counter()  # construction de la base comprise, comme A*
        moteur = Moteur(grid, strategie)
        mot = normalize_text(word)
        pos = moteur.chercher(mot)
        chemin = []
        if pos:
            i, j, d = pos
            dl, dc = DIRECTIONS[d]
            chemin = [(i + dl * k, j + dc * k) for k in range(len(mot))]
        resultats.append({
            "word": word,
            "found": pos is not None,
            "path": chemin,
            "steps": moteur.unifications,  # unite differente de A*
            "exec_time_ms": (time.perf_counter() - t0) * 1000,
        })
    return resultats
