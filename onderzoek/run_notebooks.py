"""
Voert notebooks uit zonder VS Code of Jupyter, bv. op de achtergrond:
python run_notebooks.py 05a_achtergrondvarianten 05b_baseline

De uitgevoerde notebooks (met uitvoer en figuren) komen in uitvoer/<naam>.uitgevoerd.ipynb,
de voortgang in uitvoer/status.txt. De notebooks in notebooks/ zelf blijven ongewijzigd.
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

BASIS_MAP = Path(__file__).resolve().parent
NOTEBOOKS_MAP = BASIS_MAP / "notebooks"
UITVOER_MAP = BASIS_MAP / "uitvoer"


def log(tekst):
    print(f"[{time.strftime('%H:%M:%S')}] {tekst}", flush=True)


def na_cel(cell, cell_index, **_):
    for uitvoer in cell.get("outputs", []):
        if uitvoer.get("output_type") == "stream":
            print(uitvoer["text"], end="", flush=True)
        elif uitvoer.get("output_type") == "error":
            print("\n".join(uitvoer.get("traceback", [])), flush=True)
    log(f"cel {cell_index} klaar")


def voer_uit(naam):
    notebook = nbformat.read(NOTEBOOKS_MAP / f"{naam}.ipynb", as_version=4)
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOKS_MAP)}})
    client.on_cell_executed = na_cel
    start = time.time()
    log(f"start {naam}")
    try:
        client.execute()
    finally:
        nbformat.write(notebook, UITVOER_MAP / f"{naam}.uitgevoerd.ipynb")
    log(f"klaar {naam} na {(time.time() - start) / 60:.1f} min")


def main(namen):
    UITVOER_MAP.mkdir(exist_ok=True)
    for naam in namen:
        voer_uit(naam)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        sys.exit("Gebruik: python run_notebooks.py <notebook zonder .ipynb> [...]")
    main(sys.argv[1:])
