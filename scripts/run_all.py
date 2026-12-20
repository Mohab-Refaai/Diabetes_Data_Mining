"""One-command reproduction: rebuild the notebook, execute every cell,
save the executed notebook (with outputs) and then build the PDF report.

    python scripts/run_all.py            # notebook + report
    python scripts/run_all.py --no-report
"""
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "Diabetes_Data_Mining.ipynb"


def main():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebook.py")], check=True)
    nb = nbformat.read(NB, as_version=4)
    t = time.time()
    try:
        NotebookClient(nb, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(NB.parent)}}).execute()
    except Exception as exc:  # CellExecutionError: keep the partial notebook for inspection
        nbformat.write(nb, NB)
        msg = str(exc)
        print("NOTEBOOK FAILED:\n", msg[:300], "\n...\n", msg[-1500:])
        sys.exit(1)
    nbformat.write(nb, NB)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
              if o.get("output_type") == "error"]
    print(f"Executed {sum(c.cell_type == 'code' for c in nb.cells)} code cells in {time.time() - t:.0f}s, "
          f"errors: {len(errors)}")
    if errors:
        sys.exit(1)
    if "--no-report" not in sys.argv:
        subprocess.run([sys.executable, str(ROOT / "report" / "build_report.py")], check=True)


if __name__ == "__main__":
    main()
