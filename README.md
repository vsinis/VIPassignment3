# VIP Assignment 3: Photometric stereo

Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)

Group solution for the third mandatory assignment in Vision and Image Processing. The assignment text is in `assignment3.pdf`.

## Setup

You need Python 3.10 or newer (`python --version`; on some systems the command is `python3`).

1. Clone the repository:

   ```sh
   git clone git@github.com:vsinis/VIPassignment3.git
   # or, without an SSH key on GitHub:
   git clone https://github.com/vsinis/VIPassignment3.git
   cd VIPassignment3
   ```

2. Create a virtual environment, activate it and install the packages:

   ```sh
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

Activate the environment again (step 2, second line) in each new terminal before running code.

## Files

- `assignment3.py`: the solution, a marimo notebook with one section per task
- `ps_utils.py`: helper functions provided with the assignment (reading data, RANSAC, normal field smoothing, integration to depth, surface display)
- `beethoven_run.py`: the example provided with the assignment, a Woodham reconstruction of Beethoven; run it with `python beethoven_run.py`
- `data/`: the six datasets from Absalon (`Beethoven`, `mat_vase`, `shiny_vase`, `shiny_vase2`, `Buddha`, `face`)
- `figures/`: figures saved by the code for the report

`ps_utils.display_surface` uses mayavi if it is installed and falls back to matplotlib otherwise; mayavi is not in `requirements.txt`.

## The notebook

The solution goes in `assignment3.py`, a [marimo](https://docs.marimo.io/) notebook. Marimo saves notebooks as plain Python, so git diffs and merges work as for any other code.

With the environment activated:

- `marimo edit assignment3.py` opens it for editing in the browser; the terminal prints the address if no browser tab opens. Stop the server with Ctrl+C.
- `marimo run assignment3.py` shows it as a read-only app.
- `python assignment3.py` runs every cell as a script, which is the main file for reproducing the results.

Cells rerun automatically when a cell they depend on changes. A variable can be defined in only one cell; names starting with `_` stay local to their cell.

To use the environment from an editor, select the interpreter at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Working together

- Run `git pull --rebase` before you start and before you push. Commit small changes and push often.
- Each person works on their own section in `assignment3.py`. The shared setup cells are changed only after telling the others.
- Edit `report.tex` only in Overleaf, never locally. Overleaf syncs with this repository through its GitHub menu: pull there before writing and push when done.
- Save every figure used in the report to `figures/` with `plt.savefig` and commit it, so Overleaf can include it after a pull.
- Work directly on `main`.

## Adding a package

Add it to `requirements.txt` with a minimum version, such as `pandas>=2.0`, and commit the file; the others run `pip install -r requirements.txt` again.

Installed packages: numpy, scipy, matplotlib, marimo, plotly (for the interactive 3D view).
