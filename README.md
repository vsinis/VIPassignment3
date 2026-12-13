# VIP Assignment 3: Photometric stereo

Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)

`assignment3.py` is the main file. It reproduces the results and figures in the report and has one section per dataset: Beethoven, mat_vase, shiny_vase, shiny_vase2, Buddha and face. It is a [marimo](https://docs.marimo.io/) notebook stored as plain Python.

## Install

Python 3.10 or newer is needed. From this folder:

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Required libraries, as in `requirements.txt`: numpy, scipy, matplotlib, marimo, plotly.

## Run

With the environment activated:

- `python assignment3.py` runs everything as a script. It saves the figures to `figures/` and prints the numbers used in the report.
- `marimo run assignment3.py` opens it in the browser with the text and all figures. Stop it with Ctrl+C.
- `marimo edit assignment3.py` opens the same notebook for editing, with the code visible.

## Files

- `assignment3.py`: the code
- `assignment3_notebook.pdf`: the notebook exported to PDF, with code, text and results
- `ps_utils.py`: the helper functions provided with the assignment
- `beethoven_run.py`: the example provided with the assignment
- `data/`: the six datasets from Absalon
- `figures/`: the figures saved by the code
- `requirements.txt`: the required libraries
- `pyproject.toml`: a marimo setting that raises the output size limit, so that all figures are shown
