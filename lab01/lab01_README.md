# Lab 01 — Environment Setup: Anaconda, Jupyter Notebook and Git

Setting up the core toolchain used throughout the course, plus a first look at a real dataset and at Git branching.

## What's in this lab
- Installed Anaconda and created an `ai-lab` conda environment (Python 3.11), registered as the Jupyter kernel used across all labs in this repo.
- Installed and configured Git.
- Loaded the Titanic dataset (891 rows x 15 columns) directly from a URL and inspected it: found missing values in `deck` (77.2%), `age` (19.9%), and `embarked` (0.2%), and identified `parch` as the column with the highest variability (coefficient of variation = 2.112) — relevant for models sensitive to raw numeric scale (k-NN, SVM, gradient descent).
- Practiced Git branching: made commits on `lab01/exercises` and `lab01/homework`, merged both into `main`.

## Home assignment
`inspect.py` — a reusable `inspect(path_or_url)` function that prints a compact report (shape, dtypes, missing counts/percentages, numeric summary) for any CSV. Tested on Titanic and Iris; full output in `inspect_output.txt`.

## Files
- `lab01_setup.ipynb` — main notebook
- `inspect.py` / `inspect_output.txt` — home assignment
- `screenshots/` — setup screenshots
- `report.md` — full write-up, including the `git log --oneline --graph --all` output

See [report.md](./report.md) for full technical detail.
