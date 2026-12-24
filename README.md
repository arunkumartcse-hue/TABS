# TABS — Paper 1 implementation (Google Colab)

Trust-aware, breach-aware barrier scheduling (TABS) for hybrid static–mobile wireless sensor networks.
These files reproduce every experiment, figure and table of the manuscript for *Ad Hoc Networks* (Elsevier).

## Files

| File | What it does | Run time on free Colab CPU |
|---|---|---|
| `01_TABS_Experiments.ipynb` | Writes the simulator (`tabs_sim.py`) to Drive and runs experiments E0–E14. Results are saved as CSV files. | Quick test: about 1–2 min. Full run: about 15–30 min |
| `02_TABS_Figures_and_Statistics.ipynb` | Reads the CSV files and makes Figs. 4–14 (vector PDF), tables (CSV and LaTeX), Wilcoxon signed-rank tests with Holm correction, the Section 6 diagnostics (detection delay, stand-in contention) and a zip of all outputs. | About 2 min |
| `03_TABS_Schematics.ipynb` | Draws the method schematics, Figs. 1–3 (PDF and 600-dpi PNG). Needs no results. | Under 1 min |
| `tabs_sim.py` | The simulator as a plain Python file, for reading or running outside Colab. Notebook 1 already contains the same code, so you do not need to upload this file. | – |

## How to run

1. Upload the three `.ipynb` files to Google Drive, or open them directly at colab.research.google.com (File → Upload notebook).
2. **Notebook 1.** In the first code cell, set `QUICK_TEST = False` for the paper run (keep `True` for a 2-minute check first). Choose Runtime → Run all and allow Drive access when asked.
   - Results go to `MyDrive/TABS_Paper1/results/full/` (or `results/quick/`).
   - The notebook resumes: if the Colab session disconnects, open it again and Run all. Finished runs are skipped.
   - To start a full run from scratch, delete `MyDrive/TABS_Paper1/results/full/` first.
3. **Notebook 2.** Set `QUICK_TEST` to the same value as in notebook 1, then Run all.
   - Figures: `MyDrive/TABS_Paper1/figures/full/` (PDF, sized to Elsevier's 90 mm and 190 mm widths, with a caption file for each).
   - Tables and statistics: `MyDrive/TABS_Paper1/tables/full/`.
   - Everything is also zipped as `MyDrive/TABS_Paper1_outputs_full.zip`.
4. **Notebook 3.** Run all. Schematics go to `MyDrive/TABS_Paper1/figures/schematics/`.

No packages need to be installed: Colab already has NumPy, SciPy, pandas, NetworkX and Matplotlib.

## Experiments in notebook 1

| ID | Varies | Purpose |
|---|---|---|
| E0 | default setting, 50 networks | Main comparison and ablations (Table 4, Fig. 5) |
| E1 | number of static sensors, no attack, no mobiles | Validation against the optimal maximum-flow bound (Fig. 4) |
| E2 | number of static sensors | Density (Fig. 7) |
| E3 | fraction of compromised sensors | Attack strength (Fig. 8) |
| E4 | mobile speed | Breach time (Fig. 9) |
| E5 | number of mobile sensors | Mobile budget (Fig. 10) |
| E6 | suspicion threshold θ | Sensitivity (Fig. 11) |
| E7a–d | true drop probability, battery drain, on–off start, test crossings | Robustness to attack variants (Fig. 12) |
| E8 | deployment pattern | Robustness to non-uniform deployment (table) |
| E9 | network size at constant density | Scalability (Fig. 14) |
| E10 | – | Trust traces (Fig. 6) |
| E11 | forgetting factor of the trust evidence | Table 5 |
| E12a, E12b | extra baseline MOB-TRUST at the default setting and versus the compromised fraction | Table 4, Figs. 5 and 8 |
| E13a–c | travel energy per metre, mobile battery, planner cost per mobile post | Fig. 13 |
| E14 | minimal mobile count on boundary edges, default setting | Section 6.7 check |

Every scheme is run on the same networks with the same random test crossings, so all comparisons are paired by network. The file `results/full/run_info.json` records the code hash, library versions and default parameters of the run.

## Contents of this repository

- `results/full/`: raw per-network results of every experiment (CSV) and `run_info.json`.
- `tables/full/`: summary tables, Wilcoxon signed-rank tests with Holm correction and the Section 6 diagnostics.
- `figures/full/` and `figures/schematics/`: the figures of the manuscript as vector PDF.

All experiments (E0–E14) were run on the free Google Colab CPU runtime (Intel Xeon at 2.20 GHz, two virtual cores, 12.7 GiB of memory).
Every scheme is evaluated on the same seeded networks, so the experiments can be repeated exactly with the notebooks.

## Citation

If you use this code, please cite the accompanying article (details will be added after publication).
