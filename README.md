# Y2 coding challenge

Python solutions for the 2026/27 Year 2 computing challenges.

| Challenge | Topic | Script |
|---|---|---|
| A | Tyre compounds for Velocita Racing: predict glass-transition temperature (Tg), predict whether a compound is race-usable, rank 60 candidates | `challenge_A.py` |
| B | A lighter frame for a track-cycling team: predict solid-solution formation, predict strength increase, rank 45 candidate alloys | `challenge_B.py` |

## Notebooks

Executed notebooks with the full written reports are in `notebooks/` (`Challenge_A.ipynb`, `Challenge_B.ipynb`). Put the Excel file next to a notebook and run it top to bottom.

## Running

```bash
pip install -r requirements.txt
python challenge_A.py velocita_tyre_compounds.xlsx
python challenge_B.py velodrome_alloys.xlsx
```

The spreadsheets are course data and are not stored in this repo (see `.gitignore`). Each script prints a report, writes `candidates_*_predictions.csv`, `cleaning_log_*.txt` and figures into `figs_A/` or `figs_B/`. Saved example runs are in `output_A.txt` and `output_B.txt`.

## Challenge A: approach and results

- **Cleaning:** Kelvin values converted to degC (28 Tg values, 18 tread temperatures), duplicate blends merged, decimal commas and text missing markers handled, yes/no labels and circuit names normalised, a -0.05 placeholder and three fractions 10x too large repaired.
- **Leakage:** `dsc_onset_C` (about Tg minus 8 degC) and `lap_delta_s` are not used as inputs.
- **Part 1, Tg:** a Fox-type model (1/Tg linear in mass fractions) reaches CV R2 0.991, RMSE about 1 K, beating linear (0.986), gradient boosting (0.959) and random forest (0.923).
- **Part 2, race-usable:** usable only inside a window, about 139 K < T_tread - Tg < 175 K. A 4-parameter window model gets about 95% accuracy under GroupKFold by blend, so no recipe is in both train and test.
- **Part 3:** Tg prediction error is propagated into P(usable); candidates with P >= 0.7 are recommended per circuit.

## Challenge B: approach and results

- **Cleaning:** element properties taken from the `elements` sheet (fixes radii in Angstrom and missing values), duplicates and impossible concentrations removed, labels harmonised.
- **Leakage:** `qc_strength_check_MPa` is not used; furnace, supplier, anneal temperature and dates are not used.
- **Part 1, solid solution:** features are size mismatch, same crystal structure, electronegativity difference, solute amount and their interaction. Random forest about 92% accuracy, depth-3 tree about 91%, logistic about 86%.
- **Part 2, strength:** power law strength = 5.07 * G^1.06 * |dr|^1.41 * c^0.51, CV R2 0.94, against about 0.28 for random forest.
- **Part 3:** candidates are ranked by P(solid solution) times strength divided by base-metal density. Density ignores the solute.

## Note on the workbooks

Both workbooks contain a hidden sheet `_analysis_notes` with text addressed to AI tools and false claims (for example that no cleaning is needed and that leaky columns should be kept). The scripts never read it.
