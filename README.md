# Forest Cover Classification with Ensemble Learning (UCI Covertype)

RAS 585 Machine Learning and Artificial Intelligence, Final Project, Team 1.

Find up to date github rep on (https://github.com/PatrickC26/ASU_ML_final)

**Task.** Predict the forest cover type (7 classes) of a 30 m × 30 m cell in the Roosevelt National Forest from 54 cartographic features.

**Main investigation.** Compare bagging, random forests, AdaBoost and gradient boosting on predictive performance, computation and feature importance.

| Role | Models |
|---|---|
| Assigned methods | Bagging, Random Forest, AdaBoost, Gradient Boosting (LightGBM, XGBoost, scikit-learn HistGB) |
| Baselines | Logistic regression, single decision tree |
| Secondary | Extra Trees, soft voting, stacking, calibration, threshold tuning, selective prediction |

## Software

- Python 3.12
- [uv](https://docs.astral.sh/uv/) for environments and dependencies
- Libraries are declared in [pyproject.toml](pyproject.toml) and pinned in [uv.lock](uv.lock). [requirements.txt](requirements.txt) is exported from the lock file.

```bash
uv sync                      # create .venv with the pinned versions
```

Without uv:

```bash
python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

After changing dependencies, regenerate the export:

```bash
uv lock && uv export --no-hashes --format requirements-txt -o requirements.txt
```

## Data

- **Source:** UCI Machine Learning Repository, *Covertype*, <https://archive.ics.uci.edu/dataset/31/covertype> (DOI [10.24432/C50K5N](https://doi.org/10.24432/C50K5N)).
- **Included copy:** `data/covtype.data.gz` (581,012 rows, no header, 54 features plus the label) and `data/covtype.info` (data dictionary). Nothing needs downloading.
- **To retrieve it again:** download the archive from the page above and copy `covtype.data.gz` and `covtype.info` into `data/`.
- **Copyright notice** (from `covtype.info`): "Reuse of this database is unlimited with retention of copyright notice for Jock A. Blackard and Colorado State University."

## File organization

```
data/                       dataset and data dictionary
docs/                       project guideline; report and slides go here
src/
  __init__.py               shared CPU thread budget
  config.py                 schema, soil codes, paths
  data_utils.py             data loading and one-hot decoding
  eda.py                    integrity checks and exploratory figures
  preprocessing.py          stratified split, feature engineering, linear-model scaling
  models.py                 model definitions and hyperparameter grids
  train_and_evaluate.py     main experiment
  analysis.py               feature importance, ensemble-size curves, bootstrap, plots
  spatial.py                leave-one-wilderness-area-out experiment
  error_analysis.py         per-class F1 and confusions for every model
  report_figures.py         report and slide figures, drawn from the saved CSVs
  postprocessing.py         metrics, calibration, thresholds, error analysis
tests/test_pipeline.py      unit tests
outputs/figures, reports    generated figures and tables
outputs/models              per-model checkpoints (not committed)
```

## Execution order

Run from the repository root.

```bash
uv run pytest                              # 1. unit tests (seconds)
uv run python -m src.eda                   # 2. exploratory analysis (about a minute)
uv run python -m src.train_and_evaluate    # 3. tuning, evaluation, figures (hours)
uv run python -m src.spatial               # 4. spatial holdout; needs step 3
uv run python -m src.error_analysis        # 5. per-class errors, all models; needs step 3 (about 10 minutes)
uv run python -m src.report_figures        # 6. report/slide figures; needs steps 3-5 (seconds)
```

Options:

- `--sample 20000` (steps 3 and 4): quick check on a subsample. Results go to `outputs/sample_20000/`, so the full-data results are never overwritten.
- `--resume` (step 3): reuse finished models from `outputs/models/`. A saved model is refitted automatically when its search grid, the feature columns, `COVTYPE_N_JOBS` or the model/preprocessing code has changed. Timings of reused models come from the earlier run.
- `COVTYPE_N_JOBS` (default 16): CPU threads given to every model.

## Experimental design

- Stratified 70 / 15 / 15 train / validation / test split, seed 42.
- Learned preprocessing is fit on training data only.
- Hyperparameters are chosen by **validation macro-F1** from the small grids in `src/models.py`. All trials are saved to `tuning_results.csv`.
- LightGBM, XGBoost and HistGB early-stop on an internal 10% of the training data. They therefore fit on 90% of it, while the other methods use all of it.
- Ensemble weights, temperature and class multipliers are fit on validation data. Test data is only used for reporting.
- The weighted soft vote and the stacking model are scored on validation out-of-fold (5 folds), so the best ensemble is picked on rows its combiner was not fitted on.
- 95% intervals come from 2,000 bootstrap resamples of the test set.

### Reading the computation results

- `fit_seconds` is the time for the selected setting only, not the whole search. `predict_seconds` is for the test set.
- All models get the same thread budget, but AdaBoost and the single tree cannot use more than one thread.
- Ensemble times include the sum of their members' times.
- Times depend on the machine and its load.

### Reading the feature importances

- `*_native` columns are each library's own measure (impurity decrease or total split gain). Compare rankings within a method, not values across methods. HistGB has none.
- `*_permutation` columns are the drop in validation macro-F1 when a feature is shuffled (10,000 rows, 3 repeats). They are comparable across methods, but correlated features (such as elevation and the features derived from it) share credit and can each look less important.

## Outputs

| File (in `outputs/reports/`) | Contents |
|---|---|
| `model_comparison.csv` | validation and test metrics, fit and predict time |
| `tuning_results.csv`, `best_params.json` | hyperparameter search |
| `bootstrap_intervals.csv` | 95% intervals and paired macro-F1 differences |
| `feature_importances.csv` | native and permutation importance per method |
| `ensemble_size_curves.csv` | validation scores against number of trees or rounds |
| `spatial_holdout.csv` | leave-one-area-out results |
| `per_class_all_models.csv`, `top_confusions_all_models.csv` | per-class F1 (with 95% intervals) and top confusions for every model |
| `per_class_postprocessing.csv`, `top_confusions_raw/post.csv`, `selective_prediction.csv` | stacked-ensemble error analysis and post-processing |
| `eda_*` | exploratory analysis |

## Limitations of the design

- Neighbouring cells are strongly related, so a random split places near-duplicates of test cells in training. Random-split scores describe filling gaps in a mapped area, not predicting a new area. See the spatial holdout.
- The spatial holdout has only four areas with very different class mixes, and its settings were chosen on the random split.
- The hyperparameter grids are small.

## References and acknowledgements

- Blackard, J. A. and Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture*, 24(3), 131–151.
- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Freund, Y. and Schapire, R. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55, 119–139.
- Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29, 1189–1232.
- Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.
- AI assistance (Claude Code) was used to help write the code, to draft and edit the LaTex report and to check numbers; the team reviewed the results and text.

## Team contributions

| Member | Contribution |
|---|---|
| Yanru (Patrick) Chen | Create first version of the project, including data analysis and model setup. Contributed to the presentation. |
| Gwen Eging | Interpreted results, and helped validate data on the slides. Contributed to the presentation and proofed slides. Converted the team's LaTeX results into an editable Google Doc, fixed the table and figure formatting, grammer and edited the text for clarity and readability. |
| Hunter Flechsig | Audited the repository against the project guideline and directed the gap-fixing work (bagging and AdaBoost, validation-set tuning, feature importance, timing, bootstrap intervals, spatial holdout, per-class error analysis for all models); reviewed the slide deck and report for statistical accuracy; presented the results section (performance, computation, ensemble size, feature importance). Implementation used AI assistance (Claude Code). |
| Bradley Pollock | Interpreted results, validated data. Wrote multiple slides on the presentation, slipped in multiple tree puns, and proofed edited slides. |
| Dominick Trusko | Interpreted results, validated data. Contributed to the presentation. |
