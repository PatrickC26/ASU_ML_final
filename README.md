# Forest Cover Classification with Ensemble Learning (UCI Covertype)

End-to-end machine learning pipeline on the **UCI Forest Covertype** dataset ($N = 581{,}012$ 30m $\times$ 30m forest cells, 54 raw cartographic features, 7 cover types), covering exploratory data analysis (EDA), domain-informed preprocessing, heterogeneous ensemble learning, and post-processing.

## Project Structure

- [src/config.py](src/config.py) — Schema, USFS ELU soil taxonomic codes, and paths
- [src/data_utils.py](src/data_utils.py) — Memory-efficient dataset loading and one-hot decoding
- [src/eda.py](src/eda.py) — Integrity checks, ordering artifact detection, distributions, correlations, and ecological cross-tabs
- [src/preprocessing.py](src/preprocessing.py) — Stratified 70/15/15 splitting, 20 domain-engineered features (`CovertypeFeatureEngineer`), and `PowerTransformer` + `StandardScaler` linear pipeline
- [src/postprocessing.py](src/postprocessing.py) — Temperature scaling, per-class multiplier tuning, ECE/reliability analysis, selective prediction curves, and error analysis
- [src/train_and_evaluate.py](src/train_and_evaluate.py) — Full baseline, boosting/bagging, stacking meta-learner, and post-processing experiment runner
- [tests/test_pipeline.py](tests/test_pipeline.py) — Unit tests for preprocessing and post-processing components

## How to Run

```bash
# Run unit tests
pytest -v tests/test_pipeline.py

# Run Exploratory Data Analysis
python3 -m src.eda

# Run Full Training, Ensembling, and Post-Processing Pipeline
python3 -m src.train_and_evaluate
```

Generated tables and figures are written to `outputs/reports/` and `outputs/figures/`.
