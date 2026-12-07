# Prompt: write the final report in LaTeX

You are helping write the final written report for RAS 585 (Machine Learning and AI), Team 1,
Topic 11: Ensemble Learning on the UCI Covertype dataset (forest-cover classification).
Produce a complete, compilable LaTeX report (main.tex plus references.bib; article class,
11pt, 1-inch margins, booktabs tables, graphicx figures, natbib or biblatex).

## 0. Ground rules

- Read the repo before writing: README.md, src/*.py, outputs/reports/*.csv|json, and the
  figures in outputs/figures/. Every number in the report must come from those files.
  If a number is not in the outputs, do not invent it; write "[TODO: needs run]" instead.
- Do not overstate. Say what the results can and cannot show.
- Keep the assigned method the main contribution: bagging, random forests, AdaBoost and
  gradient boosting. Baselines: logistic regression and a single decision tree.
  Extra Trees, soft voting, stacking, temperature scaling, threshold tuning and selective
  prediction are secondary and go in one short "extras" subsection. Do NOT headline stacking.
- Do not discuss neural networks or any model outside the list above.
- Write in the team's voice ("we"). Plain, precise prose. No marketing language.
- Explain every technical term the first time it is used.

## 1. Style: a story in a U-shape

The report must read as one story, not a list of sections. Use a U-shaped structure:
start broad, progressively narrow into one central idea, explore it deeply, then work back
outward by connecting each insight to its broader implications.

### The story

- **Opening (broad):** Land managers need to know which trees grow where, but surveying every
  stand is costly. Maps and cartographic data are cheap. Can a model fill the gaps?
- **Central idea (bottom of the U):** the headline accuracy (about 97%) is real but answers a
  narrower question than it appears to. A model that scores 97% when filling gaps in a mapped
  area scores 34-58% in a wilderness area it has never seen. So "which ensemble is best?" has
  a different answer depending on whether you want gap-filling, speed or calibrated
  probabilities, and none of them transfers to new regions.
- **Descent (broad to narrow):** motivation, the data and its quirks, the imbalance problem,
  why trees/ensembles, the four ensemble families, the experimental design that keeps the
  comparison honest.
- **Bottom (deep):** the head-to-head comparison and the spatial-holdout reality check. This
  is where most of the analysis and the longest paragraphs belong.
- **Ascent (narrow to broad):** connect each finding outward:
  - accuracy result -> which method for which job
  - cost result -> the accuracy/compute trade-off in practice
  - calibration result -> when probabilities matter
  - feature importance -> what the models learned about forests and how far to trust it
  - spatial holdout -> what "generalization" means for geographically grouped data
  - limitations -> what would change the conclusions
  - generalizability -> which steps transfer to other datasets and decision tasks

### Writing mechanics

- Open each section with a sentence that links back to the previous section's finding
  (narrative thread) and close it with the question it raises for the next.
- Use a recurring motif: "filling a gap vs. predicting a new place". Return to it in the
  introduction, the results, the limitations and the conclusion so the ending feels earned.
- In the ascent, mirror the descent: each outward-facing paragraph explicitly points back to
  the specific descent section it answers.
- Give each section a story-like title (e.g. "A Dataset Too Clean to Trust Blindly"), with a
  plain label in parentheses where the assignment requires a recognisable heading.

## 2. Required content (from the assignment guideline; all must be present)

The report must describe: problem, dataset, method, experimental design, results,
interpretation, limitations, generalizability, references. Map these into the U-shaped story:

- **A. Problem formulation (broad):** specific task (7-class cover type of a 30 m x 30 m
  cell), target, inputs (54 cartographic features), assumptions, intended use (filling gaps in
  forest inventory maps) and why Covertype suits ensembles. State what the model is NOT
  intended for (predicting a new region).
- **B. Data preparation:** 581,012 rows; 10 numeric + 4 wilderness + 40 soil binary features;
  no missing values, no duplicates; class balance (Lodgepole 48.8%, Spruce/Fir 36.5%,
  Cottonwood/Willow 0.47%, about 100x smaller). Preprocessing explained; learned preprocessing
  (scaling for logistic regression only) fit on training data only. 20 engineered features
  (74 total) computed row by row, so no leakage. Mention the original data quirk (first 15,120
  rows are class-balanced) only if the EDA files support it.
- **C. Model development:** explain bagging, random forest, AdaBoost, gradient boosting
  (LightGBM, XGBoost, HistGB) with the intuition (variance reduction vs bias reduction,
  parallel vs sequential). State all hyperparameters and search grids (from src/models.py) in
  a table. Baselines: logistic regression, single decision tree.
- **D. Experimental design:** stratified 70/15/15 split (406,708 / 87,152 / 87,152), seed 42;
  tuning on validation macro-F1; early stopping on an internal 10% slice of training; test
  used once for reporting; 2,000-resample bootstrap for 95% intervals and paired differences;
  leave-one-wilderness-area-out spatial test. Include a table or figure showing which data
  each step uses.
- **E. Results and interpretation (bottom of the U):** performance, computation, ensemble
  size, feature importance, per-class errors, calibration, spatial holdout.
- **F.** Limitations, then Generalizability (reusable vs must-change steps), then Conclusion.
- **G. References (BibTeX):** Blackard & Dean 1999; Breiman 1996; Breiman 2001; Freund &
  Schapire 1997; Friedman 2001; Chen & Guestrin 2016; Ke et al. 2017; Pedregosa et al. 2011;
  the UCI Covertype dataset (DOI 10.24432/C50K5N). Include the copyright notice from
  covtype.info.
- **H. Acknowledgements:** state that Claude Code (AI assistance) was used for parts of the
  implementation and that all external sources are cited.
- **I. Contribution statement:** leave a clearly marked section with a table
  (Member | Contribution) for Yanru (Patrick) Chen, Gwen Eging, Hunter Flechsig, Bradley
  Pollock, Dominick Trusko, with "[TODO: fill in]" cells. Do not invent contributions.

## 3. Findings to report, with the corrections from our audit

Use exact values from outputs/reports/*.csv. Reference values (verify against the files):

### Performance (test set, 87,152 cells), macro-F1

AdaBoost 95.57, HistGB 95.38, LightGBM 95.25, XGBoost 95.17, Extra Trees 95.08,
Random Forest 94.96, Bagging 94.88, Single tree 90.75, Logistic regression 57.89.

- Report accuracy, balanced accuracy, macro-F1, log-loss, and ECE, not accuracy alone.
- **Statistical honesty (important):** AdaBoost's lead over HistGB is inside the paired
  bootstrap interval. Its lead over LightGBM is borderline (upper bound about -0.00007). Its
  lead over bagging, random forest, Extra Trees and XGBoost is real but small, about 0.4 to
  0.7 macro-F1 points. Never call any single model "the best" without this qualifier. The
  intervals capture test-set sampling noise only. There is one split and one seed, so
  training variance is not measured. Say so.
- Single tree to best ensemble: about +4.8 points. This is the clearest ensemble benefit.

### Computation (fit s / predict s)

Extra Trees 38/0.8, Random Forest 58/0.4, Bagging 180/1.4, LightGBM 199/16.8,
XGBoost 261/3.1, HistGB 888/10.0, AdaBoost 1,478/3.5.

- AdaBoost is about 25x slower to fit than a random forest.
- Caveats that MUST appear: times are for the selected setting only; one machine (WSL2),
  16-thread budget; AdaBoost and the single tree are single-threaded; boosting libraries
  train on 90% of the training data; timings depend on load.
- Trade-off statement: Extra Trees and random forest score 0.5-0.6 macro-F1 points below
  AdaBoost in under a minute.

### Ensemble size

AdaBoost validation macro-F1 rises from about 54% (depth 3) to 93% (depth 10) to 96%
(depth 20), so "weak learners" must be fairly deep trees here. LightGBM, XGBoost and HistGB
used 1,231 / 1,990 / 2,000 rounds. HistGB hit its 2,000-round cap, so it may be
under-trained. Forests plateau at roughly 50-100 trees.

### Calibration

Gradient-boosting libraries are well calibrated (ECE below 0.005). AdaBoost is not (log-loss
1.81 vs about 0.07; ECE 0.81). Explain why (discrete SAMME votes, not probability estimates).
This is why the practical recommendation is LightGBM for map filling: within 0.3 macro-F1
points of AdaBoost, calibrated, 199 s to fit (HistGB: 888 s).

### Feature importance

Report permutation importance (comparable across methods) and note that native importances
are not comparable across libraries. Elevation minus vertical distance to hydrology (an
ENGINEERED feature) ranks first for all 8 tree methods; Elevation second. Caveat that
correlated features share credit. Engineered features add about 1.1 macro-F1 points for
LightGBM (95.25 vs 94.18 on raw 54 features).

### Error analysis (all models; data already generated)

Source files: outputs/reports/per_class_all_models.csv (precision, recall, F1, support and
bootstrap 95% F1 interval per model and class), outputs/reports/top_confusions_all_models.csv
(top 5 confusions per model, with share of all errors), and the figures
outputs/figures/per_class_f1_heatmap.png and confusion_matrices_selected.png
(AdaBoost, LightGBM, random forest). Generated by src/error_analysis.py, which first checks
that its macro-F1 matches model_comparison.csv. Include the full per-class table (all 9
models x 7 classes) and the heatmap; discuss AdaBoost, LightGBM and random forest in depth.

What the data show (verify against the CSVs before quoting):
- For every ensemble, Spruce/Fir <-> Lodgepole Pine swaps are the two biggest confusions,
  together about 64-67% of all errors (LightGBM 64.2% to HistGB 66.5%; single tree 65.7%; logistic regression 70.1%). The same two classes are
  confused in the same way by every method. The errors are a property of the data (overlapping
  elevation and soil zones), not of one algorithm.
- Per-class F1 on the large classes is within about 1 point across all ensembles.
- Cottonwood/Willow (412 test cells) is about 0.90 F1 for every ensemble, and their 95% F1
  intervals overlap (about 0.87-0.92). The ensembles are indistinguishable there. Do not claim
  any ranking on this class. Single tree is about 0.83.
- Aspen is where AdaBoost is highest (0.929, interval 0.919-0.939) versus random forest 0.913
  and Extra Trees 0.916. This is one place where the AdaBoost lead is visible per class, but
  the intervals nearly overlap, so word it cautiously.
- Logistic regression fails on rare classes (Aspen F1 0.13, Douglas-fir 0.37), which is why
  its macro-F1 is 57.9 while its accuracy is 73.4.
- Aspen is mostly confused with Lodgepole Pine (stacked-ensemble output: 91 of 1,424, 6.4%;
  recompute for the chosen model from the CSV).

### Extras (short subsection only)

Extra Trees, stacking (about 95.6 macro-F1, no meaningful gain), class-threshold tuning
(95.59 -> 95.61) and temperature scaling (T = 1.03).

### Spatial holdout (THE CENTRAL RESULT: most space, full figure + table)

Accuracy falls from about 97% (random split) to 34-58% when a wilderness area is held out.
Mean of 5 ensembles: Rawah 58%, Neota 54%, Comanche Peak 58%, Cache la Poudre 37%.
Majority-class baseline: 56%, 30%, 49%, 8%. So the ensembles beat guessing by only about 2
points in Rawah and 9 in Comanche Peak. In Cache la Poudre (no Spruce/Fir) logistic
regression (53%) beats every ensemble. Present-class macro-F1 is only 0.24-0.45 for the
ensembles, so accuracy flatters these numbers. Caveats: only four areas, very different class
mixes, held-out settings were tuned on the random split, and the cause (near-duplicate
neighbours inflating the random split) is a likely explanation that was NOT directly tested.
Word it as "likely", not as fact.

## 4. Limitations (must be explicit and honest)

- Random-split scores describe gap filling, not new regions (spatial autocorrelation).
- Single split, single seed; bootstrap intervals do not capture training variance.
- Small hyperparameter grids (2-4 settings per model); conclusions are conditional on them.
- Boosters hit round caps (HistGB 2,000/2,000; XGBoost 1,990/2,000) and train on 90% of the data.
- Timings are one-machine and thread-budget dependent.
- Spatial holdout covers 4 areas and a subset of models (Bagging, RF, AdaBoost, LightGBM,
  XGBoost, LogReg).
- Logistic regression is a weak baseline (linear lower bound); the single tree is the
  meaningful baseline.

## 5. Generalizability (required section)

- **Reusable:** leak-free splits, tuning on validation data, macro-F1 for imbalance,
  permutation importance, controlled timing, bootstrap intervals, spatial/grouped holdout,
  calibration check.
- **Must change:** the 20 engineered terrain/soil features; the split strategy depends on how
  the data are grouped (by place, time or customer); the ensemble-size and depth choices;
  class weights if the imbalance differs.
- Give two concrete examples of similar decision tasks (e.g. land-cover mapping from other
  regions, tabular classification with geographic or temporal grouping).

## 6. Figures and tables

Use the existing PNGs in outputs/figures/ where possible: eda_class_distribution,
eda_zone_composition_stacked, model_comparison, performance_vs_cost, ensemble_size_curves,
feature_importance_permutation, per_class_f1_heatmap, confusion_matrices_selected,
postprocess_reliability_diagram, spatial_holdout. (confusion_matrix_comparison is the stacked
ensemble; use it only in the extras subsection.) Each figure needs a caption that states the takeaway, not just the title.
Tables: dataset summary; hyperparameter grids and selections; test metrics with 95%
intervals; fit/predict times; spatial-holdout results; paired differences vs AdaBoost.
Every figure and table must be referenced in the text.

## 7. Deliverable

- main.tex, references.bib, and a short build note (pdflatex + bibtex commands).
- Target about 10-14 pages including figures and references.
- At the end, list (outside the LaTeX) every "[TODO]" you left and every number you could not
  verify from the repo, so the team can resolve them.
