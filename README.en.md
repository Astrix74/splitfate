# splitfate · Cell fate prediction

[中文](README.md) · [Data guide](benches/README.md) · [Scoring details](docs/method.md) (guides in Chinese)

**How much can a cell tell us about the kinds of cells its descendants will become?**

After a cell divides, researchers split its descendants between two culture wells and let them grow independently. The descendants of one ancestor form a **clone**. If sister cells in different wells become the same cell type more often than unrelated cells do, their shared history already tells us something about their fate. Where they differ, later events or chance may have played a part.

splitfate is a framework for evaluating cell fate predictions. It compares outcomes across wells to estimate the best score we could achieve if we knew everything about each clone at the split. It then scores methods on those same clones and measures the gap to that **ceiling**.

## A scorecard from mouse blood cells

The [LARRY study](benches/larry/README.md) tracked descendants using inherited tags called barcodes. Researchers measured gene expression, or how active each gene was, on day 2. Could those measurements predict the mix of mature blood cell types collected on days 4 and 6?

Here’s an excerpt from the terminal report for the [307 clones with early measurements and outcomes in both wells](benches/larry/results/culture.json).

```text
  Ceiling  68.0    95% interval  [62.7, 72.9]

  Entry     Score  95% interval  0                                    100   Gap
  Early cells only - train on early features and known outcomes
  logistic   38.4  [32.4, 44.1]  ███████████████▒▒▒▒▒▒▒▒▒▒▒▒·············  29.6
  forest     35.6  [31.2, 40.1]  ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒·············  32.4

  Late cells available - only those without barcodes
  walk       14.3  [10.1, 18.0]  ██████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒·············  53.7
  walk_fit   34.2  [28.8, 39.4]  ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒·············  33.8

  █ Predicted   ▒ Missed (gap)   · Uncertain 32.0 points
```

Logistic regression (`logistic`) estimates the probability of each fate from early gene expression. It scored **38.4 points** against a **68.0-point ceiling**, leaving a **29.6-point gap**. Points measure the reduction in prediction error. They don’t tell you the percentage of cells classified correctly.

## Run from source

splitfate runs from source for now. You’ll need git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12 or newer.

```sh
git clone https://github.com/Astrix74/splitfate.git && cd splitfate
uv sync --locked
uv run splitfate check benches/quickstart/study.toml --lang en
uv run splitfate run benches/quickstart/study.toml --lang en --no-learning-curve --html --out out/clones-en
```

The [120 simulated clones](benches/quickstart/README.md) come with the source. You can check the data and score the models without downloading either experiment. Scores appear in the terminal by default. With `--html`, the entire study is also saved to `out/clones-en/report.html` for offline reading. Press `P` to present, use the arrow keys or space to turn pages, press `F` to toggle full screen and `Esc` to return to your reading position. Study questions and labels keep their original language.

## What the three LARRY experiments tell us

**[Split wells](benches/larry/results/culture.json) · How much did the early measurements capture?** For 193 of the 307 clones above, researchers sampled just one cell on day 2. Its sisters kept growing. The 29.6-point gap for logistic regression could reflect limits of the model, too little training data or information the measurements missed.

**[Transplantation](benches/larry/results/transplant.json) · Did sisters still share a fate in different mice?** On day 9, the 56 clones gave a ceiling of 54.8 points with a 95% interval of [40.3, 67.4]. Too few clones had measurements before transplantation to score models. The clones and selection criteria differed from the culture experiment, so we can’t conclude that the ceiling is lower in living animals.

**[Cytokines](benches/larry/results/cytokines.json) · What happens when the signals that guide cell growth and development change?** On day 6, agreement beyond chance was 62.1 points between G-CSF and M-CSF and 25.6 between M-CSF and the full cocktail. Fates were more alike in the first comparison, but the two comparisons involved different sets of clones. We can’t attribute the entire difference to the signals.

**[Published methods](benches/larry/results/methods.json) · How close do they get to the ceiling?** CellRank, CoSpar and optimal transport infer fate from cell states. On the split-well clones above, they scored 19 to 23 points out of the box, clearly ahead of the random walk at 10.7. After calibration on training clones they reached 33 to 35, indistinguishable from the calibrated walk and still below logistic regression. To fit in memory, the three methods and this walk all used the same sample of 9,000 cells. We tested these three methods with default settings only on the LARRY split-well question. That comparison can’t establish a general ranking.

The [study guide](benches/larry/README.md) covers maturation, score differences between methods, a correction to the row order in the public transplant files and instructions for reproducing the results.

## Does early expression predict fate in another lab?

We used day 2.5 gene expression from [CellTag-multi](benches/celltag/README.md) to predict the mix of mature blood cell types in two cultures on day 5. Across [382 clones with early measurements and outcomes in both cultures](benches/celltag/results/culture.json), the ceiling was **48.2 points** with an interval of [40.5, 55.4]. Logistic regression scored **29.4** and the random forest **28.2**. Both captured some of the signal. The studies used different sampling times, barcodes and selection criteria, so a lower ceiling alone doesn’t imply weaker models or more random cell fates.

## Do descendants of the same human melanoma cell reach the same state after treatment?

[FateMap](benches/fatemap/README.md) split descendants of the same clone between two cultures. If we draw one descendant from each, do their expression states match? We defined six states per experiment using reference cells with no barcode meeting the count threshold. The ceiling measures agreement beyond chance, in points. Brackets show 95% intervals from resampling clones.

| Experiment | Paired clones | Mean subtracted (original rule) | Mean retained |
|---|---:|---:|---:|
| [FM01 · WM989 with vemurafenib](benches/fatemap/results/wm989.json) | 77 | 59.2 [47.9, 69.5] | 43.0 [32.5, 52.5] |
| [FM05 · WM983B with vemurafenib](benches/fatemap/results/wm983b.json) | 313 | 23.4 [16.4, 29.9] | 33.2 [25.2, 41.0] |
| [FM06 · WM989 without drug](benches/fatemap/results/untreated.json) | 2,057 | 30.8 [28.0, 33.4] | 29.7 [26.9, 32.3] |

**Neither 23.4 nor 33.2 points settles the question for FM05.** Subtracting each culture’s reference mean assumes the two reference populations have similar compositions. FM05 violated that assumption. A check added after we saw the results showed that subtraction moved two initially similar populations of descendants apart. Comparing individual genes avoids this step. The FM05 ceiling was 45.2 points for MLANA and −0.8 for ACTA2.

The reference set matters too. Using only cells with no barcode reads gave 58.9 points for FM01 and 1.7 for FM05. All paired descendants in FM06 fell into one state. We adopted the reference set above after seeing this result. Cells with multiple qualifying barcodes were excluded from fitting and scoring. With the original reference set, FM05 still scored only 2.6 points when we retained the means. Why the two reference sets differ so much remains unclear.

[Goyal et al.](https://doi.org/10.1038/s41586-023-06342-8) compared whole populations of descendants and concluded that the type of resistance was largely determined before treatment. Two similar populations can each contain several states, so two draws can disagree. These scores cannot tell us what fraction of cells had a predetermined fate. Only clones that survived and were detected in both cultures qualified. FM01 and FM06 shared no barcodes, so these comparisons cannot predict a clone’s outcome from untreated relatives or establish a drug effect.

## Bring your own data

**Already have an h5ad file?** Run `uv run splitfate init data/culture.h5ad --lang en` to see the values and missing counts in each `obs` column and the coordinates in `obsm`. The command selects a column only when it finds a unique match. It prints a command to complete if anything is missing. For example, use day 2 principal components to predict cell types on days 4 and 6.

```sh
uv run splitfate init data/culture.h5ad --clone clone_id --day time --type cell_type --branch well --start-days 2 --fate-days 4 6 --features X_pca --lang en
uv run splitfate run data/study.toml --out out/culture --lang en
```

`init` creates and checks `study.toml` next to the data. Before scoring, review why cells share a start (`same_start`), what the branches share (`shared`), day mappings and missing labels. Use `--out other.toml` if the file already exists. Omit `--start-days` and `--features` to estimate only the ceiling. For CSV or gzipped CSV, use the same command with the name of the accompanying `.npz` file for features.

Set `coordinates` at the top of the configuration. Use `"unbarcoded"` for coordinates fitted on unbarcoded cells only, `"early"` for early cells only, `"all"` for all cells, or `"fixed"` for coordinates supplied by a pretrained model, external reference or simulation formula. With `"all"` or no setting, prediction questions warn that scores may be inflated. This does not affect the ceiling.

To run [optimal transport, CellRank or CoSpar](methods/README.md), first run `uv run splitfate export data/study.toml --out data/standard --lang en`, then pass `data/standard/study.toml` to the method script.

**Start with a small table.** Try estimating the ceiling for four clones. Create a folder named `out/example/` and save this **lineage table** there as `cells.csv`, with one row per cell. The first three clones have the same outcome in both wells. The fourth has different outcomes.

```csv
cell,clone,day,type,well
c1,g1,6,A,1
c2,g1,6,A,2
c3,g2,6,A,1
c4,g2,6,A,2
c5,g3,6,B,1
c6,g3,6,B,2
c7,g4,6,A,1
c8,g4,6,B,2
```

Save this as `study.toml` in the same folder. Put study settings above `[[questions]]`. Below it, specify when to measure outcomes, which column identifies the branches and what the wells share.

```toml
name = "Split wells"
same_start = "Cells with the same barcode share an ancestor."
cells = "cells.csv"

[[questions]]
key = "fate"
name = "Cell type on day 6"
question = "How much of the day 6 cell type was determined before the split?"
shared = "Cells from each clone grew together before the split."
fate_days = [6]
branch = "well"
```

```sh
uv run splitfate check out/example/study.toml --lang en
uv run splitfate run out/example/study.toml --lang en --out out/mine
```

The ceiling is **57.1 points**. With just four clones, expect a small-sample warning. Use these columns for your own data.

| Column | What to record |
|---|---|
| `cell`, `clone` | Unique cell ID and clone ID. Leave `clone` blank if no barcode was detected. |
| `day`, `type` | Sampling day and cell type. Leave unknown types blank. |
| `well` | Culture well. For transplants, set `branch` to the column with the mouse ID. |

To compare models, include early cells in the table. As in the [sample study](benches/quickstart/study.toml), add `features = "features.npz"` at the top level and `start_days = [2]` under `[[questions]]`. The NumPy file contains a string array `cell` of shape `(n_cells,)` listing every table ID exactly once, and a floating-point array `values` of shape `(n_cells, n_features)`. Row `i` belongs to `cell[i]`. Fit the expression coordinates using only cells without detected barcodes.

If you already have cell measurements and annotations in AnnData, import `cells_from_anndata` and use the last line. To try the whole example, start Python with `uv run --with anndata==0.13.5 python` and paste the block.

```python
import pandas as pd
from anndata import AnnData
from splitfate import cells_from_anndata

obs = pd.read_csv("benches/quickstart/cells.csv.gz", dtype=str, keep_default_na=False)
adata = AnnData(obs=obs.set_index("cell"))
cells = cells_from_anndata(adata, clone="clone", day="day", type="type", columns=["well"])
```

Pass `cells` to [`Study`](docs/design.md#102-模块之间的约定). To include coordinates from `adata.obsm["X_pca"]`, add `features="X_pca"` to the conversion call.

Already have early features by clone and outcomes by well? You can supply [two tables](benches/README.md#两张通用表) directly.

## Submit a method

Keep each clone out of the training data used to predict it. No method may use barcoded late cells. If you submit a table, you’re responsible for these checks because splitfate can’t verify how you made it.

**One row per clone.** Export the splits. In each round, hold out one fold of clones at a time and train on the other folds. Average each clone’s predictions across rounds. The second command scores the [example table](benches/quickstart/predictions.csv), with `group` followed by one probability column per fate.

```sh
uv run splitfate split benches/quickstart/study.toml --lang en --out out/splits-en.csv
uv run splitfate run benches/quickstart/study.toml --lang en --predictions trial=benches/quickstart/predictions.csv --no-learning-curve --out out/trial-en
```

**One row per early cell.** Use `--fates` to submit probabilities for all early cells in training and evaluation clones. splitfate averages them within each clone. It also scores a version calibrated on training clones, which adjusts the probabilities to better match observed frequencies. See the [method scripts](methods/README.md).

**Train a model in splitfate.** Start `uv run python` and paste this example. Each fold gets a fresh decision tree that learns to predict cell type proportions from early features.

```python
from functools import partial

from sklearn.tree import DecisionTreeRegressor
from splitfate import load_study, run_study, show

study = load_study("benches/quickstart/study.toml")
tree = partial(DecisionTreeRegressor, max_depth=3, random_state=0)
result = run_study(study, models={"tree": tree}, learning_curve=False)
show(result, lang="en")
```

Your model needs `fit(X, Y, weight)` and `predict(X)`. Each row represents one early cell. Weights give each clone equal influence. Return probabilities in the same class order as the proportions in `Y`. For numeric outcomes both arrays hold one value per row.

## Read the scorecard

- **Start with the scale.** Always predicting the overall mix earns zero on average. For numeric outcomes the reference is the population mean. A negative score is worse than that reference. A perfect forecast earns 100.
- **Look at the inputs.** A random forest (`forest`) combines many decision trees. A random walk (`walk`) follows links between similar cells until it reaches a mature type. `walk_fit` calibrates these probabilities on training clones. In both LARRY and CellTag-multi, even the early models indirectly used late expression because the coordinates were fitted on unbarcoded cells from all days.
- **Check the interval for the difference.** Each resample draws whole clones and scores every method on the same draw. The 95% intervals reflect sampling variability and exclude variation from retraining. If the interval for a difference crosses zero, the comparison can’t separate the methods.

## Limits

The ceiling assumes that branches grow independently after the split under interchangeable conditions. It depends on the experiment. Measured expression alone may never reach it. Sampling error can occasionally put a score slightly above the estimated ceiling.

The uncertain part can include differences already present among sisters at the split, sampling noise and labeling errors. A score across clones can’t settle one cell’s fate. Descendant counts are unsuitable outcomes because every extra cell allocated to one well leaves one fewer for the other.

## How we check the estimates

We test splitfate on problems with known answers. `uv run splitfate demo --lang en --out out/demo` simulates [1,500 clones](docs/design.md#91-模拟克隆每个数字都有标准答案) from fixed rules and scores them like real data. The rules imply a ceiling of 55.7 points. This sample gives 56.6 with a 95% interval of [53.2, 59.9]. The best possible score from early expression is 38.9, and logistic regression reached 38.9.

In the [grid world](docs/design.md#92-小世界每个数字都有标准答案), we can calculate the exact ceiling for predicting a robot’s region after 16 steps. Two independent walks per start give 37.2 points, 1.6 below the exact 38.8.

The [chaotic system](docs/design.md#93-混沌系统起点可以随意复制) uses more repeats as a cross-check. At time 1.5, two runs per start give 95.5 points and 24 runs per start on a separate sample give 95.7, a difference of 0.2 points. Rounding differences across machines can change the trajectories slightly.

## Related work

[Weinreb and colleagues](https://doi.org/10.1126/science.aaw3381) used sister cells to show that early gene expression missed some fate biases. splitfate puts the ceiling and model scores on a common scale and estimates uncertainty in the gap.

Neutrophils and monocytes are two types of white blood cell. [Section 4 of the fatescore paper](https://arxiv.org/html/2611.36326v1#S4) uses AUROC to measure how well predictions rank neutrophil-dominated clones above monocyte-dominated ones. A classifier using day 2 expression and the cells’ original sorted population reached 0.87. The random walk reached 0.81. Logistic regression also outscored the walk on our [`myeloid` task](benches/larry/results/culture.json). The [selection criteria and metrics differ](benches/larry/README.md#与-fatescore-对照), so only the ordering is comparable.

[FateMultiplicity](https://arxiv.org/html/2610.11185v1) uses the accuracy of predicting one clone member from the others as a reference. We compare probability forecasts with a ceiling corrected for chance agreement.

<details>
<summary>Where the ceiling and scores come from</summary>

For cell types, the ceiling accounts for chance agreement as in Fleiss’ kappa, with a small-sample correction. The Brier skill score measures how much a probability forecast reduces squared error relative to the overall mix. For numeric outcomes with equal numbers of branches per clone and one observation per branch, the ceiling equals ICC(1), a measure of within-group similarity. See the [derivations](docs/method.md#与已有工作的关系).

[Brain-Score](https://brain-score.readthedocs.io/en/latest/modules/benchmarks.html) assigns a ceiling to each benchmark. [Work on repeated experiments](https://arxiv.org/abs/2612.35243) shows how the ceiling depends on shared conditions. [Missing heritability](https://pmc.ncbi.nlm.nih.gov/articles/PMC2831613/) is the gap between genetic effects estimated from family studies and the part explained by known variants. Studies of [paired responses](https://arxiv.org/abs/2402.08733) and [higher-order calibration](https://arxiv.org/abs/2412.18808) ask how to separate random variation from gaps in a model’s knowledge.

</details>

## Citation

Use [CITATION.cff](CITATION.cff) and include the commit you ran. For LARRY, also cite the [original study](https://doi.org/10.1126/science.aaw3381). For CellTag-multi, cite the [paper and data sources](benches/celltag/README.md#数据来源与许可). The code is licensed under [Apache-2.0](LICENSE). See [how to contribute](CONTRIBUTING.md).
