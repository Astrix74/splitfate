# splitfate · Cell fate prediction

[中文](README.md) · [Overview](docs/overview.md) · [Studies](docs/research/README.md) · [Code guide](docs/code/README.md) · [Specifications](docs/specs/README.md) (guides in Chinese)

**How much can a cell tell us about the kinds of cells its descendants will become?**

After a cell divides, researchers split its descendants between two culture wells and let them grow independently. The descendants of one ancestor form a **clone**. If sister cells in different wells become the same cell type more often than unrelated cells do, their shared history already tells us something about their fate. Where they differ, later events or chance may have played a part.

splitfate evaluates [cell fate predictions only](docs/decisions/scope.md). It compares outcomes across wells to estimate the best score we could achieve if we knew everything about each clone at the split. It then scores methods on those same clones and measures the gap to that **ceiling**.

## A scorecard from mouse blood cells

The [LARRY study](docs/research/larry.md) tracked descendants using inherited tags called barcodes. Researchers measured gene expression, or how active each gene was, on day 2. Could those measurements predict the mix of mature blood cell types collected on days 4 and 6?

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

splitfate runs from source. You’ll need git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12 or newer.

```sh
git clone https://github.com/Astrix74/splitfate.git && cd splitfate
uv sync --locked
uv run splitfate check benches/quickstart/study.en.toml --lang en
uv run splitfate run benches/quickstart/study.en.toml --lang en --no-learning-curve --view both --out out/clones-en
```

The [120 simulated clones](benches/quickstart/README.md) ship with the source. No experiment downloads are needed, and the run takes about 15 seconds on an M1 Pro. Continuous integration runs all tests on Linux and macOS. Windows is untested. Choose `--view terminal|web|both`. The default is `terminal`. The last two require `--out` and save `report.html` there. With interactive standard output the page opens in your browser. Otherwise the command prints its path. Press `P` to present.

Run `uv run --extra figures splitfate figure out/clones-en/study.json --lang en --out out/figures` to export the saved results as PDF and 300 dpi PNG figures.

Pass a trusted model with `--model name=file.py:Class` or export training and test arrays with `split --folds` and submit predictions. [Examples](docs/guides/submit.md)

To call it from your own Python project, run `uv add git+https://github.com/Astrix74/splitfate`, then [submit a model](docs/guides/submit.md).

## Which methods predict fate in two mouse blood cell experiments?

In [LARRY](docs/research/larry.md) and [CellTag-multi](docs/research/celltag.md), we used early gene expression in mouse blood cells to predict the mix of mature cell types in two cultures. Logistic regression and random forests scored above zero and fell short of the ceiling in both experiments. Calibration uses outcomes from training clones to adjust predicted probabilities.

The table shows seed 0. In all [five samples](docs/research/sampling.md), the [three published methods](methods/README.md) outscored the random walk before calibration. The rankings after calibration varied. On LARRY, the interval for calibrated CellRank minus the calibrated walk included zero for seed 0 and stayed above zero for the other four seeds. After reviewing the results, we noticed that none of the three calibrated methods outscored logistic regression in either experiment.

<!-- splitfate:mouse-scores -->

| Score [95% interval] | [LARRY](benches/larry/results/methods.json) | [CellTag-multi](benches/celltag/results/methods.json) |
|:---|---:|---:|
| Starting-state ceiling | 68.0 [62.7, 72.9] | 48.2 [40.5, 55.4] |
| Logistic regression | 38.4 [32.4, 44.1] | 29.4 [22.1, 35.7] |
| Random forest | 35.6 [31.2, 40.1] | 28.2 [22.2, 33.3] |
| Random walk, direct | 10.7 [7.2, 13.6] | -61.8 [-80.9, -47.3] |
| Random walk, calibrated | 32.8 [27.6, 37.7] | 22.6 [16.1, 28.2] |
| CellRank, direct | 22.5 [15.1, 29.5] | 2.6 [-8.0, 11.4] |
| CellRank, calibrated | 34.6 [29.1, 40.1] | 24.3 [17.8, 30.3] |
| CoSpar, direct | 20.9 [13.6, 27.5] | -3.4 [-13.1, 4.8] |
| CoSpar, calibrated | 34.2 [28.8, 39.4] | 21.0 [15.1, 26.3] |
| Optimal transport, direct | 19.1 [12.2, 25.6] | 8.7 [3.0, 14.5] |
| Optimal transport, calibrated | 33.4 [28.3, 38.6] | 23.5 [17.1, 29.3] |

<!-- /splitfate:mouse-scores -->

Compare scores only within a column because each experiment has its own zero point (predicting the overall mix) and ceiling. In each experiment, the four methods that use late cells directly shared a sample of 9,000 cells and used only training clones for calibration. The intervals come from resampling clones and leave out the effect of which cells were sampled, which can be large. On CellTag-multi, the uncalibrated walk scored -20.0 with [all eligible cells](benches/celltag/results/culture.json) and -61.8 with this sample. The report excerpt at the top of this page also uses all eligible cells, so its LARRY walk scores differ from the table. The human melanoma experiments had no usable early measurements, so we could estimate only the ceiling.

## What makes predictions more accurate?

**Measuring one more early cell per clone helped. Changing how the inputs are scaled sometimes helped a little. A neural network brought no additional improvement.**

- **Sister-cell network.** We trained a small network using the similarity between early cells of the same clone, locked the rules, and ran it once each on CellTag-multi, STRACK and iEP. It scored 2.0 [0.5, 3.6], 3.0 [1.5, 4.5] and 1.8 [0.4, 3.3] points higher than logistic regression on per-dimension standardized inputs. Against logistic regression with one shared scale, the differences were 0.0 [-1.2, 1.2], 0.4 [-0.6, 1.5] and 0.0 [-1.4, 1.3] points (98.33% intervals). [Full study, in Chinese](docs/research/sister-network.md)
- **Scaling.** With coordinates built from early cells only, giving the built-in logistic regression one shared scale raised its score by about 1 to 2.5 points on four datasets. With the coordinates used for the scores on this page, the gain was 0.3 to 0.8 points on three datasets and could not be distinguished from zero on LARRY. We made these comparisons after seeing the results, so the evidence is weaker. Add `--shared-scale` to `run` to include it in your report.
- **One more early cell.** The gain was 2.2 to 3.6 points on three blood datasets, and it was reproduced on [lung cancer data](docs/research/watermelon.md) whose outcomes we had not seen. [Method, in Chinese](docs/research/dose.md)
- **An earlier network.** In [STRACK](docs/research/strack.md), the estimated ceiling was 37.6 points. Logistic regression scored 13.3 and the fixed neural network scored 13.3, a paired difference of 0.02 [-0.65, 0.79] points (95% interval). This [network](docs/research/network.md) showed no clear advantage on CellTag-multi either.

Download the draft paper by Chen Haibin in [English](https://github.com/Astrix74/splitfate/releases/download/v0.1.0/splitfate-en.pdf) or [Chinese](https://github.com/Astrix74/splitfate/releases/download/v0.1.0/splitfate-zh.pdf). Both versions are [generated from the results in this repository](docs/research/manuscript.md).

## Do descendants of the same human melanoma cell reach the same state after treatment?

[FateMap](docs/research/fatemap.md) split descendants of the same clone between two cultures. If we draw one descendant from each, do their expression states match? We defined six states per experiment using reference cells with no barcode meeting the count threshold. The ceiling measures agreement beyond chance, in points. Brackets show 95% intervals from resampling clones.

| Experiment | Paired clones | Mean subtracted (original rule) | Mean retained |
|---|---:|---:|---:|
| [FM01 · WM989 with vemurafenib](benches/fatemap/results/wm989.json) | 77 | 59.2 [47.9, 69.5] | 43.0 [32.5, 52.5] |
| [FM05 · WM983B with vemurafenib](benches/fatemap/results/wm983b.json) | 313 | 23.4 [16.4, 29.9] | 33.2 [25.2, 41.0] |
| [FM06 · WM989 without drug](benches/fatemap/results/untreated.json) | 2,057 | 30.8 [28.0, 33.4] | 29.7 [26.9, 32.3] |

FM05 is sensitive to how we define cell states. Centering each culture on its reference cells moved the paired clones farther apart. We changed which cells qualified as references after the first analysis. [Both analyses](docs/research/fatemap.md) cover only clones observed in both cultures and cannot establish a drug effect.

## Check the ceiling by hand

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

Expect a **57.1-point ceiling** and a small-sample warning. [Work through the four clones](docs/overview.md).

## Where to go next

- [Read a scorecard](docs/overview.md) or follow the [derivation](docs/method.md).
- [Use your data](docs/guides/data.md) or [submit predictions or a model](docs/guides/submit.md).
- [Reproduce a study](benches/README.md) or [run a published method](methods/README.md).
- [See what each folder holds and trace the code](docs/architecture.md), then [find the specification](docs/specs/README.md).
- [Continue the research](docs/roadmap.md): what is known, which data are still unused, and the next questions (in Chinese).

## Citation

Use [CITATION.cff](CITATION.cff) and include the commit you ran. For LARRY, also cite the [original study](https://doi.org/10.1126/science.aaw3381). For CellTag-multi, cite the [paper and data sources](benches/celltag/README.md#数据来源与许可). For the other datasets, see their [data and publication references](benches/README.md). The code is licensed under [Apache-2.0](LICENSE). See [how to contribute](CONTRIBUTING.md).
