# SemanticAVAS

**Listener-based semantic analysis, target matching and WAV-to-semantic prediction for vehicle warning sounds.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24449522.svg)](https://doi.org/10.5281/zenodo.24449522)

SemanticAVAS groups perceptual ratings by listener and evaluated sound, builds profiles on named semantic scales, and compares those profiles with a user-defined target. The package also includes sound-prototype synthesis and a regression workflow that learns acoustic-to-semantic mappings from paired recordings and listener ratings. Catalogue ranking and prediction use separate evaluation workflows.

**Research software preview · v0.9.1 · Python 3.10–3.13 · MIT**

## Interactive demo

[Open the browser demo on Hugging Face](https://huggingface.co/spaces/bkullukcu/SemanticAVAS). Explore semantic target matching using synthetic listener ratings and illustrative, uncalibrated audio. The demo illustrates selected methods and does not establish independent experimental validation. No installation is required.

## Example: from ratings to a sound choice

![Synthetic semantic stimulus profiles with listener-bootstrap intervals](docs/figures/semantic_profiles.svg)

*Synthetic ratings from 18 simulated listeners. Points show listener-balanced means; whiskers show bootstrap intervals.*

![Synthetic semantic target ranking](docs/figures/target_ranking.svg)

*Four synthetic sound profiles ranked against a two-scale target using a normalized weighted distance.*

Both plots are calculated with [`SemanticAtlas`](src/semanticavas/core.py). Regenerate them with `python examples/make_readme_figures.py`.

## Install and check the package

From the repository root:

```bash
python -m pip install -e .
python examples/quickstart.py
```

The example assembles a small synthetic rating table, ranks its sounds and generates a digital waveform. To run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Work with your own ratings

CSV and NumPy input are supported. The JSON schema specifies rating scales, range, direction, and the participant/stimulus identifier columns.

```bash
semanticavas convert examples/step3_user_data/ratings_wide.csv \
  --schema examples/step3_user_data/schema.json \
  --output-dir example_import

semanticavas rank example_import/ratings.csv \
  --target '{"truck_like":70,"annoying":20}' \
  --scale-ranges '{"truck_like":100,"annoying":100}' \
  --output example_ranking.csv
```

The first command creates a normalized ratings table, a coverage report and a conversion manifest. The second compares the already-evaluated sounds with an illustrative target. [Data import](docs/USER_DATA_IMPORT.md) explains wide and long tables, repeated trials, missing ratings and NPZ inputs.

## The target-matching rule

For stimulus $i$ and semantic dimension $k$, `SemanticAtlas.rank` uses

$$
L_i=\frac{\displaystyle\sum_k w_k\left(\frac{\bar{s}_{ik}-t_k}{r_k}\right)^2}{\displaystyle\sum_k w_k},
$$

where $\bar{s}_{ik}$ denotes the participant-balanced mean rating, $t_k$ the target, $r_k$ the declared scale width and $w_k$ a nonnegative weight. Smaller $L_i$ indicates a closer match within the evaluated catalogue. Bootstrap intervals resample listeners.

Keep the original scale definition for each questionnaire. Cross-study comparisons require an explicit mapping between constructs and rating ranges.

## What is included

- Aggregation of listener ratings and uncertainty summaries.
- Ranking of previously rated sounds and sensitivity to target weights.
- Digital harmonic/noise prototype generation and optional data-analysis adapters.
- WAV-based prediction from listener-scored training sounds, with nested held-out evaluation.
- CSV/NPZ import with explicit scale and identifier checks.

The repository includes generated rating tables and signal examples. For measured listener responses and audio stimuli, use the respective dataset releases and cite their sources. See [Research notes](docs/RESEARCH_NOTES.md) and [FAQ](docs/FAQ.md).

## Reproduce the figures

```bash
python examples/make_readme_figures.py
# Optional LaTeX typesetting, if TeX is installed:
python examples/make_readme_figures.py --latex
```

The script generates both SVGs in `docs/figures/` using its bundled synthetic inputs.

## Citation and license

Software citation: [`CITATION.cff`](CITATION.cff). Code license: [`LICENSE`](LICENSE). Please cite original experimental datasets separately.

## Predict semantic ratings for an unseen WAV

SemanticAVAS can fit a multi-output ridge regression model from sound recordings paired with participant ratings. The predictor uses ten digital-audio descriptors and participant-balanced mean ratings. Model selection and evaluation hold out complete sounds; when `sound_family` is supplied, all sounds from the same family are held out together.

Generate a complete working example with synthetic sounds and rating tables:

```bash
python examples/prediction_demo.py --output-dir prediction_demo_output
```

To train on your own recordings, prepare `manifest.csv` with `stimulus,wav,sound_family` and `ratings.csv` with `participant,stimulus` followed by 0–100 semantic rating columns. WAV paths are interpreted relative to the manifest.

```bash
semanticavas train-predictor \
  --manifest manifest.csv --ratings ratings.csv \
  --scales truck_like annoying \
  --output-dir trained_model

semanticavas predict-wav \
  --model trained_model/semantic_model.npz new_avas.wav \
  --output predictions.csv
```

![Observed and held-out predicted ratings on generated sound prototypes](docs/figures/prediction_validation.svg)

*Synthetic demonstration (16 generated sounds, four held-out sound families). Points compare observed listener means and predictions against a training-mean reference. Reproduce with `python examples/prediction_demo.py` followed by `python examples/plot_prediction_validation.py --table prediction_demo_output/heldout_predictions.csv`.*

Training produces `semantic_model.npz`, `heldout_predictions.csv`, `audio_summary.csv`, and `validation.json`. Prediction reports the estimated rating on each named scale, whether a descriptor exceeds the observed training range, and its distance to the nearest training sound in standardized feature space. The validation report compares held-out mean absolute error against the training-mean baseline and records the 90th-percentile absolute error observed across held-out sounds.

See [WAV prediction](docs/WAV_PREDICTION.md) for data layouts, examples, model interpretation and Python use. The training WAVs and questionnaire scales determine the application domain of the fitted model.

## Prediction methods and validation

The catalogue path ranks sounds already evaluated by listeners. The WAV path
uses paired recordings and listener ratings to estimate semantic scores for
further sounds. Generalization depends on the recording collection. For the
35-sound study, leave-one-sound-out MAE was 13.41 for ridge regression and
13.58 for the training-mean reference. Source-block MAE was 16.39 versus
15.41, respectively. Comparisons with SVR and random forests, input
validation and feature extraction are documented in
[prediction evaluation](docs/PREDICTION_EVALUATION.md).

The catalogue and WAV-ranking APIs use a default scale width of 100 for
0--100 questionnaires. WAV training also accepts explicitly declared rating
bounds (such as 1--5), optional full-recording extraction, and a declared
policy for missing rating cells:

```bash
semanticavas train-predictor --manifest manifest.csv --ratings ratings.csv \
  --scales pleasant --scale-bounds '{"pleasant":[1,5]}' \
  --missing-policy stimulus_mean --full-recording --output-dir fitted
```

These additions are included in v0.9.1. The previous v0.9.0 software archive
remains a separate reference for that earlier source state. The audio descriptors measure
uncalibrated digital signals, not psychoacoustic loudness or calibrated
playback SPL. The synthetic tutorial demonstrates software operation.
