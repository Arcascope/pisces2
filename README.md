# pisces2

Sleep classification from wrist-worn accelerometer data.

## What is pisces2?

Pisces2 is a Python library for multi-class sleep staging from wrist-worn accelerometry and derived features. It provides a robust harness for cross validation that splits at the subject level. We published findings in Sleep Advances using this code.

This library provides a suite of model architectures (LSTM, Transformer, Random Forest, Logistic Regression, and more), a configuration-driven experiment system, and cross-validation tooling for evaluating model performance across multiple datasets. 

Experiments are defined in JSON, run from the command line, and produce structured results with optional live plotting.

> **Sleep-stage classes:** PSG scores Wake, N1, N2, N3, and REM. `pisces2` collapses these into four classes:  
> **0=Wake**,  
> **1=Light** (N1+N2),  
> **2=Deep** (N3),  
> **3=REM**  
>See `PSG_CLASS_TO_NAME` in `src/pisces2/constants.py`.

## Installation

**Requires Python == 3.12.**

We recommend creating a virtual environment:

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you're on a Mac with Apple Silicon, you may need to install `tensorflow-metal` separately to use the GPU. See the [TensorFlow Mac installation instructions](https://developer.apple.com/metal/tensorflow-plugin/) for details.

### Docker container
---
We provide a recommended container recipe using a TensorFlow image from Google on NVIDIA NGC. Build it with `scripts/build_docker.sh` and run it with `./local_docker.sh /path/to/data`.

`local_docker.sh` will land you at a command line inside the Docker, with `$PWD` set to a copy of this directory inside the container at `/home/ubuntu/workspace/` (path internal to Docker). You can follow the rest of these directions verbatim inside the container.
> **Note:** TensorFlow has compatibility issues with NVIDIA Blackwell GPUs (50-series). If you have one, we recommend using Docker with an . 

## Quick Start
After installing `pisces2` (or from inside the Docker) you can do a basic check by running the following. This will use an activity proxy (frequency sum) and logistic regression type model for LOO cross validation on the SleepAccel (`walch_et_al`) dataset. The results will appear in `results/logreg-smoke-test`.

```shell
python run_config.py \
    -pc config/processing/frequency_sum.json \
    -mc config/models/logreg.json \
    -cvc config/cv/tr_h_test_h.json \
    -tc config/training/default.json \
    -extn logreg-smoke-test
```

## Running All Experiments

To reproduce all results from scratch (5+ hours depending on hardware):

```shell
./start_here.sh
```

This deletes all cached data and results, then re-runs every experiment. Intermediate data is stored in `./feature_cache/` and results in `./results/`.

At the end, that script runs:
```shell
./make_all_plots.sh
```
to generate all figures. This creates or overwrites `./final_figures/`. It is safe to run while training is still in progress.

## Configuration

Experiments are defined by four configuration sections:

| Section | Purpose |
|---------|---------|
| `model_config` | Model architecture and hyperparameters (architecture name, input/output lengths, etc.) |
| `cv_config` | Cross-validation setup (train/test datasets, CV type, number of folds) |
| `training_config` | Training hyperparameters (learning rate, epochs, batch size, seed) |
| `processing_config` | Data preprocessing pipeline (feature extraction type) |

You can either provide these separately as JSON files using arguments to `run_config.py`, or combined with `run_config.py -j path/to/combined.json`.

Example experiment config, in the combined format:

```json
combined_config.json
---
{
  "processing_config": { 
    "type": "frequency_sum" 
  },
  "model_config": {
    "name": "logreg",
    "window": 99,
    "num_classes": 2,
    "x_length": 3000,
    "y_length": 1500
  },
  "cv_config": {
    "run_extn": "sk-LogReg-tr-healthy",
    "training_sets": ["walch_et_al"],
    "testing_sets": ["walch_et_al", "dreamt"],
    "cv_type": "LOO"
  },
  "training_config": { "run_seed": 123 }
}
```

It is equivalent to pass in this as `-j combined_config.json`, or separately specify each like
```
python run_config.py \
  --model-config logreg_99.json \
  ...
```
where
```json
logreg_99.json
---
{
    "name": "logreg",
    "window": 99,
    "num_classes": 2,
    "x_length": 3000,
    "y_length": 1500
}
```


## Datasets

Pisces2 expects datasets in `data/<dataset_name>/` directories. The following public datasets are supported:

1. **SleepAccel (Walch et al.)**: [PhysioNet](https://physionet.org/content/sleep-accel/1.0.0/) -- unpack into `data/walch_et_al/`
2. **DREAMT**: [PhysioNet](https://physionet.org/content/dreamt/2.1.0/) -- unpack into `data/dreamt/`
3. **SleepAccel-Clinical**: Unpack into `data/hf_cleaned/`
4. **Weaver et al**: not publicly available at this time. To run experiments without it, remove `"weaver"` from the `testing_sets` in `config/cv/*_hdw_*.json`.

Each dataset directory should contain per-subject subdirectories with accelerometer CSVs and PSG label files. See `DataSetObject` in `src/pisces2/data_sets/` for the expected format.

## Available Models

| Config key | Model | Description |
|------------|-------|-------------|
| `logreg` | Logistic Regression | Sliding-window sklearn LogReg with StandardScaler |
| `lstm` | LocalGlobalLSTM | Two-stage LSTM with local and global attention |
| `etc` / `easy_to_classify_*` | EasyToClassifyWake | Threshold-based wake classifier |
| `rf` / `random_forest` | Random Forest | Sklearn or YDF random forest |
| `transformer` | Transformer | Multi-head attention transformer |
| `2path` | TwoPathSleepModel | Two-path convolutional model |
| `trunet` | SpectralUNetTransformer | Spectral U-Net with transformer blocks |
| `tpca` | TimePCAClassifier | Time-domain PCA + Gaussian process |
| `pca_forest` | PCAForestModel | PCA + Random Forest ensemble |

## Adding a New Model

See [Adding a New Model](src/pisces2/models/docs/AddingANewModel.md) for a guide on implementing and registering new model architectures.

## Saving and Loading Models

`CVModel` instances can be saved and loaded using `.savez()` and `.loadz()`. Model files use the `.pisces` extension -- a zip archive with this structure:

```
 metadata.json
 weights/
     model.keras   (or model.pkl, etc.)
```

`metadata.json` contains the model class, config, and training state:

```json
{
  "version": "2.0",
  "model_class": "LocalGlobalLSTM",
  "config_class": "LocalGlobalLSTMConfig",
  "config": { "..." : "..." },
  "backend": "keras",
  "is_trained": true
}
```

To load any saved model:

```python
from pisces2.models import load_model
model = load_model("path/to/model.pisces")
```

## Feature Cache Inspection

Two scripts help inspect and compare cached feature files in `feature_cache/`.

### `feature_cache_plot.py` — visual inspection

Plots a spectrogram (or per-feature lines if F < 5) and a PSG hypnogram for each matched file:

```shell
python scripts/feature_cache_plot.py "feature_cache/nufft/32.0Hz/dreamt_*.npz"
python scripts/feature_cache_plot.py "feature_cache/nufft/32.0Hz/*.npz" \
                             "feature_cache/spectrogram/32.0Hz/*.npz"
```

Outputs go to `feature_cache/plots/<original-relative-path>/<stem>.png`.

To visually compare two feature sets side-by-side (spectrogram A, log-power diff, spectrogram B, PSG), use `-d`:

```shell
python scripts/feature_cache_plot.py -d "feature_cache/nufft/32.0Hz/*.npz" \
                                "feature_cache/spectrogram/32.0Hz/*.npz"
```

Files are matched by stem. Output goes to `feature_cache/plots/diff/<labelA>_vs_<labelB>/`.

### `feature_stats.py` — numerical summary

Prints per-file and aggregate statistics (mean, std, min, max) for a set of files:

```shell
python scripts/feature_stats.py "feature_cache/nufft/32.0Hz/dreamt_*.npz"
```

To compare two sets and get per-subject ratio statistics (masked to entries where both arrays exceed a floor):

```shell
python scripts/feature_stats.py -d "feature_cache/nufft/32.0Hz/*.npz" \
                           "feature_cache/spectrogram/32.0Hz/*.npz"

# adjust the near-zero mask threshold (default 1e-10)
python scripts/feature_stats.py -d ... --floor 1e-8
```


## License

MIT -- see [LICENSE](LICENSE).
