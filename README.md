# pisces2
---

## Quickstart
You'll need Python 3.12 and our 3 data sets to fully reproduce our paper's results. You can find the data sets here:
1. Walch _et al_: [PhysioNet](https://physionet.org/content/sleep-accel/1.0.0/), unpack into `pisces2/data/walch_et_al`
2. DREAMT: [PhysioNet](https://physionet.org/content/dreamt/2.1.0/), unpack into `pisces2/data/dreamt`
3. HF clinical: **TODO**, unpack into `pisces2/data/hf_cleaned`

## Installation
We recommend creating a python virtual environment (`python3 -m venv .venv` with your working dir at `pisces2/`, for example), or use a Docker container. Note that TensorFlow has compatibility issues with NVidia Blackwell GPUs (50-series); if you have one of these GPUs, we recommend using Docker with an appropriate TensorFlow image from NVIDIA NGC (see below).

### Virtual Environment
If you are using a virtual env, activate it with `source .venv/bin/activate` (replacing `.venv/` with the location of your venv). If using Docker, you can proceed to install pisces into the system's python installation. Run this from `pisces2/` to install this package in the Python environment.
```shell
pip install -e .
```
If you're using a Mac with Apple Silicon, you may need to install `tensorflow-metal` TensorFlow separately after this step to use the GPU; see the [TensorFlow Mac installation instructions](https://developer.apple.com/metal/tensorflow-plugin/) for details.

### Docker container (Linus/Windows)
If you are using Docker, you can build a pisces2 container with the dependencies set up by running `./docker/build_docker.sh`. This will create a Docker image tagged `pisces2:latest`. Note that the base container is not compatible with mac GPUs, so we recommend using a virtual environment on Mac.

You can then start and attach to the container with `./docker/local_run.sh`, which mounts the pisces2 directory into the container at `/home/ubuntu/workspace/` and starts a bash shell.

### Google Cloud
If you are using Google Cloud, you can use the `./build_gcp.sh` command line tool to create a Docker image on Google Container Registry with the pisces2 code and dependencies installed. You can then create a VM template with this image configured by running `./gcloud-scripts/make-pisces-vm-template.sh`. Finally, upload the data sets and JSON configurations to a Google Cloud Storage bucket using `./gcloud-scripts/gcloud_data_cp.sh`. This will attempt to upload to a bucket called `pisces-data` in your active project. Edit the script if you want to use a different bucket name.

Once you start a VM instance from the template, you can SSH into it and run the experiments. The dependencies are isolated in a Docker image on the VM. From inside the VM, you can start the container using `/home/<user>/launch_docker.sh`, where `<user>` is your VM username. This will mount the `/home/<user>/workspace/` directory into the container at `/home/pisces/workspace/`.

## Run all experiments and make the figures
If you're using Mac or Linux/Docker, use `fresh_start.sh`.

These scripts will execute `scripts/paper_run_all.py` on the JSON configurations found in `scripts/json-config/` which control training sets, testing sets, cross-validation method (Leave One Out (LOO) or Leave Three Out (L3O)), training outputs directory, and model hyperparameters.

The training pipeline will take the following steps:
1. Use classes from `pisces2.data_sets` to discover the data sets in `pisces2/data/` and load the CSVs into Pandas DataFrames.
2. Apply preprocesssing to resample to 32 Hz, clean, and align these data sets. Per-subject preprocessed data are cached in `pisces2/paper_results/features_cache/*.pkl` to skip this step after it's been done once (since these artifacts do not change between training configurations); these are deleted when you run `paper_run_all.sh` with `clean`.
3. Extract training features including a simple activity count and heart rate from the preprocessed data; the result is a timeseries of features with one sample every 15 seconds.
4. Pad or trim feature time series to have exactly 2048 time stamps; PSG labels are padded to length 1024 since they are reported with a 30 second epoch.
5. After the previous step, we have input training tensors with shape `(B, 2048, 5)` and output tensors of shape `(B, 1024)`. These are saved for later inspection and debugging in `paper_results/LOO-final/training_artifacts/cv_inputs_{run_time}.npz`. See below for instructions on loading and inspecting this data. ***We emphasize that these tensor `.npz` files are outputs of the training, not re-used as inputs on subsequent experimental runs.***
6. Conduct LOO or L3O (see below) cross-validation on the training and testing sets described in the `.json` config files.
7. Makes figures 1 and 2 from the training data section using `scripts/make_all_figures_training_set_section.py` and saves these as `paper_results/figure_1.png` and `paper_results/figure_2.png`.


The CV step produces a number of additional artifacts for each JSON config. These all appear in `p
1. For LOO CV, these appear in `paper_results/LOO-final/`; paths in sub-items are relative to this
  1. hypnogram debug plots for each evaluation subject are saved in `hypnograms/<data set>_<subject id>_results_<run time>.png`.
  2. Trained model weights are stored as `.keras` files with their unique split ID in `training_artifacts/final/model_<data set>_<subject id>_LOO_mc_1_of_1_<run time>.keras`. You can convert these to TensorFlow lite using `pisces2.learning.keras_to_tflite`. 
  3. `cv_results_4_stages.csv` has CSV records of each training split including metadata and various performance metrics. (This file is a key input to the figures.)
  4. ROC Curves in `roc_curves.npz` saved as a numpy-pickled python dictionary with keys matching the `unique_id` column on `cv_results_4_stages.csv`. Each value is a dictionary with ROC data like
        ```
        {
            "fprs": np.ndarray,
            "tprs": np.ndarray,
            "thresholds": np.ndarray,
            "legend_key": str
        }
        ```
  5. A plot of these ROC curves in `roc_curves.png`. These are simplified by plotting only the mean ROC curve for each training set + testing set combination; we take the mean TPR at each FPR.
  6. A violin plot at `violin_plot.png` showing the wake accuracy, sleep accuracy, and kappa, when we use a threshold rule for sleep probability chosen on the training set to give 95% sleep accuracy.
2. For L3O CV, all of the above except for hypnograms. The violin plot shows the result of fixing 3 subjects from a clinical set, then choosing increasing numbers of subjects from the rest of the clinical set and adding that to the healthy training data.


## Cross-validation description
We use Leave-One-Out (LOO), and Leave-Three-Out (L3O), cross-validation (CV) in various configurations.
1. LOO: iterating over every subject in each data set listed in the JSON config's `"testing_sets": [...]` list, we take all of the remaining subjects from all sets listed in `"training_sets": [...]` as training data for this CV split. ***We emphasize that the models have never seen any epoch from the test subject during training, and these subjects are additionally not used in the mid-training valiation splits which are instead held out from the training data.***
   1. In some cases, like when `"training_sets": ["walch_et_al"]` but the subject is from the HF clincial population, we simply train on all healthy subjects since the test set is from a separate population. This is not _technically_ LOO but we bundle them together because the same code path is used.
2. L3O: TODO
