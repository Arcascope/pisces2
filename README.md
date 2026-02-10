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

### Docker container (Linux/Windows)
If you are using Docker, you can build a pisces2 container with the dependencies set up by running `./docker/build_docker.sh`. This will create a Docker image tagged `pisces2:latest`. Note that the base container is not compatible with mac GPUs, so we recommend using a virtual environment on Mac.

You can then start and attach to the container with `./docker/local_run.sh`, which mounts the pisces2 directory into the container at `/home/ubuntu/workspace/` and starts a bash shell.

### Google Cloud
If you are using Google Cloud, you can use the `./build_gcp.sh` command line tool to create a Docker image on Google Container Registry with the pisces2 code and dependencies installed. You can then create a VM template with this image configured by running `./gcloud-scripts/make-pisces-vm-template.sh`. Finally, upload the data sets and JSON configurations to a Google Cloud Storage bucket using `./gcloud-scripts/gcloud_data_cp.sh`. This will attempt to upload to a bucket called `pisces-data` in your active project. Edit the script if you want to use a different bucket name.

Once you start a VM instance from the template, you can SSH into it and run the experiments. The dependencies are isolated in a Docker image on the VM. From inside the VM, you can start the container using `/home/<user>/launch_docker.sh`, where `<user>` is your VM username. This will mount the `/home/<user>/workspace/` directory into the container at `/home/pisces/workspace/`.

## Run all experiments and make the figures
If you're using Mac or Linux/Docker, use `fresh_start.sh` to delete all previous cached preprocessed data along with results and re-run all experiments from scratch. This can take 10 or more hours depending on your hardware. 

This script will create `./feature_cache/` and `./results/` directories to store intermediate data and results.

Once the experiments are complete, you can generate all the figures in the paper by running `./make_all_plots.sh`. This will create or overwrite the `./final_figures/` directory with all the plots. It is generally safe to run this while the training proceeds, as it will only generate plots for completed experiments.

## Run a specific experiment
You can run a specific experiment by using `python run_config.py -j path/to/experiment_config.json` with your experiment defined in JSON. For example, the scripts above use `python run_config.py -j example_configs/LogReg_train_healthy_test_hc.json` to train a logistic regression model training on healthy subjects and evalute on SleepAccel (with LOO) and SleepAccel-Clinical and DREAMT subjects.

## Adding a new model
See [Adding a New Model](src/pisces2/models/docs/AddingANewModel.md) for a guide on implementing and registering new model architectures.

## Saving and loading models

Pisces2 `CVModel` instances can be saved and loaded using the `.savez` and `.loadz` methods. The files end with `.pisces` by default; the save format is a zip archive with the following structure:

### Archive Structure

```shell
 ├── metadata.json
 └── weights/                                                                                                                                                                                                                                                         
     └── model.keras                                                                                                                                                                                                                                                  
```

When the model is not wrapping a Keras model, the `weights/` directory may contain other files instead.

Inside `metadata.json` we find descriptions like:
```json
 {                                                                                                                                                                                                                                                                    
   "version": "2.0",                                                                                                                                                                                                                                                  
   "model_class": "LocalGlobalLSTM",                                                                                                                                                                                                                                  
   "config_class": "LocalGlobalLSTMConfig",                                                                                                                                                                                                                           
   "config": { ... },                                                                                                                                                                                                                                                 
   "backend": "keras",                                                                                                                                                                                                                                                
   "is_trained": true                                                                                                                                                                                                                                                 
 }     
 ```