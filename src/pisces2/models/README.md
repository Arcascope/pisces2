# Models

Sleep staging models for wearable sensor data.

## Architecture Docs

- [LocalGlobalTransformer](docs/LocalGlobalTransformer.md) -- Transformer with local-then-global attention, mirroring the LSTM architecture
- [Adding a New Model](docs/AddingANewModel.md) -- How to implement and register a new model type

## Model Files

| File | Description |
|---|---|
| `weaver_lstm.py` | LocalGlobalLSTM -- bidirectional LSTM with local-then-global processing |
| `transformer_model.py` | LocalGlobalTransformer -- transformer equivalent of the LSTM |
| `random_forests.py` | Random forest on frequency-domain summaries |
| `conv_models.py` | Convolutional models |
| `easy_to_classify_wake.py` | Simple wake detection baseline |
| `gp_kl.py` | Gaussian Processes and the Karhunen–Loève representation |

## Infrastructure

| File | Description |
|---|---|
| `cv_model.py` | Base class for cross-validated models |
| `cv_keras_wrapper.py` | Keras-specific CV wrapper (training, checkpointing, inference) |
| `regularizers.py` | Custom regularizers (e.g. total variation) |
