# Run with `python hyperparameter_optimization.py`
import os
from pathlib import Path

# Control TensorFlow's C++ logging verbosity
# 0 = all messages
# 1 = filter out INFO messages
# 2 = filter out INFO + WARNING messages
# 3 = show only ERROR messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Allow TensorFlow to grow GPU memory usage as needed
# instead of pre-allocating all memory at start
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

# Control which GPU to use
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Control oneDNN operations
# 0 = disable oneDNN optimizations
# 1 = enable oneDNN optimizations (it can speed up CPU ops but may cause numerical differences)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

# Disable Intel MKL (Math Kernel Library) optimizations 
# 0 = enable MKL
# 1 = disable MKL (TF uses standard ops)
os.environ["TF_DISABLE_MKL"] = "0"

# Force synchronous GPU operations for easier debugging (may slow down performance)
# 0 = asynchronous (default, faster)
# 1 = synchronous (easier to debug errors)
os.environ["CUDA_LAUNCH_BLOCKING"] = "0" 

# Better GPU memory management
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

# os.environ["TF_DETERMINISTIC_OPS"] = "1"  # More predictable behavior

# Control Python memory allocator
os.environ["PYTHONMALLOC"] = "malloc"  # Use standard malloc

PISCES_DIR = Path(__file__).parent.parent if __file__ else Path.cwd()
OUTPUT_DIR = PISCES_DIR / "paper_results/HPO-auc"
FEATURE_CACHE_DIR = PISCES_DIR / "paper_results/feature_cache"
FEATURES_EXTENSION = ".pkl"
DATASET_NAME = "walch_et_al"
SUBJECTS_PER_FOLD = 3   # number of subjects to hold out per fold for testing
SUBJECTS_PER_VALIDATION = 3  # number of subjects to use for inner validation
OPTIMIZATION_TRIALS = 100  # number of Optuna trials to run
RUN_EAGERLY = False  # Set to True to run in eager mode (slower, useful for debugging)
WAKE_CLASS = 0 
SLEEP_CLASS = 1 - WAKE_CLASS
NUM_CLASSES = 4
CLASS_WEIGHTS = [10.0, 0.2, 1.0, 1.0]
CLASS_NAMES = ["Wake", "Light", "Deep", "REM"]
CLASS_INFO = {0: "Wake", 1: "Light", 2: "Deep", 3: "REM"}
# OBJECTIVE_METRIC = "overall_accuracy"
OBJECTIVE_METRIC = "auc"
MONITOR_METRIC = "val_masked_accuracy"  # Metric to monitor for early stopping
METRIC_MODE = "max"
SLEEP_CLASS_TARGET_ACCS = [0.95]
INPUT_TIME_STEPS = 2048
FEATURES = 5
INPUT_SHAPE = (INPUT_TIME_STEPS, FEATURES)
OUTPUT_TIME_STEPS = 1024
OUTPUT_SHAPE = (OUTPUT_TIME_STEPS, NUM_CLASSES)
EPOCHS = 50
BATCH_SIZE = 2
TRAIN_VERBOSITY = 0  # 0 = silent, 1 = progress bar, 2 = one line per epoch
FILTER_PROGRESS_BAR = True  # Set to True to filter out Keras progress bars from logs, False to show them
EPOCH_PATIENCE_EARLY_STOP = 12
EPOCH_PATIENCE_LR_REDUCE = 6
FILES_TO_DELETE = [
    "sleep_hpo.db", "sleep_hpo_top20.csv", "sleep_hpo_top20.json",
    "sleep_hpo_trials_full.csv", "viz_contour.html", "viz_history.html",
    "viz_param_importance.html", "viz_slice.html", "viz_parallel.html",
    ]
BYTES_PER_MB = 1024 * 1024
RUN_ON = "GPU"
MEMORY_PERCENT_THRESHOLD = 90  # Percent of system memory usage to trigger safety skip
MAX_MEMORY_GB = 28  # Max GPU memory to allocate in GB
MAX_PARAMS = 500_000 
MAX_FEATURES = 170
MAX_ATTENTION_DIM = 512 # (total features) * (num heads)

HPO_TRIALS_OVERRIDE = os.environ.get('HPO_TRIALS_OVERRIDE')
if HPO_TRIALS_OVERRIDE:
    OPTIMIZATION_TRIALS = min(int(HPO_TRIALS_OVERRIDE), OPTIMIZATION_TRIALS)
    print(f"Trials overridden to: {OPTIMIZATION_TRIALS}")

import tensorflow as tf

if RUN_ON == "CPU":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Disable GPU
    tf.config.set_visible_devices([], 'GPU')  # Force CPU

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.set_logical_device_configuration(
                gpu,
                [tf.config.LogicalDeviceConfiguration(memory_limit=MAX_MEMORY_GB * 1024)]
            )
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

# Set the number of threads used for inter-op parallelism
tf.config.threading.set_inter_op_parallelism_threads(1)
# Set the number of threads used for intra-op parallelism
tf.config.threading.set_intra_op_parallelism_threads(2)
# Enable mixed precision training for potential speedup on compatible GPUs
# Options: 'float32', 'mixed_float16'
tf.keras.mixed_precision.set_global_policy('float32')
# Enable XLA (Accelerated Linear Algebra) for potential performance improvements
tf.config.optimizer.set_jit(False)

import gc
import sys
import time
import keras
import optuna
import psutil
import pickle
import logging
import numpy as np
import sklearn.metrics
from keras import layers
from functools import partial
from datetime import datetime
import pisces2.scoring as pscore
import pisces2.learning as plearn
from pisces2.constants import PSG_CLASS_TO_NAME
from optuna.visualization import plot_param_importances, plot_slice, plot_parallel_coordinate, plot_contour, plot_optimization_history

# Try to import nvidia-ml-py for total GPU memory monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    print("Warning: pynvml not available. Install with: pip install nvidia-ml-py")

#MARK:
def setup_logging():
    """Set up comprehensive logging to file and console."""
    # Create timestamp for unique log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"hpo_log_{timestamp}.log"
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)  # Also log to console
        ]
    )
    
class CustomProgressCallback(keras.callbacks.Callback):
    """Custom callback to log training progress at key intervals."""
    
    def __init__(self, trial_number, fold_number, log_every_n_epochs=10):
        super().__init__()
        self.trial_number = trial_number
        self.fold_number = fold_number
        self.log_every_n_epochs = log_every_n_epochs
        self.logger = logging.getLogger(__name__)
    
    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.log_every_n_epochs == 0 or epoch == 0:
            logs = logs or {}
            self.logger.info(f"Trial {self.trial_number} Fold {self.fold_number} - Epoch {epoch+1}: "
                           f"loss={logs.get('loss', 0):.4f}, "
                           f"val_loss={logs.get('val_loss', 0):.4f}, "
                           f"val_acc={logs.get('val_masked_accuracy', 0):.4f}")


def setup_logging():
    """Set up comprehensive logging to file and console."""
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create timestamp for unique log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(OUTPUT_DIR, f"hpo_log_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)  # Also log to console
        ]
    )
    
    # Create a logger
    logger = logging.getLogger(__name__)
    
    # Redirect stdout and stderr to capture all print statements and errors
    class LoggerWriter:
        def __init__(self, level):
            self.level = level

        def write(self, message):
            if message.strip():  # Only log non-empty messages
                # Filter out tqdm progress bars and other unwanted messages
                # Also filter Keras progress bars if FILTER_PROGRESS_BAR is True
                skip_patterns = ['/s', 'ETA:', '█', '\r']
                
                # Add Keras progress bar patterns if filtering is enabled
                if FILTER_PROGRESS_BAR:
                    skip_patterns.extend(['Epoch ', 'loss:', 'val_loss:'])
                
                if any(skip_pattern in message for skip_pattern in skip_patterns):
                    return  # Skip these messages
                self.level(message.strip())

        def flush(self):
            pass    # Redirect stdout and stderr
    sys.stdout = LoggerWriter(logger.info)
    sys.stderr = LoggerWriter(logger.error)
    
    logger.info(f"Logging initialized. Log file: {log_filename}")
    logger.info(f"TensorFlow version: {tf.__version__}")
    logger.info(f"Progress bar filtering: {'ENABLED' if FILTER_PROGRESS_BAR else 'DISABLED'}")
    logger.info(f"Script started at: {datetime.now()}")
    
    return logger, log_filename


def safe_db_setup():
    """Setup database without losing existing trials."""
    db_path = os.path.join(OUTPUT_DIR, "sleep_hpo.db")
    
    if os.path.exists(db_path):
        try:
            import sqlite3
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM trials WHERE state = 'COMPLETE'")
            existing_trials = cursor.fetchone()[0]
            conn.close()
            
            logger.info(f"Found existing database with {existing_trials} completed trials")
            return existing_trials
        except Exception as e:
            logger.warning(f"Could not read existing database: {e}")
            # Only delete if we can't read it
            os.remove(db_path)
            logger.info("Removed corrupted database")
    
    return 0


def log_memory_usage(trial_number, stage):
    """Log current memory usage."""
    logger = logging.getLogger(__name__)
    
    # CPU memory
    process = psutil.Process()
    cpu_mem_mb = process.memory_info().rss / BYTES_PER_MB

    # GPU memory if available
    gpu_mem_str = ""
    if NVML_AVAILABLE:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu_used_mb = gpu_info.used / BYTES_PER_MB
            gpu_total_mb = gpu_info.total / BYTES_PER_MB
            gpu_mem_str = f", GPU: {gpu_used_mb:.1f}/{gpu_total_mb:.1f}MB"
        except:
            pass
    
    logger.info(f"Trial {trial_number} {stage} - CPU: {cpu_mem_mb:.1f}MB{gpu_mem_str}")



# Replace the safe_cleanup function
def safe_cleanup(trial_number, fold_idx=None):
    """Enhanced cleanup with force reset."""
    logger = logging.getLogger(__name__)
    stage = f"Fold {fold_idx}" if fold_idx is not None else "Trial"
    
    try:
        # 1. Delete model references explicitly
        if 'model' in locals() or 'model' in globals():
            try:
                del model
            except:
                pass
        
        # 2. Clear Keras session
        tf.keras.backend.clear_session()
        
        # 3. Reset default graph
        tf.compat.v1.reset_default_graph()
        
        # 4. Force GPU memory cleanup every few trials
        if trial_number % 3 == 0 and tf.config.list_physical_devices('GPU'):
            try:
                # More aggressive GPU reset every 3rd trial
                tf.keras.backend.clear_session()
                time.sleep(2.0)
            except Exception as gpu_error:
                logger.warning(f"GPU reset warning: {gpu_error}")
        
        # 5. Aggressive garbage collection
        gc.collect()
        gc.collect()  # Call twice for better cleanup
        
        # 6. Wait longer between operations
        time.sleep(1.5)
        
        # 7. Log memory after cleanup
        log_memory_usage(trial_number, f"{stage} cleanup")
        
    except Exception as cleanup_error:
        logger.warning(f"Cleanup warning for trial {trial_number}: {cleanup_error}")


#MARK: Metrics Calculation
def calculate_metrics(model, X_train, y_train, X_test, y_test):
    # Evaluate model on train data to find the optimal threshold
    y_train_pred_logits = model(X_train, training=False)
    outputs_1d = y_train_pred_logits.shape[-1] == 1
    if outputs_1d:
        y_train_pred_logits = y_train_pred_logits[
            ..., -1
        ]  # Get logits for the sleep class
        y_train_pred_proba = 1 / (1 + np.exp(-y_train_pred_logits))
        y_train_pred_proba = tf.stack(
            [1 - y_train_pred_proba, y_train_pred_proba], axis=-1
        ).numpy()
    else:
        y_train_pred_proba = tf.nn.softmax(y_train_pred_logits, axis=-1).numpy()

    sleep_proba = 1 - y_train_pred_proba[..., WAKE_CLASS]
    thresholds = np.zeros(len(SLEEP_CLASS_TARGET_ACCS), dtype=np.float32)
    # Find optimal threshold for each sleep accuracy point
    not_masked = y_train >= 0
    not_i = y_train != WAKE_CLASS
    for i in range(len(SLEEP_CLASS_TARGET_ACCS)):
        thresholds[i] = (
            pscore.ThresholdFinder.find_optimal_threshold_binary_search(
                y_true=not_masked & not_i,
                y_pred=sleep_proba,
                target_class=1,
                target_accuracy=SLEEP_CLASS_TARGET_ACCS[i],
                from_logits=False,
            )
        )
    y_train_pred, y_train_proba, metrics_train = plearn.evaluate_predictions(
        y_test=y_train,
        y_pred=y_train_pred_proba,
        class_info=CLASS_INFO,
        sleep_threshold=thresholds[0],
        sleep_class_label=SLEEP_CLASS,
        wake_class_label=WAKE_CLASS,
        from_logits=False,
        num_classes=NUM_CLASSES,
    )

    # # Evaluate model on test data
    # X_eval = X_test[None, ...] if X_test.ndim < X_train.ndim else X_test
    # # Ensure X_test is always batched consistently to avoid retracing of model.predict
    # if X_test.ndim == 3:  # If not batched
    #     X_eval = X_test[None, ...]  # Add batch dim
    # else:
    #     X_eval = X_test
    # # Optionally, pad to a fixed shape if shapes vary too much
    # target_shape = (1, TIME_STEPS, FEATURES)  # Use your INPUT_SHAPE
    # X_eval = tf.pad(X_eval, [[0, 0], [0, target_shape[1] - X_eval.shape[1]], [0, 0]], constant_values=0)

    # Always predict with exactly SUBJECTS_PER_FOLD subjects
    batch_size = X_test.shape[0]
    
    if batch_size == SUBJECTS_PER_FOLD:
        # Perfect match - use directly but convert to tensor
        X_eval = tf.constant(X_test, dtype=tf.float32)
        trim_to_original = False
    elif batch_size < SUBJECTS_PER_FOLD:
        # Pad with zeros to reach SUBJECTS_PER_FOLD
        pad_size = SUBJECTS_PER_FOLD - batch_size
        X_test_tensor = tf.constant(X_test, dtype=tf.float32)
        padding = tf.zeros((pad_size, INPUT_TIME_STEPS, FEATURES), dtype=tf.float32)
        X_eval = tf.concat([X_test_tensor, padding], axis=0)
        trim_to_original = True
    else:
        # Should not happen, but handle gracefully
        X_eval = tf.constant(X_test[:SUBJECTS_PER_FOLD], dtype=tf.float32)
        trim_to_original = False

    # Warm up the model prediction function on first use
    if not hasattr(model, '_prediction_warmed_up'):
        _ = model(X_eval[:1], training=False)  # Warm up with single sample
        model._prediction_warmed_up = True

    # Use model() directly instead of model.predict() to avoid retracing
    y_test_logits = model(X_eval, training=False)
    
    # Trim back to original size if we padded
    if trim_to_original:
        y_test_logits = y_test_logits[:batch_size]
    
    # Convert back to numpy for downstream processing
    y_test_logits = y_test_logits.numpy()

    if outputs_1d:
        y_test_logits = y_test_logits[..., -1]  # Get logits for the sleep class
        y_test_proba = 1 / (1 + np.exp(-y_test_logits))
        y_test_proba = tf.stack(
            [1 - y_test_proba, y_test_proba], axis=-1
        ).numpy()
    else:
        y_test_proba = tf.nn.softmax(y_test_logits, axis=-1).numpy()

    y_pred_class, y_pred_prob, metrics_test = plearn.evaluate_predictions(
        y_test=y_test,
        y_pred=y_test_proba,
        class_info=CLASS_INFO,
        sleep_threshold=thresholds[0],
        sleep_class_label=SLEEP_CLASS,
        wake_class_label=WAKE_CLASS,
        from_logits=False,
        num_classes=NUM_CLASSES,
    )

    # Use sklearn to calculate ROC
    y_test_sleep_proba = (1 - y_test_proba[..., WAKE_CLASS])
    y_test_proba_flat_sleep = y_test_sleep_proba.reshape(-1,)
    y_test_flat = y_test.reshape(-1,)
    y_test_valid = y_test_flat >= 0  # discard -1 labels
    y_test_flat = y_test_flat[y_test_valid]
    y_test_proba_flat_sleep = y_test_proba_flat_sleep[y_test_valid]
    fpr, tpr, _ = sklearn.metrics.roc_curve(
        y_true=(y_test_flat != WAKE_CLASS).astype(int),
        y_score=y_test_proba_flat_sleep,
        pos_label=1,
    )
    auc = sklearn.metrics.auc(fpr, tpr)
    roc = {'fpr': fpr, 'tpr': tpr, 'auc': auc}

    metrics_test['auc'] = auc

    return metrics_train, metrics_test, roc


#MARK: Model Definition
class HPOClassifier:
    """
    Classifier used in hyperparameter optimization.
    """

    @classmethod
    def _regularizer(cls):
        return keras.regularizers.L1(cls.l1reg)

    @classmethod
    def create_model(
        cls,
        input_shape: tuple,
        kernel_width: int,
        base_filters: int,
        base_dilation: int,
        dilation_multiplier: int,
        filters_multiplier: int,
        num_heads: int,
        l1reg: float,
        name: str="hpo_classifier",
        num_classes: int=NUM_CLASSES,
    ) -> keras.Model:
        """Create a Conv1D-based neural network for sleep classification."""
        cls.l1reg = l1reg

        # Multi-class classification
        # Main branch - existing architecture
        main_input = layers.Input(shape=input_shape)

        # Main processing path
        main_branch = cls.create_main_path(
            main_input,
            n_layers=2,
            base_filters=base_filters,
            filters_multiplier=filters_multiplier,
            kernel_width=kernel_width,
        )

        wide_branch = cls.create_wide_path(
            main_input,
            n_layers=2,
            base_filters=base_filters,
            kernel_width=kernel_width,
            base_dilation=base_dilation,
            dilation_multiplier=dilation_multiplier,
        )

        # Concatenate branches before final classification
        combined = layers.Concatenate()([main_branch, wide_branch])

        # # embedding = layers.Conv1D(256, kernel_size=1, padding="same", activation=None)(main_input)
        pre_output = HPOClassifier.attention_block(
            combined,
            num_heads=num_heads,
        )
        # pre_output = combined
        # pre_output = main_branch
        # Polish the distribution with a final 1D conv
        final_filters = num_classes
        output = layers.Conv1D(
            final_filters,
            kernel_size=5,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
        )(pre_output)

        output = keras.layers.MaxPooling1D(pool_size=2, strides=2)(output)

        model = keras.Model(inputs=main_input, outputs=output, name=name)

        return model

    @classmethod
    def create_wide_path(
        cls,
        main_input: layers.Input,
        kernel_width: int,
        n_layers: int = 3,
        base_filters: int = 4,
        base_dilation: int = 2,
        dilation_multiplier: int = 2,
    ) -> layers.Layer:
        """Create a wide path for long-term temporal context."""
        filters = base_filters
        dilation = base_dilation

        # Wide/dilated branch for long-term temporal context
        wide_branch = main_input
        for i in range(n_layers):
            wide_branch = cls.conv1d_block(
                x=wide_branch,
                filters=int(filters),
                kernel_size=kernel_width,
                dilation_rate=dilation,
                name=f"wide_{i}",
            )
            dilation *= dilation_multiplier

        return wide_branch

    @classmethod
    def create_main_path(
        cls,
        main_input: layers.Input,
        kernel_width: int,
        n_layers: int = 2,
        base_filters: int = 4,
        filters_multiplier: int = 2,
    ) -> layers.Layer:
        """Create the main path for short-term temporal context."""
        filters = base_filters

        main_branch = main_input
        for i in range(n_layers):
            main_branch = cls.conv1d_block(
                x=main_branch,
                filters=int(filters),
                kernel_size=kernel_width,
                name=f"main_{i}",
            )
            filters *= filters_multiplier

        return main_branch

    @classmethod
    def conv1d_block(
        cls, x, filters: int, kernel_size: int, dilation_rate: int = 1, name: str = None
    ):
        y = layers.Conv1D(
            filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            activation=None,
            kernel_regularizer=cls._regularizer(),
            name=f"conv_{name}",
        )(x)
        y = layers.BatchNormalization(name=f"bn_{name}")(y)
        y = layers.LeakyReLU(name=f"lky_{name}")(y)

        return y

    @staticmethod
    def attention_block(x, num_heads=4, ff_filters=None, ff_kernel_size=1):
        if ff_filters is None:
            ff_filters = x.shape[-1] * 2
        
        # Multi-head attention
        attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=x.shape[-1] // num_heads
        )
        attn_out = attention(x, x)
        x = layers.Add(name="attn_add_0")([x, attn_out])
        x = layers.LayerNormalization()(x)

        # Feed forward with optional wider kernels for local temporal patterns
        ff = layers.Conv1D(
            ff_filters,
            kernel_size=ff_kernel_size,
            padding="same",
            activation="relu",
            name=f"attn_c1",
        )(x)
        ff = layers.Conv1D(
            x.shape[-1], kernel_size=ff_kernel_size, padding="same", name=f"attn_c2"
        )(ff)
        x = layers.Add(name="attn_add_1")([x, ff])
        x = layers.LayerNormalization(name=f"attn_ln")(x)
        return x


#MARK: Model Creation and Compilation
def create_and_compile_model(params, input_shape=INPUT_SHAPE):
    """Create and compile model with consistent configuration to reduce retracing."""
    classifier = HPOClassifier()
    training_metrics = [masked_accuracy]
    for idx in range(NUM_CLASSES):
        training_metrics.append(
            get_class_accuracy(idx, class_name=CLASS_NAMES[idx])
        )
    
    model_params = {k: v for k, v in params.items() if k not in ["lr", "weight_decay"]}
    model = classifier.create_model(input_shape=input_shape, **model_params)
    
    optimizer = keras.optimizers.AdamW(
        learning_rate=params["lr"], 
        weight_decay=params["weight_decay"],
        clipnorm=1.0
    )
    
    model.compile(
        optimizer=optimizer,
        loss=masked_focal_loss,
        metrics=training_metrics,
        run_eagerly=RUN_EAGERLY,
    )
    
    # Warm up the model to prevent retracing
    dummy_input = tf.zeros((SUBJECTS_PER_FOLD, INPUT_TIME_STEPS, FEATURES), dtype=tf.float32)
    _ = model(dummy_input, training=False)
    
    return model

def get_data(
        data_dir: str = FEATURE_CACHE_DIR,
        dataset_name: str = DATASET_NAME,
        extension: str = FEATURES_EXTENSION,
        max_input_len: int = INPUT_TIME_STEPS,
    ):
    files = [file for file in os.listdir(data_dir) if file.startswith(dataset_name) and file.endswith(extension)]
    subject_ids = [file.split("_")[3] for file in files]

    all_X_sequences = []
    all_y_sequences = []

    for file in files:
        with open(os.path.join(data_dir, file), "rb") as f:
            motion_extraction = pickle.load(f)
            all_X_sequences.append(motion_extraction.features)
            all_y_sequences.append(motion_extraction.labels)
            # feature_time for later if I need time
    
    max_y_len = OUTPUT_TIME_STEPS
    max_X_len = INPUT_TIME_STEPS

    big_X_inputs: np.ndarray
    big_y_inputs: np.ndarray

    # Create padded arrays
    big_X_inputs = np.zeros(
        (len(all_X_sequences), max_X_len, all_X_sequences[0].shape[1]),
        dtype=np.float32,
    )
    big_X_data_select = np.full_like(big_X_inputs, False, dtype=bool)
    big_X_channel_0_select = np.full_like(big_X_inputs, True, dtype=bool)
    big_y_inputs = np.full(
        (len(all_X_sequences), max_y_len), -1, dtype=np.int32
    )

    # Fill arrays with actual data
    for i, (X_seq, y_seq) in enumerate(zip(all_X_sequences, all_y_sequences)):
        if X_seq.shape[0] > max_X_len:
            X_seq = X_seq[:max_X_len]
        if y_seq.shape[0] > max_y_len:
            y_seq = y_seq[:max_y_len]
        # pad with zeros before + after
        pad_before = (max_X_len - X_seq.shape[0]) // 2
        pad_after = max_X_len - X_seq.shape[0] - pad_before
        X_data_select = np.full_like(X_seq, True, dtype=bool)
        channel_0_select = np.full_like(X_seq[:, 0], True, dtype=bool)
        X_seq_padded = np.pad(
            X_seq, ((pad_before, pad_after), (0, 0)), mode="constant"
        )
        # pad this boolean array with "False" entries, to show where we do NOT have data
        X_data_select_padded = np.pad(
            X_data_select,
            ((pad_before, pad_after), (0, 0)),
            mode="constant",
            constant_values=False,
        )

        channel_0_select_padded = np.pad(
            channel_0_select,
            (pad_before, pad_after),
            mode="constant",
            constant_values=False,
        )

        big_X_inputs[i] = X_seq_padded
        big_X_data_select[i] = X_data_select_padded
        big_X_channel_0_select[i, :, 0] = channel_0_select_padded

        # find the same padding for y
        pad_before_y = (max_y_len - y_seq.shape[0]) // 2
        pad_after_y = max_y_len - y_seq.shape[0] - pad_before_y
        y_seq_padded = np.pad(
            y_seq, (pad_before_y, pad_after_y), mode="constant", constant_values=-1
        )
        big_y_inputs[i] = y_seq_padded.astype(np.int32)

    # normalization
    mean_value = np.mean(big_X_inputs, axis=0)
    std_value = np.std(big_X_inputs, axis=0)
    big_X_inputs = (big_X_inputs - mean_value) / (
        std_value + 1e-7
    )

    return big_X_inputs, big_y_inputs, subject_ids


def get_class_accuracy(class_idx, class_name=None):
    """Compute accuracy for a specific class ignoring -1 labels."""

    def class_accuracy(y_true, y_pred_logits):
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
        y_pred_class = tf.argmax(y_pred_prob, axis=-1)
        mask = tf.greater_equal(y_true, 0)
        mask = tf.cast(mask, tf.float32)
        y_true_class = tf.cast(tf.equal(y_true, class_idx), tf.float32)
        y_pred_class = tf.cast(tf.equal(y_pred_class, class_idx), tf.float32)
        masked_correct = y_true_class * y_pred_class * mask
        true_class = y_true_class * mask
        num_valid = tf.reduce_sum(true_class)
        return tf.reduce_sum(masked_correct) / num_valid

    class_name = PSG_CLASS_TO_NAME[class_idx] if class_name is None else class_name
    class_accuracy.__name__ = f"{class_idx}_{class_name}_acc"
    return class_accuracy


#MARK:
def masked_accuracy(y_true, y_pred_logits):
    """Compute accuracy ignoring -1 labels."""
    if NUM_CLASSES == 1:
        # Binary classification (similar to original)
        y_pred = tf.nn.sigmoid(y_pred_logits)
        y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, tf.shape(y_pred_binary))
    else:
        # Multi-class
        y_pred_prob = tf.nn.softmax(y_pred_logits, axis=-1)
        y_pred_binary = tf.cast(tf.argmax(y_pred_prob, axis=-1), tf.float32)
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, tf.shape(y_pred_binary))

    # Create mask for valid labels (not -1)
    mask = tf.greater_equal(y_true, 0)
    mask = tf.cast(mask, tf.float32)

    # Apply mask
    correct = tf.cast(tf.equal(y_true, y_pred_binary), tf.float32)
    masked_correct = correct * mask

    # Calculate accuracy
    num_valid = tf.reduce_sum(mask)
    accuracy = tf.cond(
        num_valid > 0,
        lambda: tf.reduce_sum(masked_correct) / num_valid,
        lambda: tf.constant(0.0),
    )

    return accuracy


#MASK:
def masked_focal_loss(y_true, y_pred_logits, num_classes=NUM_CLASSES, focal_gamma=2.0, focal_alpha=CLASS_WEIGHTS):
    """Focal loss ignoring -1 labels."""
    if num_classes == 1:
        # Binary focal loss (original implementation) - DO NOT CHANGE
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, tf.shape(y_pred_logits))
        gamma = focal_gamma
        mask = tf.greater_equal(y_true, 0)
        mask = tf.cast(mask, tf.float32)

        y_true_clipped = tf.clip_by_value(y_true, 0.0, 1.0)

        loss = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=y_true_clipped, logits=y_pred_logits
        )

        y_pred_sigmoid = tf.nn.sigmoid(y_pred_logits)
        p_t = y_pred_sigmoid * y_true_clipped + (1 - y_pred_sigmoid) * (
            1 - y_true_clipped
        )

        # Binary weights
        pos_weight, neg_weight = focal_alpha
        alpha_t = pos_weight * y_true_clipped + neg_weight * (1 - y_true_clipped)
        focal_loss = alpha_t * tf.pow(1 - p_t, gamma) * loss

        masked_loss = focal_loss * mask
        num_valid = tf.reduce_sum(mask)
        # mean_loss = tf.cond(
        #     num_valid > 0,
        #     lambda: tf.reduce_sum(masked_loss) / num_valid,
        #     lambda: tf.constant(0.0),
        # )
        mean_loss = tf.reduce_sum(masked_loss) / num_valid
        return mean_loss
    else:
        # Multi-class focal loss with safety checks
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_logits_flat = tf.reshape(y_pred_logits, [-1, num_classes])

        mask = tf.cast(tf.greater_equal(y_true_flat, 0), tf.float32)
        y_true_safe = tf.cast(y_true_flat, tf.int32)
        y_true_safe = tf.clip_by_value(y_true_safe, 0, num_classes - 1)

        ce_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=y_true_safe, logits=y_pred_logits_flat
        )

        y_pred_softmax = tf.nn.softmax(y_pred_logits_flat, axis=-1)
        batch_size = tf.shape(y_true_safe)[0]
        indices = tf.stack([tf.range(batch_size), y_true_safe], axis=1)
        p_t = tf.gather_nd(y_pred_softmax, indices)
        p_t = tf.clip_by_value(p_t, 1e-7, 1.0 - 1e-7)

        alpha_tensor = tf.constant(focal_alpha, dtype=tf.float32)
        alpha_t = tf.gather(alpha_tensor, y_true_safe)
        alpha_t = tf.maximum(alpha_t, 1e-7)  # Prevent zero alpha

        focal_weight = tf.pow(1.0 - p_t, focal_gamma)
        focal_loss = alpha_t * focal_weight * ce_loss
        masked_focal_loss = focal_loss * mask

        num_valid = tf.reduce_sum(mask)
        mean_loss = tf.cond(
            num_valid > 0,
            lambda: tf.reduce_sum(masked_focal_loss) / num_valid,
            lambda: tf.constant(0.0, dtype=tf.float32),
        )

        # Final safety check
        mean_loss = tf.clip_by_value(mean_loss, 0.0, 1e6)
        
        return mean_loss

#MARK: Objective Function
def objective(trial, big_X_inputs, big_y_inputs, subject_ids): 
    logger = logging.getLogger(__name__)
    try: 
        logger.info(f"=== Trial {trial.number} Started ===")
        log_memory_usage(trial.number, "start")
        
        seed = 42 + trial.number
        tf.random.set_seed(seed)  # different seed per trial
        trial.set_user_attr("seed", seed)
        trial.set_user_attr("epochs", EPOCHS)
        trial.set_user_attr("batch_size", BATCH_SIZE)

        # Suggest parameters
        base_filters = trial.suggest_int("base_filters", 2, 8, step=1)
        filters_multiplier = trial.suggest_int("filters_multiplier", 1, 4, step=1)
        num_heads = trial.suggest_int("num_heads", 1, 6, step=1)
        kernel_width = trial.suggest_int("kernel_width", 31, 91, step=15) 
        base_dilation = trial.suggest_int("base_dilation", 1, 4, step=1)
        dilation_multiplier = trial.suggest_int("dilation_multiplier", 1, 4, step=1)
        l1reg = trial.suggest_float("l1reg", 1e-6, 1e-2, log=True)
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        
        # Calculate and validate the combination
        main_final = base_filters * (filters_multiplier ** 2)
        wide_final = base_filters
        total_features = main_final + wide_final
        key_dim = total_features // num_heads
        
        # Check if combination is valid
        is_valid = (
            total_features >= num_heads and 
            total_features % num_heads == 0 and 
            key_dim >= 4
        )
        
        if not is_valid:
            logger.warning(f"Trial {trial.number}: Invalid combination - "
                          f"base_filters={base_filters}, filters_multiplier={filters_multiplier}, "
                          f"num_heads={num_heads}, total_features={total_features}, key_dim={key_dim}")
            # Return poor score for invalid combinations (doesn't crash Optuna)
            return 0.0
        

        # Calculate complexity metrics
        main_final = base_filters * (filters_multiplier ** 2)
        wide_final = base_filters
        total_features = main_final + wide_final
        key_dim = total_features // num_heads

        # Rough approximation of parameter count 
        conv_params = (kernel_width * FEATURES * base_filters + 
                    kernel_width * base_filters * main_final)
        attention_params = num_heads * total_features * total_features * 4
        total_params_estimate = conv_params + attention_params

        attention_dim = total_features * num_heads

        # Apply constraints
        if total_params_estimate > MAX_PARAMS:
            logger.warning(f"Trial {trial.number}: Too many parameters - {total_params_estimate:,}")
            trial.set_user_attr("rejection_reason", "too_many_parameters")
            return 0.0

        if total_features > MAX_FEATURES:
            logger.warning(f"Trial {trial.number}: Too many features - {total_features}")
            trial.set_user_attr("rejection_reason", "too_many_features")
            return 0.0

        if attention_dim > MAX_ATTENTION_DIM:  # Attention complexity limit
            logger.warning(f"Trial {trial.number}: Attention too complex - {attention_dim}")
            trial.set_user_attr("rejection_reason", "attention_too_complex")
            return 0.0

        # Check if combination is valid (existing logic)
        is_valid = (
            total_features >= num_heads and 
            total_features % num_heads == 0 and 
            key_dim >= 4
        )

        if not is_valid:
            logger.warning(f"Trial {trial.number}: Invalid combination - "
                        f"base_filters={base_filters}, filters_multiplier={filters_multiplier}, "
                        f"num_heads={num_heads}, total_features={total_features}, key_dim={key_dim}")
            trial.set_user_attr("rejection_reason", "invalid_combination")
            return 0.0

        # Log complexity metrics
        logger.info(f"Trial {trial.number}: Estimated params={total_params_estimate:,}, "
                f"features={total_features}, attention_dim={attention_dim}")

        trial.set_user_attr("estimated_params", total_params_estimate)
        trial.set_user_attr("total_features", total_features)
        trial.set_user_attr("attention_dim", attention_dim)
        
        # At this point, the combination is valid
        combo_info = {
            'total_features': total_features,
            'key_dim': key_dim
        }
        trial.set_user_attr("combo_info", combo_info)
        
        # Create params dict for logging and model creation
        params = {
            "kernel_width": kernel_width,
            "base_filters": base_filters,
            "base_dilation": base_dilation,
            "dilation_multiplier": dilation_multiplier,
            "filters_multiplier": filters_multiplier,
            "num_heads": num_heads,
            "l1reg": l1reg,
            "lr": lr,
            "weight_decay": weight_decay,
        }
        
        val_scores = []
        fold_metrics = []

        # CV with SUBJECTS_PER_FOLD held out per fold
        rng = np.random.RandomState(seed)
        n_subjects = len(subject_ids)

        # Create folds by holding out SUBJECTS_PER_FOLD subjects per fold
        # Shuffle subjects first for randomization
        shuffled_indices = rng.permutation(n_subjects)

        # Create test subject groups for each fold
        test_subjects_groups = []
        for i in range(0, n_subjects, SUBJECTS_PER_FOLD):
            fold_test_indices = shuffled_indices[i:i + SUBJECTS_PER_FOLD]
            test_subjects_groups.append(fold_test_indices)

        logger.info(f"Trial {trial.number}: Starting {len(test_subjects_groups)}-fold cross-validation "
                   f"with {SUBJECTS_PER_FOLD} subjects held out per fold")

        for fold_idx, test_indices in enumerate(test_subjects_groups):
            # Memory safety check
            if psutil.virtual_memory().percent > MEMORY_PERCENT_THRESHOLD:
                logger.warning(f"Trial {trial.number} Fold {fold_idx}: Memory usage too high ({psutil.virtual_memory().percent:.1f}%), skipping")
                return 0.0
                
            log_memory_usage(trial.number, f"Fold {fold_idx+1} start")
            # ...existing code...
            # ---- (re)build model for this fold
            model = create_and_compile_model(params)

            # ---- data split
            X_test = big_X_inputs[test_indices]
            y_test = big_y_inputs[test_indices]

            all_idxs = np.arange(len(subject_ids))
            train_pool = all_idxs[~np.isin(all_idxs, test_indices)]

            inner_val_idx = rng.choice(train_pool, size=SUBJECTS_PER_VALIDATION, replace=False)[0]
            train_idxs = train_pool[train_pool != inner_val_idx]

            X_val = big_X_inputs[inner_val_idx][None, ...]
            y_val = big_y_inputs[inner_val_idx][None, ...]

            X_train = big_X_inputs[train_idxs]
            y_train = big_y_inputs[train_idxs]

            # ---- training
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor=MONITOR_METRIC, 
                    mode=METRIC_MODE, 
                    patience=EPOCH_PATIENCE_EARLY_STOP, 
                    restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(
                    monitor=MONITOR_METRIC,
                    mode=METRIC_MODE,
                    patience=EPOCH_PATIENCE_LR_REDUCE,
                    factor=0.8,
                    min_lr=1e-6,
                    verbose=0,
                ),
            ]
            
            # Temporarily restore stdout for progress bar if not filtering
            original_stdout = sys.stdout
            if not FILTER_PROGRESS_BAR and TRAIN_VERBOSITY == 1:
                sys.stdout = sys.__stdout__
            
            try:
                print(f"X SHAPE: {X_train.shape}")
                print(f"y SHAPE: {y_train.shape}")
                print(f"val X SHAPE: {X_val.shape}")
                print(f"val y SHAPE: {y_val.shape}")

                history = model.fit(
                    X_train,
                    y_train,
                    batch_size=BATCH_SIZE,
                    epochs=EPOCHS,
                    validation_data=(X_val, y_val),
                    callbacks=callbacks,
                    shuffle=False,
                    verbose=TRAIN_VERBOSITY,
                )
            finally:
                # Always restore our logger
                sys.stdout = original_stdout

            # ---- evaluation
            metrics_train, metrics_test, roc = calculate_metrics(
                model, X_train, y_train, X_test, y_test
            )
            val_score = metrics_test[OBJECTIVE_METRIC]
            val_scores.append(float(val_score))
            logger.info(f"Trial {trial.number} - Fold {fold_idx+1}/{len(test_subjects_groups)}: \n" +
                        f" Overall accuracy: {metrics_test['overall_accuracy']:.4f}," +
                        f" Wake accuracy: {metrics_test['wake_accuracy']:.4f}," +
                        f" Sleep accuracy: {metrics_test['sleep_accuracy']:.4f}," +
                        f" AUC: {roc['auc']:.4f}"
                        )

            metrics = {
                "fold": fold_idx,
                "overall_accuracy": float(metrics_test["overall_accuracy"]),
                "wake_accuracy": float(metrics_test["wake_accuracy"]),
                "light_accuracy": float(metrics_test["light_accuracy"]),
                "deep_accuracy": float(metrics_test["deep_accuracy"]),
                "rem_accuracy": float(metrics_test["rem_accuracy"]),
                "sleep_accuracy": float(metrics_test["sleep_accuracy"]),
                "auc": float(roc["auc"]),
            }
            fold_metrics.append(metrics)
            # report intermediate value so the dashboard shows progress
            trial.report(metrics["overall_accuracy"], step=fold_idx)

            # ---- cleanup
            safe_cleanup(trial.number, fold_idx)

        # store per-fold breakdown + params explicitly
        trial.set_user_attr("fold_metrics", fold_metrics)
        # Optionally store the *median* too; sometimes more stable than mean
        trial.set_user_attr("median_acc", float(np.median([m["overall_accuracy"] for m in fold_metrics])))
        
        final_score = np.mean(val_scores)
        logger.info(f"Trial {trial.number} completed - Final score: {final_score:.4f} (mean), {np.median(val_scores):.4f} (median)")
        
        return final_score
        
    except Exception as e:
        logger.error(f"Trial {trial.number} failed with unexpected error: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(traceback.format_exc())
        # Return worst possible score instead of crashing entire study
        return 0.0

    finally:
        safe_cleanup(trial.number)
        time.sleep(2.0)

#MARK: Main Execution
if __name__ == '__main__':
    # Initialize logging first
    logger, log_filename = setup_logging()
    
    logger.info("=== Hyperparameter Optimization Started ===")
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    
    # Log fixed choice sets approach
    logger.info("Using fixed choice sets for attention parameters with post-validation")
    logger.info("Invalid combinations return 0.0 score while maintaining individual parameter analysis")
    logger.info("This ensures Optuna compatibility while penalizing invalid parameter combinations")
    
    # Setup database safely
    existing_trials = safe_db_setup()
    
    # Only delete other files, not the database
    for file_to_delete in [f for f in FILES_TO_DELETE if f != "sleep_hpo.db"]:
        file_path = os.path.join(OUTPUT_DIR, file_to_delete)
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Removed existing {file_to_delete}")

    logger.info("Creating Optuna study...")
    db_path = os.path.join(OUTPUT_DIR, "sleep_hpo.db")
    study = optuna.create_study(
        study_name="sleep_hpo",
        direction="maximize",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        pruner=optuna.pruners.SuccessiveHalvingPruner(),
    )
    
    logger.info("Starting optimization...")
    big_X_inputs, big_y_inputs, subject_ids = get_data()
    logger.info(f"Data loaded. Shape: {big_X_inputs.shape}")
    try:
        objective_with_data = partial(objective, 
                                    big_X_inputs=big_X_inputs, 
                                    big_y_inputs=big_y_inputs, 
                                    subject_ids=subject_ids)
        
        study.optimize(
            objective_with_data, 
            n_trials=OPTIMIZATION_TRIALS,
            gc_after_trial=True,
            catch=(Exception,),
        )


        logger.info("Optimization completed successfully")
    except KeyboardInterrupt:
        logger.warning("Optimization interrupted by user")
    except Exception as e:
        logger.error(f"Study failed with error: {e}")
        import traceback
        logger.error(traceback.format_exc())
    
    # Print results even if some trials failed
    logger.info("=== Study Statistics ===")
    logger.info(f"  Number of finished trials: {len(study.trials)}")
    logger.info(f"  Number of pruned trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}")
    logger.info(f"  Number of complete trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
    logger.info(f"  Number of failed trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.FAIL])}")
    
    if study.best_trial:
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"  Value: {study.best_trial.value}")
        logger.info(f"  Params: {study.best_trial.params}")
        
        # Log detailed info about best trial
        if hasattr(study.best_trial, 'user_attrs'):
            logger.info("  Best trial details:")
            for key, value in study.best_trial.user_attrs.items():
                logger.info(f"    {key}: {value}")
    else:
        logger.warning("No best trial found - all trials may have failed")
    
    logger.info(f"=== Hyperparameter Optimization Complete at {datetime.now()} ===")
    
    logger.info("=== All Results Saved ===")
    logger.info(f"Database: {db_path}")
    logger.info(f"Log file: {log_filename}")