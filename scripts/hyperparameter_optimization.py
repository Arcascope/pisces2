# Run with `CUDA_LAUNCH_BLOCKING=1 python hyperparameter_optimization.py`
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DISABLE_MKL"] = "1"

OUTPUT_DIR = "/workspaces/arcascope/pisces2/paper_results/HPO"
NUM_CLASSES = 4
CLASS_WEIGHTS = [10.0, 0.2, 1.0, 1.0]
CLASS_NAMES = ["Wake", "Light", "Deep", "REM"]
TIME_STEPS = 2048
FEATURES = 5
INPUT_SHAPE = (TIME_STEPS, FEATURES)
EPOCHS = 50
BATCH_SIZE = 28

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            # Optional: Set a hard memory limit to prevent OOM
            # tf.config.experimental.set_virtual_device_configuration(
            #     gpu,
            #     [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=6144)]  # 6GB limit
            # )
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.keras.mixed_precision.set_global_policy('float32')
tf.config.optimizer.set_jit(False)

import gc
import sys
import logging
from datetime import datetime
import keras
import optuna
import pickle
import numpy as np
from keras import layers
import pisces2_scoring as p2s
import pisces2.learning as plearn
from optuna.visualization import plot_param_importances, plot_slice, plot_parallel_coordinate, plot_contour, plot_optimization_history

# Try to import nvidia-ml-py for total GPU memory monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    print("Warning: pynvml not available. Install with: pip install nvidia-ml-py")


def log_gpu_memory(trial_number, stage=""):
    """Log both TensorFlow and total GPU memory usage."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get TensorFlow memory info
        tf_memory = tf.config.experimental.get_memory_info('GPU:0')
        tf_current = tf_memory['current'] / 1e9
        tf_peak = tf_memory['peak'] / 1e9
        
        if NVML_AVAILABLE:
            try:
                # Get total GPU memory info
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                total_used = info.used / 1e9
                total_total = info.total / 1e9
                
                logger.info(f"Trial {trial_number} {stage}- TF memory: {tf_current:.2f}GB (peak: {tf_peak:.2f}GB), "
                           f"Total GPU: {total_used:.2f}GB / {total_total:.2f}GB")
            except Exception as e:
                logger.warning(f"Could not get total GPU memory: {e}")
                logger.info(f"Trial {trial_number} {stage}- TF memory: {tf_current:.2f}GB (peak: {tf_peak:.2f}GB)")
        else:
            logger.info(f"Trial {trial_number} {stage}- TF memory: {tf_current:.2f}GB (peak: {tf_peak:.2f}GB)")
            
    except Exception as e:
        logger.warning(f"Could not get GPU memory info: {e}")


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
                if any(skip_pattern in message for skip_pattern in [
                    'Epoch ', '/s', 'ETA:', '█', '\r', 'loss:', 'val_loss:'
                ]):
                    return  # Skip these messages
                self.level(message.strip())

        def flush(self):
            pass

    # Redirect stdout and stderr
    sys.stdout = LoggerWriter(logger.info)
    sys.stderr = LoggerWriter(logger.error)
    
    logger.info(f"Logging initialized. Log file: {log_filename}")
    logger.info(f"TensorFlow version: {tf.__version__}")
    logger.info(f"Script started at: {datetime.now()}")
    
    return logger, log_filename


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
        num_classes: int=p2s.NUM_CLASSES,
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


def get_fake_data():
    n_subjects = 10
    T, F = 2048, 5
    X_list, y_list = [], []
    for _ in range(n_subjects):
        X_list.append(np.random.rand(T, F).astype(np.float32))
        y_list.append(np.random.randint(0, 4, size=(T,), dtype=np.int32))

    # Force dense arrays with consistent dtype (not object)
    big_X_inputs = np.stack(X_list, axis=0)   # (S,earT, F)
    big_y_inputs = np.stack(y_list, axis=0)   # (S, T)
    subject_ids = np.arange(n_subjects)

    return big_X_inputs, big_y_inputs, subject_ids


def get_data(
        data_dir: str = "/workspaces/arcascope/pisces2/paper_results/feature_cache",
        dataset_name: str = "walch_et_al",
        extension: str = ".pkl",
        max_input_len: int = 2048,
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
    
    max_y_len = max([y.shape[0] for y in all_y_sequences])
    max_X_len = max([x.shape[0] for x in all_X_sequences])
    max_y_len = min(
        int(
            2 ** np.ceil(np.log2(max_y_len))
        ),  # Round up to nearest power of 2
        max_input_len
    )
    max_X_len = min(
        int(
            2 ** np.ceil(np.log2(max_X_len))
        ),  # Round up to nearest power of 2
        max_input_len
    )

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


def masked_focal_loss(y_true, y_pred_logits, num_classes=NUM_CLASSES, focal_gamma=2.0, focal_alpha=CLASS_WEIGHTS):
    """Focal loss ignoring -1 labels."""
    if num_classes == 1:
        # Binary focal loss (original implementation) - DO NOT CHANGE
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, tf.shape(y_pred_logits))
        gamma = focal_gamma
        mask = tf.not_equal(y_true, -1.0)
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

        mask = tf.cast(tf.not_equal(y_true_flat, -1), tf.float32)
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


def objective(trial): 
    logger = logging.getLogger(__name__)
    try: 
        logger.info(f"=== Trial {trial.number} Started ===")
        
        # Log memory at trial start
        log_gpu_memory(trial.number, "start")

        seed = 42 + trial.number
        tf.random.set_seed(seed)  # different seed per trial
        trial.set_user_attr("seed", seed)
        trial.set_user_attr("epochs", EPOCHS)
        trial.set_user_attr("batch_size", BATCH_SIZE)

        # Step 1: Suggest base_filters (no restrictions)
        base_filters = trial.suggest_categorical("base_filters", [2, 4, 6])
        
        # Step 2: Determine valid filters_multiplier based on base_filters
        valid_mult_for_base = {}
        for bf in [2, 4, 6]:
            valid_mult = []
            for fm in [1, 2, 4]:
                main_final = bf * (fm ** 2)
                wide_final = bf
                total_features = main_final + wide_final
                # Check if at least one num_heads works for this combination
                for nh in [1, 2, 4, 6]:
                    if (total_features >= nh and 
                        total_features % nh == 0 and 
                        (total_features // nh) >= 4):
                        valid_mult.append(fm)
                        break  # No need to check more num_heads for this fm
            valid_mult_for_base[bf] = list(set(valid_mult))  # Remove duplicates
        
        filters_multiplier = trial.suggest_categorical(
            "filters_multiplier", 
            valid_mult_for_base[base_filters]
        )
        
        # Step 3: Determine valid num_heads based on base_filters and filters_multiplier
        main_final = base_filters * (filters_multiplier ** 2)
        wide_final = base_filters
        total_features = main_final + wide_final
        
        valid_heads = []
        for nh in [1, 2, 4, 6]:
            if (total_features >= nh and 
                total_features % nh == 0 and 
                (total_features // nh) >= 4):
                valid_heads.append(nh)
        
        num_heads = trial.suggest_categorical("num_heads", valid_heads)
        
        # At this point, the combination is guaranteed to be valid
        key_dim = total_features // num_heads
        combo_info = {
            'base_filters': base_filters,
            'filters_multiplier': filters_multiplier,
            'num_heads': num_heads,
            'total_features': total_features,
            'key_dim': key_dim
        }
        trial.set_user_attr("combo_info", combo_info)
        
        # Define all parameters including the attention ones
        params = {
            "kernel_width": trial.suggest_categorical("kernel_width", [31, 61, 91]),
            "base_filters": base_filters,
            "base_dilation": trial.suggest_categorical("base_dilation", [1, 2, 4]),
            "dilation_multiplier": trial.suggest_categorical("dilation_multiplier", [1, 2, 4]),
            "filters_multiplier": filters_multiplier,
            "num_heads": num_heads,
            "l1reg": trial.suggest_float("l1reg", 1e-6, 1e-2, log=True),
            "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        }
        
        logger.info(f"Trial {trial.number} parameters: {params}")
        logger.info(f"Trial {trial.number} attention combo: {combo_info}")

        val_scores = []
        fold_metrics = []
        
        logger.info(f"Trial {trial.number}: Loading data...")
        big_X_inputs, big_y_inputs, subject_ids = get_data()
        logger.info(f"Trial {trial.number}: Data loaded. Shape: {big_X_inputs.shape}")

        # LOO CV
        rng = np.random.RandomState(seed)
        test_subjects = rng.choice(len(subject_ids), size=15, replace=False)
        logger.info(f"Trial {trial.number}: Starting {len(test_subjects)}-fold cross-validation")
        
        for fold_idx, test_idx in enumerate(test_subjects):
            logger.info(f"Trial {trial.number} - Fold {fold_idx+1}/{len(test_subjects)}: Subject {subject_ids[test_idx]}")
            # ---- (re)build model for this fold
            classifier = HPOClassifier()
            training_metrics = [plearn.MaskedMetrics.masked_accuracy]
            for idx in range(NUM_CLASSES):
                training_metrics.append(
                    plearn.MaskedMetrics.get_class_accuracy(
                        idx, class_name=CLASS_NAMES[idx]
                    )
                )
            model_params = {k: v for k, v in params.items() if k not in ["lr", "weight_decay"]}
            plearn.MaskedMetrics.num_classes = NUM_CLASSES
            loss = masked_focal_loss

            model = classifier.create_model(input_shape=INPUT_SHAPE, **model_params)
            optimizer = keras.optimizers.AdamW(
                learning_rate=params["lr"], 
                weight_decay=params["weight_decay"],
                clipnorm=1.0)
            model.compile(
                optimizer=optimizer,
                loss=loss,
                metrics=training_metrics,
            )

            # Log memory after model creation
            log_gpu_memory(trial.number, f"fold {fold_idx+1} - after model creation")

            # ---- data split
            X_test = big_X_inputs[test_idx][None, ...]
            y_test = big_y_inputs[test_idx][None, ...]

            all_idxs = np.arange(len(subject_ids))
            train_pool = all_idxs[all_idxs != test_idx]

            inner_val_idx = rng.choice(train_pool, size=1, replace=False)[0]
            train_idxs = train_pool[train_pool != inner_val_idx]

            X_val = big_X_inputs[inner_val_idx][None, ...]
            y_val = big_y_inputs[inner_val_idx][None, ...]

            X_train = big_X_inputs[train_idxs]
            y_train = big_y_inputs[train_idxs]

            # ---- training
            monitor_metric = "val_masked_accuracy"
            metric_mode = "max"
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor=monitor_metric, 
                    mode=metric_mode, 
                    patience=15, 
                    restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(
                    monitor=monitor_metric,
                    factor=0.8,
                    patience=15,
                    min_lr=1e-6,
                    verbose=0,
                    mode=metric_mode,
                ),
                # This callback allows Optuna to stop unpromising trials early
                # optuna.integration.KerasPruningCallback(trial, 
                #                                         "val_masked_accuracy", 
                #                                         interval=10),
                # Custom progress logging (optional - uncomment if you want some progress info)
                # CustomProgressCallback(trial.number, fold_idx, log_every_n_epochs=10)
            ]
            history = model.fit(
                X_train,
                y_train,
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=0,
            )

            # Log memory after training
            log_gpu_memory(trial.number, f"fold {fold_idx+1} - after training")

            # Evaluate on the held-out subject
            eval_names = model.metrics_names
            val_score = dict(zip(eval_names, model.evaluate(X_test, y_test, verbose=0)))
            val_scores.append(float(val_score.get("masked_accuracy", list(val_score.values())[1])))
            logger.info(f"Trial {trial.number} - Fold {fold_idx+1}/{len(test_subjects)}: Val accuracy: {val_scores[-1]:.4f}")

            metrics = {
                "fold": fold_idx,
                "masked_accuracy": float(val_scores[-1]),
                # add anything else you compute:
                # "loss": float(...),
                # "wake_acc": float(...),
                # "deep_acc": float(...),
            }
            fold_metrics.append(metrics)
            # report intermediate value so the dashboard shows progress
            trial.report(metrics["masked_accuracy"], step=fold_idx)
            # if trial.should_prune():
            #     # store what we got so far even if pruned
            #     trial.set_user_attr("fold_metrics", fold_metrics)
            #     logger.info(f"Trial {trial.number} pruned at fold {fold_idx+1}")
            #     raise optuna.TrialPruned()

            # ---- cleanup
            # Clear callbacks first (before clearing session)
            if 'callbacks' in locals():
                del callbacks
            if 'history' in locals():
                del history
            # Delete model and optimizer explicitly
            if 'model' in locals():
                del model
            if 'optimizer' in locals():
                del optimizer
            # Delete data arrays
            del X_train, y_train, X_val, y_val, X_test, y_test
            # Clear Keras session
            keras.backend.clear_session()
            # Clear CUDA cache if available
            try:
                tf.config.experimental.reset_memory_stats('GPU:0')
            except (AttributeError, ValueError):
                pass
            # Force garbage collection multiple times
            for _ in range(3):
                gc.collect()
            # Additional TensorFlow cleanup
            try:
                tf.experimental.async_clear_error()
            except AttributeError:
                pass 

            # Log memory after cleanup
            log_gpu_memory(trial.number, f"fold {fold_idx+1} - after cleanup")

        # store per-fold breakdown + params explicitly
        trial.set_user_attr("fold_metrics", fold_metrics)
        # Optionally store the *median* too; sometimes more stable than mean
        trial.set_user_attr("median_acc", float(np.median([m["masked_accuracy"] for m in fold_metrics])))
        
        final_score = np.mean(val_scores)
        logger.info(f"Trial {trial.number} completed - Final score: {final_score:.4f} (mean), {np.median(val_scores):.4f} (median)")
        
        return final_score
    
    except ZeroDivisionError as e:
        logger.error(f"Trial {trial.number} failed with ZeroDivisionError: {e}")
        logger.error(f"Parameters: {params}")
        # Return worst possible score instead of crashing
        return 0.0
        
    except (tf.errors.ResourceExhaustedError, tf.errors.InternalError) as e:
        logger.error(f"Trial {trial.number} failed with TensorFlow error: {e}")
        # Return worst possible score for resource issues
        return 0.0
        
    except Exception as e:
        logger.error(f"Trial {trial.number} failed with unexpected error: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(traceback.format_exc())
        # Return worst possible score instead of crashing entire study
        return 0.0

    finally:
        # Trial-level cleanup
        tf.keras.backend.clear_session()
        try:
            tf.config.experimental.reset_memory_stats('GPU:0')
        except (AttributeError, ValueError):
            pass
        for _ in range(3):
            gc.collect()
        
        # Log final memory state
        log_gpu_memory(trial.number, "final cleanup")
        
        logger.info(f"Trial {trial.number} cleanup complete")

if __name__ == '__main__':
    # Initialize logging first
    logger, log_filename = setup_logging()
    
    logger.info("=== Hyperparameter Optimization Started ===")
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    
    # Log conditional suggestion approach
    logger.info("Using conditional parameter suggestions for attention parameters")
    logger.info("Parameters will be suggested in order: base_filters -> filters_multiplier -> num_heads")
    logger.info("This ensures only valid combinations are tried while maintaining individual parameter analysis")
    
    # delete any existing study with this name
    db_path = os.path.join(OUTPUT_DIR, "sleep_hpo.db")
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.info("Removed existing sleep_hpo.db")
    
    csv_top20_path = os.path.join(OUTPUT_DIR, "sleep_hpo_top20.csv")
    if os.path.exists(csv_top20_path):
        os.remove(csv_top20_path)
        logger.info("Removed existing sleep_hpo_top20.csv")
    
    # delete the html files if they exist
    viz_files = [
        "viz_param_importance.html",
        "viz_slice.html",
        "viz_parallel.html",
        "viz_contour.html",
        "viz_history.html",
    ]
    for viz_file in viz_files:
        viz_path = os.path.join(OUTPUT_DIR, viz_file)
        if os.path.exists(viz_path):
            os.remove(viz_path)
            logger.info(f"Removed existing {viz_file}")

    logger.info("Creating Optuna study...")
    study = optuna.create_study(
        study_name="sleep_hpo",
        direction="maximize",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        pruner=optuna.pruners.SuccessiveHalvingPruner()
    )
    
    logger.info("Starting optimization...")
    try:
        study.optimize(
            objective, 
            n_trials=20,
            gc_after_trial=True,
            catch=(Exception,)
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
    logger.info(f"Full log saved to: {log_filename}")
    
    # Generate and save visualizations
    logger.info("Generating visualizations...")
    try:
        # Parameter importance plot
        fig = plot_param_importances(study)
        fig.write_html(os.path.join(OUTPUT_DIR, "viz_param_importance.html"))
        logger.info("Saved parameter importance plot")
        
        # Slice plot
        fig = plot_slice(study)
        fig.write_html(os.path.join(OUTPUT_DIR, "viz_slice.html"))
        logger.info("Saved slice plot")
        
        # Parallel coordinate plot
        fig = plot_parallel_coordinate(study)
        fig.write_html(os.path.join(OUTPUT_DIR, "viz_parallel.html"))
        logger.info("Saved parallel coordinate plot")
        
        # Contour plot
        fig = plot_contour(study)
        fig.write_html(os.path.join(OUTPUT_DIR, "viz_contour.html"))
        logger.info("Saved contour plot")
        
        # Optimization history
        fig = plot_optimization_history(study)
        fig.write_html(os.path.join(OUTPUT_DIR, "viz_history.html"))
        logger.info("Saved optimization history plot")
        
        logger.info("All visualizations saved successfully")
    except Exception as e:
        logger.error(f"Error generating visualizations: {e}")
    
    logger.info("=== All Results Saved ===")
    logger.info(f"Database: {db_path}")
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Visualizations: {OUTPUT_DIR}/viz_*.html")