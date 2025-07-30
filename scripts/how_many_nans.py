import numpy as np
import tensorflow as tf
import keras

# Path to the saved model
RUN_ID = "2025-07-28_18-22_a804e3fbea3996d606de6608ea2e7f71844a7843"
SUB_ID = "5498603"
model_path = f"/workspace/results/sleep_stage_results_multi/walch_et_al/{RUN_ID}/cache/final/model_walch_et_al_{SUB_ID}.keras"

# Load the model
model = keras.models.load_model(model_path, compile=False)

# Get the input shape
input_shape = model.input_shape


# random input tensor for testing
x = np.random.normal(size=(1, *input_shape[1:]))
y = model.predict(x)

# set a single pixel to nan in the middle, count number of nans in the output
x[0, *[input_shape[i] // 2 for i in range(1, len(input_shape))]] = float('nan')
y_nan = model.predict(x)
nan_in = tf.math.count_nonzero(tf.math.is_nan(x))
nan_count = tf.math.count_nonzero(tf.math.is_nan(y_nan))
print(f"Model input shape: {input_shape}")
print(f"Model output shape: {y.shape}")

print(">" * 50)
print(f">>>> Number of NaNs in input: {nan_in.numpy()}")
for i in range(y_nan.shape[2]):
    print(f">>>> Output channel {i} nans: {tf.math.count_nonzero(tf.math.is_nan(y_nan[0, :, i])).numpy()}")
print(">" * 50)