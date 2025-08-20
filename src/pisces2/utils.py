import subprocess
from pathlib import Path
import sys


def get_git_commit_hash():
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"
    
def convert_bytes(nbytes, units="MB"):
    """Convert bytes to the specified units (KB, MB, GB)."""
    units = units.upper()
    if units == "KB":
        return nbytes / 1024
    elif units == "MB":
        return nbytes / (1024 ** 2)
    elif units == "GB":
        return nbytes / (1024 ** 3)
    else:
        raise ValueError("Unsupported unit. Use 'KB', 'MB', or 'GB'.")

def get_memory_size(obj, units="MB"):
    nbytes = 0
    if hasattr(obj, 'nbytes'): # numpy array
        nbytes = obj.nbytes
    
    elif hasattr(obj, 'numpy'): # tf/torch tensor
        nbytes = obj.numpy().nbytes
    elif hasattr(obj, '__array__'): # pandas series/dataframe
        nbytes = obj.__array__().nbytes
    else: # fallback
        nbytes = sys.getsizeof(obj)
    return convert_bytes(nbytes, units)

def nuke_memory(threshold_gb=20):
    """Force cleanup if memory usage exceeds threshold."""
    import psutil
    import gc
    
    process = psutil.Process()
    mem_gb = process.memory_info().rss / 1e9
    
    if mem_gb > threshold_gb:
        print(f"Memory usage {mem_gb:.1f}GB exceeds threshold, forcing cleanup...")
        
        # Clear all TensorFlow state
        tf.keras.backend.clear_session()
        
        # Force garbage collection
        for _ in range(3):
            gc.collect()
        
        # Optional: restart TensorFlow
        # This is drastic but effective
        import sys
        tf_modules = [m for m in sys.modules if 'tensorflow' in m]
        for m in tf_modules:
            del sys.modules[m]
        
        # Re-import
        import tensorflow as tf
        tf.config.run_functions_eagerly(True)
        
        return True
    return False