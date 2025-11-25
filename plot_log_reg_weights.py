import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy import stats
import h5py
import zipfile
import tempfile

def gaussian(x, amplitude, mean, std):
    """Gaussian function for curve fitting."""
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std ** 2))

def extract_weights_from_keras(model_path):
    """Extract weights directly from .keras file without loading the model."""
    with zipfile.ZipFile(model_path, 'r') as z:
        weights_data = z.read('model.weights.h5')
        
        # Write to temp file and read with h5py
        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
            tmp.write(weights_data)
            tmp_path = tmp.name
        
        weights_dict = {}
        with h5py.File(tmp_path, 'r') as f:
            # Get the final_block conv weights
            kernel = f['final_block/conv/vars/0'][()]
            bias = f['final_block/conv/vars/1'][()]
            weights_dict['kernel'] = kernel
            weights_dict['bias'] = bias
        
        Path(tmp_path).unlink()  # Clean up
        
    return weights_dict

def load_and_plot_kernels(model_dir="new_results/LogReg-tr-healthy/training_artifacts/"):
    """Load all .keras models and create histograms of kernel weights and biases."""
    
    model_path = Path(model_dir)
    model_files = sorted(model_path.glob("*.keras"))
    
    if not model_files:
        print(f"No .keras files found in {model_dir}")
        return
    
    print(f"Found {len(model_files)} model files")
    
    # Collect all weights from all models
    all_weights = []
    all_biases = []
    
    for model_file in model_files:
        print(f"Processing: {model_file.name}")
        
        try:
            # Extract weights directly
            weights_dict = extract_weights_from_keras(model_file)
            
            kernel = weights_dict['kernel']
            bias = weights_dict['bias']
            
            print(f"  Kernel shape: {kernel.shape}")
            print(f"  Bias shape: {bias.shape}")
            
            # Flatten and append all kernel weights
            all_weights.extend(kernel.flatten())
            all_biases.extend(bias.flatten())
            
        except Exception as e:
            print(f"  ERROR processing {model_file.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Convert to numpy arrays
    all_weights = np.array(all_weights)
    all_biases = np.array(all_biases)
    
    print(f"\nTotal weights collected: {len(all_weights)}")
    print(f"Total biases collected: {len(all_biases)}")
    print(f"Weight statistics: mean={np.mean(all_weights):.4f}, std={np.std(all_weights):.4f}")
    print(f"Bias statistics: mean={np.mean(all_biases):.4f}, std={np.std(all_biases):.4f}")
    
    # Create two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # ===== Plot 1: Kernel weights with Student's t-distribution =====
    counts, bins, patches = ax1.hist(all_weights, bins=50, alpha=0.7, 
                                      label=f'Kernel weights (n={len(all_weights)})', 
                                      color='blue', edgecolor='black', density=True)
    
    # Fit Student's t-distribution
    df, loc, scale = stats.t.fit(all_weights)
    print(f"\nStudent's t-distribution fit for kernel weights:")
    print(f"  Degrees of freedom (df): {df:.4f}")
    print(f"  Location (mean): {loc:.4f}")
    print(f"  Scale (std): {scale:.4f}")
    
    # Generate x values for the fitted distribution
    x = np.linspace(all_weights.min(), all_weights.max(), 1000)
    fitted_t = stats.t.pdf(x, df, loc, scale)
    ax1.plot(x, fitted_t, 'r-', linewidth=2, 
             label=f"Student's t (df={df:.2f}, μ={loc:.4f}, σ={scale:.4f})")
    
    # Also fit and plot Gaussian for comparison
    mu, sigma = np.mean(all_weights), np.std(all_weights)
    fitted_gaussian = stats.norm.pdf(x, mu, sigma)
    ax1.plot(x, fitted_gaussian, 'g--', linewidth=2, 
             label=f'Gaussian (μ={mu:.4f}, σ={sigma:.4f})')
    
    ax1.set_xlabel('Weight Value')
    ax1.set_ylabel('Density')
    ax1.set_title(f'Distribution of Kernel Weights\n({len(model_files)} models)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    
    # ===== Plot 2: Biases =====
    if len(all_biases) > 0:
        ax2.hist(all_biases, bins=20, alpha=0.7, 
                label=f'Biases (n={len(all_biases)})', 
                color='red', edgecolor='black')
        
        ax2.set_xlabel('Bias Value')
        ax2.set_ylabel('Count')
        ax2.set_title(f'Distribution of Biases\n({len(model_files)} models)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axvline(x=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
        
        # Print individual bias values if there aren't too many
        if len(all_biases) <= 20:
            print(f"\nBias values: {all_biases}")
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(model_dir) / "weight_histogram.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    plt.show()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", action='store', required=False)
    args = parser.parse_args()
    load_and_plot_kernels(args.dir)