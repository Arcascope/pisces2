"""
HPO Visualization utilities.

This module provides comprehensive visualization of HPO results using:
- Optuna's built-in interactive Plotly visualizations
- Custom matplotlib plots for publication-quality figures
- HTML summary reports combining all visualizations
"""

from pathlib import Path
from typing import Optional, List
import json

import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
    plot_slice,
    plot_contour,
    plot_edf,
)

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments

import numpy as np


class HPOVisualizer:
    """
    Generates comprehensive visualizations for HPO studies.

    Creates both interactive HTML visualizations (Plotly) and static PNG plots
    (matplotlib) to help understand optimization progress and parameter effects.
    """

    def __init__(self, study: optuna.Study, output_dir: Path):
        """
        Initialize visualizer.

        Args:
            study: Optuna study to visualize
            output_dir: Directory to save visualizations
        """
        self.study = study
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.html_dir = self.output_dir / "html"
        self.png_dir = self.output_dir / "png"
        self.html_dir.mkdir(exist_ok=True)
        self.png_dir.mkdir(exist_ok=True)

    def generate_all_visualizations(self, create_html: bool = True, create_png: bool = True):
        """
        Generate all available visualizations.

        Args:
            create_html: Generate interactive HTML plots
            create_png: Generate static PNG plots
        """
        print("\n" + "=" * 80)
        print("GENERATING HPO VISUALIZATIONS")
        print("=" * 80)

        if len(self.study.trials) < 2:
            print("⚠️  Not enough trials to generate visualizations (need at least 2)")
            return

        if create_html:
            self._generate_html_plots()

        if create_png:
            self._generate_png_plots()

        # Create summary HTML report
        self._create_summary_report()

        print(f"✓ Visualizations saved to: {self.output_dir}")
        print("  📊 Interactive plots: " + str(self.html_dir))
        print("  📈 Static plots: " + str(self.png_dir))
        print("  📄 Summary report: " + str(self.output_dir / "summary.html"))
        print("=" * 80 + "\n")

    def _generate_html_plots(self):
        """Generate interactive HTML plots using Plotly."""
        print("  Generating interactive HTML plots...")

        try:
            # 1. Optimization History
            fig = plot_optimization_history(self.study)
            fig.write_html(str(self.html_dir / "optimization_history.html"))

            # 2. Parameter Importance
            if len(self.study.trials) >= 3:
                fig = plot_param_importances(self.study)
                fig.write_html(str(self.html_dir / "param_importances.html"))

            # 3. Parallel Coordinate Plot
            fig = plot_parallel_coordinate(self.study)
            fig.write_html(str(self.html_dir / "parallel_coordinate.html"))

            # 4. Slice Plot (individual parameter effects)
            fig = plot_slice(self.study)
            fig.write_html(str(self.html_dir / "slice_plot.html"))

            # 5. Contour Plot (parameter interactions)
            if len(self.study.best_params) >= 2:
                fig = plot_contour(self.study)
                fig.write_html(str(self.html_dir / "contour_plot.html"))

            # 6. EDF (Empirical Distribution Function)
            fig = plot_edf(self.study)
            fig.write_html(str(self.html_dir / "edf_plot.html"))

            print("    ✓ HTML plots generated")

        except Exception as e:
            print(f"    ⚠️  Error generating some HTML plots: {e}")

    def _generate_png_plots(self):
        """Generate static PNG plots using matplotlib."""
        print("  Generating static PNG plots...")

        try:
            # 1. Optimization history plot
            self._plot_optimization_history_matplotlib()

            # 2. Best value progression
            self._plot_best_value_progression()

            # 3. Parameter distribution plots
            self._plot_parameter_distributions()

            # 4. Trial timeline
            self._plot_trial_timeline()

            print("    ✓ PNG plots generated")

        except Exception as e:
            print(f"    ⚠️  Error generating some PNG plots: {e}")

    def _plot_optimization_history_matplotlib(self):
        """Plot optimization history with matplotlib."""
        fig, ax = plt.subplots(figsize=(12, 6))

        trials = [t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        trial_numbers = [t.number for t in trials]
        values = [t.value for t in trials]

        ax.scatter(trial_numbers, values, alpha=0.6, s=50, color='steelblue', label='Trial value')
        ax.plot(trial_numbers, values, alpha=0.3, color='steelblue', linewidth=1)

        # Mark best trial
        best_trial = self.study.best_trial
        ax.scatter(best_trial.number, best_trial.value, color='red', s=200,
                  marker='*', label='Best trial', zorder=5, edgecolor='darkred', linewidth=2)

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_ylabel(f'Objective Value ({self.study.direction.name})', fontsize=12)
        ax.set_title('Optimization History', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.png_dir / "optimization_history.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_best_value_progression(self):
        """Plot how the best value improves over trials."""
        fig, ax = plt.subplots(figsize=(12, 6))

        trials = [t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        trial_numbers = [t.number for t in trials]

        # Calculate running best
        if self.study.direction == optuna.study.StudyDirection.MAXIMIZE:
            best_values = np.maximum.accumulate([t.value for t in trials])
        else:
            best_values = np.minimum.accumulate([t.value for t in trials])

        ax.plot(trial_numbers, best_values, linewidth=2.5, color='darkgreen', label='Best value')
        ax.fill_between(trial_numbers, best_values, alpha=0.2, color='green')

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_ylabel(f'Best Objective Value', fontsize=12)
        ax.set_title('Best Value Progression', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add final best value annotation
        final_best = best_values[-1]
        ax.annotate(f'Final Best: {final_best:.4f}',
                   xy=(trial_numbers[-1], final_best),
                   xytext=(10, 10), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

        plt.tight_layout()
        plt.savefig(self.png_dir / "best_value_progression.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_parameter_distributions(self):
        """Plot distribution of parameter values across trials."""
        completed_trials = [t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed_trials:
            return

        param_names = list(self.study.best_params.keys())
        n_params = len(param_names)

        if n_params == 0:
            return

        # Create subplots
        n_cols = min(3, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))

        if n_params == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

        for idx, param_name in enumerate(param_names):
            ax = axes[idx]

            # Collect parameter values
            param_values = []
            trial_values = []
            for trial in completed_trials:
                if param_name in trial.params:
                    param_values.append(trial.params[param_name])
                    trial_values.append(trial.value)

            if not param_values:
                continue

            # Check if categorical or numeric
            if isinstance(param_values[0], (int, float)):
                # Scatter plot for numeric parameters
                scatter = ax.scatter(param_values, trial_values,
                                    c=trial_values, cmap='viridis',
                                    alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
                plt.colorbar(scatter, ax=ax, label='Objective Value')
                ax.set_xlabel(param_name, fontsize=10)
                ax.set_ylabel('Objective Value', fontsize=10)
            else:
                # Bar plot for categorical parameters
                unique_vals = list(set(param_values))
                val_to_idx = {v: i for i, v in enumerate(unique_vals)}
                indices = [val_to_idx[v] for v in param_values]
                scatter = ax.scatter(indices, trial_values,
                                    c=trial_values, cmap='viridis',
                                    alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
                ax.set_xticks(range(len(unique_vals)))
                ax.set_xticklabels(unique_vals, rotation=45, ha='right')
                ax.set_xlabel(param_name, fontsize=10)
                ax.set_ylabel('Objective Value', fontsize=10)

            ax.set_title(param_name, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # Hide extra subplots
        for idx in range(n_params, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        plt.savefig(self.png_dir / "parameter_distributions.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_trial_timeline(self):
        """Plot trial execution timeline."""
        completed_trials = [t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE]

        if not completed_trials or not hasattr(completed_trials[0], 'datetime_start'):
            return

        fig, ax = plt.subplots(figsize=(12, 6))

        trial_numbers = [t.number for t in completed_trials]
        durations = []

        for trial in completed_trials:
            if trial.datetime_complete and trial.datetime_start:
                duration = (trial.datetime_complete - trial.datetime_start).total_seconds()
                durations.append(duration)
            else:
                durations.append(0)

        colors = ['green' if t.value == self.study.best_value else 'steelblue'
                 for t in completed_trials]

        bars = ax.bar(trial_numbers, durations, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', alpha=0.7, label='Best trial'),
            Patch(facecolor='steelblue', alpha=0.7, label='Other trials')
        ]
        ax.legend(handles=legend_elements)

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_ylabel('Duration (seconds)', fontsize=12)
        ax.set_title('Trial Execution Timeline', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Add average duration line
        avg_duration = np.mean(durations)
        ax.axhline(y=avg_duration, color='red', linestyle='--', linewidth=2,
                  label=f'Average: {avg_duration:.1f}s')
        ax.legend()

        plt.tight_layout()
        plt.savefig(self.png_dir / "trial_timeline.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_etc_kernel(self, best_params: dict):
        """
        Plot the Gaussian kernel for the ETC model.

        Args:
            best_params: Best hyperparameters from the study
        """
        kernel_width = best_params.get("kernel_width", 101)
        half_sigma = best_params.get("half_sigma_per_kernel", 3.0)
        norm_constant = best_params.get("norm_constant", 1.0)

        # Replicate the logic from GaussianSmoothingLayer
        # sigma = kernel_width / (2.0 * half_sigma)
        sigma = kernel_width / (2.0 * half_sigma)
        
        # x is in timestamps, centered at 0
        # tf.linspace(-half_sigma_per_kernel * sigma, half_sigma_per_kernel * sigma, kernel_width)
        x = np.linspace(-half_sigma * sigma, half_sigma * sigma, kernel_width)
        kernel = np.exp(-0.5 * (x / sigma) ** 2) * norm_constant

        # Convert x to minutes (1 timestamp = 30 seconds = 0.5 minutes)
        x_minutes = x * 0.5

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x_minutes, kernel, linewidth=2, color='firebrick')
        ax.fill_between(x_minutes, kernel, alpha=0.2, color='firebrick')

        ax.set_xlabel('Time (minutes from center)', fontsize=12)
        ax.set_ylabel('Kernel Value', fontsize=12)
        ax.set_title(f'ETC Best Gaussian Kernel\n'
                     f'(σ={sigma:.2f} samples, norm={norm_constant:.2f})',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Mark center
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig(self.png_dir / "etc_best_kernel.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("    ✓ ETC kernel plot generated")

    def _create_summary_report(self):
        """Create comprehensive HTML summary report."""
        # Check if ETC kernel plot exists
        etc_plot_html = ""
        if (self.png_dir / "etc_best_kernel.png").exists():
            etc_plot_html = """
    <div class="section">
        <h2>🔬 ETC Model Kernel</h2>
        <div class="image-container">
            <img src="png/etc_best_kernel.png" alt="ETC Best Gaussian Kernel">
        </div>
    </div>
    """

        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>HPO Study Summary - {self.study.study_name}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .header h1 {{
            margin: 0 0 10px 0;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px 10px 0;
            padding: 15px 20px;
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            border-radius: 5px;
        }}
        .metric-label {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
            font-weight: bold;
        }}
        .metric-value {{
            font-size: 24px;
            color: #333;
            font-weight: bold;
        }}
        .param-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        .param-table th {{
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        .param-table td {{
            padding: 10px 12px;
            border-bottom: 1px solid #ddd;
        }}
        .param-table tr:hover {{
            background: #f8f9fa;
        }}
        iframe {{
            width: 100%;
            height: 600px;
            border: 1px solid #ddd;
            border-radius: 5px;
            margin-top: 15px;
        }}
        .image-container {{
            text-align: center;
            margin-top: 15px;
        }}
        .image-container img {{
            max-width: 100%;
            border: 1px solid #ddd;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .status-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: bold;
        }}
        .status-complete {{
            background: #d4edda;
            color: #155724;
        }}
        .status-pruned {{
            background: #fff3cd;
            color: #856404;
        }}
        .status-failed {{
            background: #f8d7da;
            color: #721c24;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🔬 Hyperparameter Optimization Summary</h1>
        <p><strong>Study:</strong> {self.study.study_name or 'Unnamed Study'}</p>
        <p><strong>Direction:</strong> {self.study.direction.name}</p>
    </div>

    <div class="section">
        <h2>📊 Overview</h2>
        <div class="metric">
            <div class="metric-label">Total Trials</div>
            <div class="metric-value">{len(self.study.trials)}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Completed</div>
            <div class="metric-value">{len([t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE])}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Pruned</div>
            <div class="metric-value">{len([t for t in self.study.trials if t.state == optuna.trial.TrialState.PRUNED])}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Failed</div>
            <div class="metric-value">{len([t for t in self.study.trials if t.state == optuna.trial.TrialState.FAIL])}</div>
        </div>
        <div class="metric">
            <div class="metric-label">Best Value</div>
            <div class="metric-value">{self.study.best_value:.6f}</div>
        </div>
    </div>

    <div class="section">
        <h2>🏆 Best Trial (#{self.study.best_trial.number})</h2>
        <table class="param-table">
            <thead>
                <tr>
                    <th>Parameter</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                {self._generate_params_table_rows(self.study.best_params)}
            </tbody>
        </table>
    </div>

    {etc_plot_html}

    <div class="section">
        <h2>📈 Static Visualizations</h2>
        <div class="image-container">
            <h3>Optimization History</h3>
            <img src="png/optimization_history.png" alt="Optimization History">
        </div>
        <div class="image-container">
            <h3>Best Value Progression</h3>
            <img src="png/best_value_progression.png" alt="Best Value Progression">
        </div>
        <div class="image-container">
            <h3>Parameter Distributions</h3>
            <img src="png/parameter_distributions.png" alt="Parameter Distributions">
        </div>
    </div>

    <div class="section">
        <h2>🎨 Interactive Visualizations</h2>

        <h3>Optimization History</h3>
        <iframe src="html/optimization_history.html"></iframe>

        {self._generate_conditional_iframe("Parameter Importances", "html/param_importances.html")}

        <h3>Parallel Coordinate Plot</h3>
        <iframe src="html/parallel_coordinate.html"></iframe>

        <h3>Slice Plot</h3>
        <iframe src="html/slice_plot.html"></iframe>

        {self._generate_conditional_iframe("Contour Plot", "html/contour_plot.html")}

        <h3>EDF Plot</h3>
        <iframe src="html/edf_plot.html"></iframe>
    </div>

    <div class="section">
        <h2>📋 All Trials</h2>
        <table class="param-table">
            <thead>
                <tr>
                    <th>Trial #</th>
                    <th>Status</th>
                    <th>Value</th>
                    <th>Parameters</th>
                </tr>
            </thead>
            <tbody>
                {self._generate_trials_table_rows()}
            </tbody>
        </table>
    </div>

    <footer style="text-align: center; margin-top: 40px; padding: 20px; color: #666;">
        <p>Generated by pisces2 HPO module</p>
    </footer>
</body>
</html>
"""

        summary_path = self.output_dir / "summary.html"
        with open(summary_path, 'w') as f:
            f.write(html_content)

    def _generate_params_table_rows(self, params: dict) -> str:
        """Generate HTML table rows for parameters."""
        rows = []
        for param_name, param_value in params.items():
            if isinstance(param_value, float):
                value_str = f"{param_value:.6f}"
            else:
                value_str = str(param_value)
            rows.append(f"<tr><td><strong>{param_name}</strong></td><td>{value_str}</td></tr>")
        return "\n".join(rows)

    def _generate_trials_table_rows(self) -> str:
        """Generate HTML table rows for all trials."""
        rows = []
        for trial in self.study.trials:
            state_class = {
                optuna.trial.TrialState.COMPLETE: "status-complete",
                optuna.trial.TrialState.PRUNED: "status-pruned",
                optuna.trial.TrialState.FAIL: "status-failed",
            }.get(trial.state, "")

            state_badge = f'<span class="status-badge {state_class}">{trial.state.name}</span>'
            value_str = f"{trial.value:.6f}" if trial.value is not None else "N/A"

            params_str = ", ".join([f"{k}={v}" for k, v in trial.params.items()])
            if len(params_str) > 100:
                params_str = params_str[:100] + "..."

            rows.append(f"""
                <tr>
                    <td><strong>#{trial.number}</strong></td>
                    <td>{state_badge}</td>
                    <td>{value_str}</td>
                    <td><small>{params_str}</small></td>
                </tr>
            """)
        return "\n".join(rows)

    def _generate_conditional_iframe(self, title: str, path: str) -> str:
        """Generate iframe HTML only if file exists."""
        full_path = self.output_dir / path
        if full_path.exists():
            return f"""
        <h3>{title}</h3>
        <iframe src="{path}"></iframe>
            """
        return ""
