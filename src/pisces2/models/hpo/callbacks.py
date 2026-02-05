"""
HPO Callbacks for live progress tracking and visualization updates.

This module provides Optuna callbacks that:
- Print progress updates during optimization
- Generate visualizations at checkpoints
- Save intermediate results
"""

from pathlib import Path
from typing import Optional

import optuna
from optuna.study import Study
from optuna.trial import FrozenTrial

from .visualizations import HPOVisualizer


class ProgressCallback:
    """
    Callback to print progress updates during optimization.

    Displays trial number, value, and parameters after each trial completes.
    """

    def __init__(self, study_name: Optional[str] = None):
        """
        Initialize progress callback.

        Args:
            study_name: Optional study name to display
        """
        self.study_name = study_name
        self.best_value = None
        self.best_trial_number = None

    def __call__(self, study: Study, trial: FrozenTrial) -> None:
        """
        Called after each trial completes.

        Args:
            study: Optuna study
            trial: Completed trial
        """
        if trial.state == optuna.trial.TrialState.COMPLETE:
            # Check if this is a new best
            is_new_best = False
            if self.best_value is None:
                is_new_best = True
                self.best_value = trial.value
                self.best_trial_number = trial.number
            else:
                if study.direction == optuna.study.StudyDirection.MAXIMIZE:
                    if trial.value > self.best_value:
                        is_new_best = True
                        self.best_value = trial.value
                        self.best_trial_number = trial.number
                else:
                    if trial.value < self.best_value:
                        is_new_best = True
                        self.best_value = trial.value
                        self.best_trial_number = trial.number

            # Print trial info
            status = "🌟 NEW BEST" if is_new_best else "✓"
            print(f"\n{status} Trial #{trial.number} complete:")
            print(f"  Value: {trial.value:.6f}")

            # Print top 3 most important parameters
            if len(trial.params) <= 5:
                # If few parameters, show all
                for param, value in trial.params.items():
                    if isinstance(value, float):
                        print(f"  {param}: {value:.4f}")
                    else:
                        print(f"  {param}: {value}")
            else:
                # Show first 3 and indicate there are more
                shown = 0
                for param, value in trial.params.items():
                    if shown >= 3:
                        break
                    if isinstance(value, float):
                        print(f"  {param}: {value:.4f}")
                    else:
                        print(f"  {param}: {value}")
                    shown += 1
                if len(trial.params) > 3:
                    print(f"  ... and {len(trial.params) - 3} more parameters")

            # Print current best
            if not is_new_best and self.best_value is not None:
                print(f"  Current best: {self.best_value:.6f} (Trial #{self.best_trial_number})")

        elif trial.state == optuna.trial.TrialState.PRUNED:
            print(f"\n✂️  Trial #{trial.number} pruned")

        elif trial.state == optuna.trial.TrialState.FAIL:
            print(f"\n❌ Trial #{trial.number} failed: {trial.value}")


class VisualizationCallback:
    """
    Callback to generate visualizations at regular intervals.

    Creates visualization checkpoints during optimization to monitor progress.
    """

    def __init__(
        self,
        output_dir: Path,
        checkpoint_frequency: int = 5,
        create_html: bool = True,
        create_png: bool = True,
    ):
        """
        Initialize visualization callback.

        Args:
            output_dir: Directory to save visualizations
            checkpoint_frequency: Generate visualizations every N trials
            create_html: Generate interactive HTML plots
            create_png: Generate static PNG plots
        """
        self.output_dir = Path(output_dir)
        self.checkpoint_frequency = checkpoint_frequency
        self.create_html = create_html
        self.create_png = create_png
        self.trial_count = 0

    def __call__(self, study: Study, trial: FrozenTrial) -> None:
        """
        Called after each trial completes.

        Args:
            study: Optuna study
            trial: Completed trial
        """
        if trial.state == optuna.trial.TrialState.COMPLETE:
            self.trial_count += 1

            # Generate visualizations at checkpoints
            if self.trial_count % self.checkpoint_frequency == 0:
                print(f"\n📊 Generating checkpoint visualizations (trial {self.trial_count})...")

                try:
                    visualizer = HPOVisualizer(study, self.output_dir)
                    visualizer.generate_all_visualizations(
                        create_html=self.create_html,
                        create_png=self.create_png
                    )
                except Exception as e:
                    print(f"⚠️  Error generating visualizations: {e}")


class BestTrialSaver:
    """
    Callback to save best trial configuration after each improvement.

    Automatically saves the best model configuration whenever a new best trial
    is found, ensuring you don't lose the best result even if optimization crashes.
    """

    def __init__(self, output_path: Path):
        """
        Initialize best trial saver.

        Args:
            output_path: Path to save best trial JSON
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.best_value = None

    def __call__(self, study: Study, trial: FrozenTrial) -> None:
        """
        Called after each trial completes.

        Args:
            study: Optuna study
            trial: Completed trial
        """
        if trial.state == optuna.trial.TrialState.COMPLETE:
            # Check if this is a new best
            is_new_best = False
            if self.best_value is None:
                is_new_best = True
            else:
                if study.direction == optuna.study.StudyDirection.MAXIMIZE:
                    is_new_best = trial.value > self.best_value
                else:
                    is_new_best = trial.value < self.best_value

            if is_new_best:
                self.best_value = trial.value

                # Save best trial
                import json
                best_data = {
                    "trial_number": trial.number,
                    "value": trial.value,
                    "params": trial.params,
                    "datetime_complete": str(trial.datetime_complete) if trial.datetime_complete else None,
                }

                with open(self.output_path, 'w') as f:
                    json.dump(best_data, f, indent=2)

                print(f"💾 Saved new best trial to: {self.output_path}")


def create_standard_callbacks(
    output_dir: Optional[Path] = None,
    checkpoint_frequency: int = 5,
    study_name: Optional[str] = None,
) -> list:
    """
    Create standard set of HPO callbacks.

    Args:
        output_dir: Directory for visualizations and saves
        checkpoint_frequency: Visualizations every N trials
        study_name: Optional study name for progress display

    Returns:
        List of callback functions
    """
    callbacks = [ProgressCallback(study_name=study_name)]

    if output_dir:
        output_dir = Path(output_dir)
        callbacks.append(
            VisualizationCallback(
                output_dir=output_dir / "visualizations",
                checkpoint_frequency=checkpoint_frequency,
                create_html=True,
                create_png=True,
            )
        )
        callbacks.append(
            BestTrialSaver(output_path=output_dir / "best_trial_checkpoint.json")
        )

    return callbacks
