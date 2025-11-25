# TODO: refactor to use new pisces2 functions
import os
import optuna
from pathlib import Path

PISCES_DIR = Path(__file__).parent.parent if __file__ else Path.cwd()
OUTPUT_DIR = PISCES_DIR / "paper_results/HPO"
STORAGE = f"sqlite:///{OUTPUT_DIR}/sleep_hpo.db"

import sqlite3
import json


def inspect_database_schema():
    """Inspect the database schema to understand the structure."""
    db_path = f"{OUTPUT_DIR}/sleep_hpo.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Get all table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    print("Tables in database:")
    for table in tables:
        print(f"  {table[0]}")
    
    # Get schema for each table
    for table in tables:
        table_name = table[0]
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = cursor.fetchall()
        print(f"\n{table_name} columns:")
        for col in columns:
            print(f"  {col[1]} ({col[2]})")

    conn.close()


def clean_study_direct_db(suffix: str = "_clean"):
    """Create a clean study by directly manipulating the database tables."""
    
    # Load original study to understand the structure
    original_study = optuna.load_study(study_name="sleep_hpo", storage=STORAGE)
    
    # Connect to original database
    original_db_path = f"{OUTPUT_DIR}/sleep_hpo.db"
    conn = sqlite3.connect(original_db_path)
    cursor = conn.cursor()
    
    # Get study_id
    cursor.execute("SELECT study_id FROM studies WHERE study_name = 'sleep_hpo'")
    study_id = cursor.fetchone()[0]
    
    # Find trials with value > 0.0
    cursor.execute("""
        SELECT t.trial_id, t.number, tv.value 
        FROM trials t 
        JOIN trial_values tv ON t.trial_id = tv.trial_id 
        WHERE t.study_id = ? AND t.state = 'COMPLETE' AND tv.value > 0.0
        ORDER BY t.number
    """, (study_id,))
    
    valid_trials = cursor.fetchall()
    print(f"Found {len(valid_trials)} trials with value > 0.0")
    
    if len(valid_trials) == 0:
        print("No valid trials to copy.")
        conn.close()
        return
    
    # Create clean database
    clean_db_path = f"{OUTPUT_DIR}/sleep_hpo{suffix}.db"
    if os.path.exists(clean_db_path):
        os.remove(clean_db_path)
    
    # Create new study to get the database structure
    clean_storage = f"sqlite:///{clean_db_path}"
    clean_study = optuna.create_study(study_name=f"sleep_hpo{suffix}", storage=clean_storage, direction=original_study.direction)
    
    # Connect to clean database
    clean_conn = sqlite3.connect(clean_db_path)
    clean_cursor = clean_conn.cursor()
    
    # Get clean study_id
    clean_cursor.execute(f"SELECT study_id FROM studies WHERE study_name = 'sleep_hpo{suffix}'")
    clean_study_id = clean_cursor.fetchone()[0]
    
    print("Copying valid trials to clean database...")
    
    try:
        for i, (original_trial_id, original_number, value) in enumerate(valid_trials):
            # Insert trial record
            cursor.execute("""
                SELECT trial_id, number, study_id, state, datetime_start, datetime_complete 
                FROM trials WHERE trial_id = ?
            """, (original_trial_id,))
            trial_data = cursor.fetchone()
            
            clean_cursor.execute("""
                INSERT INTO trials (number, study_id, state, datetime_start, datetime_complete)
                VALUES (?, ?, ?, ?, ?)
            """, (i, clean_study_id, trial_data[3], trial_data[4], trial_data[5]))
            
            new_trial_id = clean_cursor.lastrowid
            
            # Copy trial_values
            cursor.execute("SELECT objective, value, value_type FROM trial_values WHERE trial_id = ?", (original_trial_id,))
            trial_values = cursor.fetchall()
            for tv in trial_values:
                clean_cursor.execute("""
                    INSERT INTO trial_values (trial_id, objective, value, value_type)
                    VALUES (?, ?, ?, ?)
                """, (new_trial_id, tv[0], tv[1], tv[2]))
            
            # Copy trial_params
            cursor.execute("SELECT param_name, param_value, distribution_json FROM trial_params WHERE trial_id = ?", (original_trial_id,))
            trial_params = cursor.fetchall()
            for tp in trial_params:
                clean_cursor.execute("""
                    INSERT INTO trial_params (trial_id, param_name, param_value, distribution_json)
                    VALUES (?, ?, ?, ?)
                """, (new_trial_id, tp[0], tp[1], tp[2]))
            
            # Copy trial_user_attributes
            cursor.execute("SELECT key, value_json FROM trial_user_attributes WHERE trial_id = ?", (original_trial_id,))
            trial_user_attrs = cursor.fetchall()
            for tua in trial_user_attrs:
                clean_cursor.execute("""
                    INSERT INTO trial_user_attributes (trial_id, key, value_json)
                    VALUES (?, ?, ?)
                """, (new_trial_id, tua[0], tua[1]))
            
            # Copy trial_system_attributes
            cursor.execute("SELECT key, value_json FROM trial_system_attributes WHERE trial_id = ?", (original_trial_id,))
            trial_system_attrs = cursor.fetchall()
            for tsa in trial_system_attrs:
                clean_cursor.execute("""
                    INSERT INTO trial_system_attributes (trial_id, key, value_json)
                    VALUES (?, ?, ?)
                """, (new_trial_id, tsa[0], tsa[1]))
            
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(valid_trials)} trials...")
        
        clean_conn.commit()
        print(f"Successfully created clean database with {len(valid_trials)} trials")
        
    except Exception as e:
        print(f"Error during database copy: {e}")
        clean_conn.rollback()
        raise
    finally:
        conn.close()
        clean_conn.close()



# Print how many trials are in the database and how many of them have 0.0 value
def print_study_summary(study_name="sleep_hpo"):
    """Print a summary of the study trials."""
    study = optuna.load_study(study_name=study_name, storage=STORAGE)
    
    total_trials = len(study.trials)
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    zero_value_trials = [t for t in completed_trials if t.value == 0.0]
    
    print(f"Total trials in study: {total_trials}")
    print(f"Completed trials: {len(completed_trials)}")
    print(f"Trials with 0.0 value: {len(zero_value_trials)}")
    if len(completed_trials) > 0:
        print(f"Percentage of 0.0 value trials: {len(zero_value_trials) / len(completed_trials) * 100:.2f}%")
    else:
        print("No completed trials to calculate percentage.")


# Clean up study of trials with 0.0 value
def clean_study_of_zero_value_trials(original_study_name="sleep_hpo", clean_study_name="sleep_hpo_clean"):
    """Create a new study excluding trials with 0.0 value."""
    original_study = optuna.load_study(study_name=original_study_name, storage=STORAGE)
    
    # Filter out trials with 0.0 value
    valid_trials = [t for t in original_study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and t.value > 0.0]
    
    if len(valid_trials) == 0:
        print("No valid trials to create a clean study.")
        return
    
    print(f"Found {len(valid_trials)} valid trials to copy")
    
    # Create a new study database file
    clean_db_path = f"{OUTPUT_DIR}/{clean_study_name}.db"
    
    # Remove existing clean database if it exists
    if os.path.exists(clean_db_path):
        os.remove(clean_db_path)
        print(f"Removed existing clean database: {clean_db_path}")
    
    clean_storage = f"sqlite:///{clean_db_path}"
    
    # Create new study with the same direction as original
    clean_study = optuna.create_study(
        study_name=clean_study_name, 
        storage=clean_storage, 
        direction=original_study.direction
    )
    
    # Method 1: Use enqueue_trial (recommended)
    print("Adding trials to clean study...")
    for i, trial in enumerate(valid_trials):
        try:
            # Use enqueue_trial to add the trial with its exact parameters and value
            clean_study.enqueue_trial(trial.params, trial.value)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(valid_trials)} trials...")
                
        except Exception as e:
            print(f"Error adding trial {i}: {e}")
            continue
    
    # Run the enqueued trials
    print("Finalizing enqueued trials...")
    def dummy_objective(trial):
        # This function won't actually be called since we're using enqueued trials
        # But we need it for the optimize call
        return 0.0
    
    try:
        clean_study.optimize(dummy_objective, n_trials=len(valid_trials))
    except Exception as e:
        print(f"Note: {e}")  # This might happen but the trials should still be added
    
    print(f"Created clean study with {len(clean_study.trials)} trials (excluding 0.0 value trials)")
    print(f"Clean study saved to: {clean_db_path}")


def print_study_summary_with_storage(study_name, storage):
    """Print a summary of the study trials with custom storage."""
    study = optuna.load_study(study_name=study_name, storage=storage)
    
    total_trials = len(study.trials)
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    zero_value_trials = [t for t in completed_trials if t.value == 0.0]
    
    print(f"Total trials in study: {total_trials}")
    print(f"Completed trials: {len(completed_trials)}")
    print(f"Trials with 0.0 value: {len(zero_value_trials)}")
    if len(completed_trials) > 0:
        print(f"Percentage of 0.0 value trials: {len(zero_value_trials) / len(completed_trials) * 100:.2f}%")
    else:
        print("No completed trials to calculate percentage.")


if __name__ == "__main__":
    print("=== Original Study Summary ===")
    print_study_summary()

    # print("\n=== Inspecting Database Schema ===")
    # inspect_database_schema()
    
    print("\n=== Cleaning Study of 0.0 Value Trials ===")
    clean_study_direct_db(suffix="")

    print("\n=== Clean Study Summary ===")
    try:
        clean_storage = f"sqlite:///{OUTPUT_DIR}/sleep_hpo.db"
        print_study_summary_with_storage("sleep_hpo", clean_storage)
    except Exception as e:
        print(f"Could not load clean study: {e}")
