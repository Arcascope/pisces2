# TODO: refactor to use new pisces2 functions
#!/usr/bin/env python3
"""
Robust hyperparameter optimization runner that handles crashes and restarts.
Keeps running until target number of trials is reached.
Automatically detects and retries incomplete trials from crashes.
"""

import os
from pathlib import Path
import sys
import time
import psutil
import sqlite3
import logging
import subprocess
from datetime import datetime

# Configuration
TARGET_TRIALS = 500
HPO_SCRIPT = "hyperparameter_optimization.py"
DB_FILE = "sleep_hpo.db"
OUTPUT_DIR = Path(__file__).parent.parent / "paper_results" / "HPO-auc"
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_MEMORY_PERCENT = 95  # Restart if memory usage exceeds this
MAX_CONSECUTIVE_FAILURES = 5
RESTART_DELAY = 30  # seconds between restarts
MEMORY_CHECK_INTERVAL = 60  # seconds
MAX_TRIALS_PER_SESSION = TARGET_TRIALS  # Max trials to run per session
MAX_RUNTIME_HOURS = 24  # Max runtime per session in hours

def setup_logging():
    """Setup logging for the restart script."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(OUTPUT_DIR, f"restart_log_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def get_trial_status():
    """Get detailed trial status from the database."""
    db_path = os.path.join(OUTPUT_DIR, DB_FILE)
    if not os.path.exists(db_path):
        return 0, 0, 0, []
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get counts by status
        cursor.execute("SELECT state, COUNT(*) FROM trials GROUP BY state")
        state_counts = dict(cursor.fetchall())
        
        completed = state_counts.get('COMPLETE', 0)
        failed = state_counts.get('FAIL', 0)
        running = state_counts.get('RUNNING', 0)
        
        # Get details of incomplete trials
        cursor.execute("""
            SELECT number, state, datetime_start, datetime_complete 
            FROM trials 
            WHERE state IN ('RUNNING', 'WAITING') 
            ORDER BY number
        """)
        incomplete_trials = cursor.fetchall()
        
        conn.close()
        return completed, failed, running, incomplete_trials
    except Exception as e:
        logging.warning(f"Could not read database: {e}")
        return 0, 0, 0, []

def cleanup_incomplete_trials(logger):
    """Delete incomplete trials entirely so new trials can take their place."""
    db_path = os.path.join(OUTPUT_DIR, DB_FILE)
    if not os.path.exists(db_path):
        return 0
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Find trials that are stuck in RUNNING state
        cursor.execute("""
            SELECT number, datetime_start FROM trials 
            WHERE state = 'RUNNING'
        """)
        running_trials = cursor.fetchall()
        
        if running_trials:
            logger.info(f"Found {len(running_trials)} incomplete trials")
            
            # DELETE the incomplete trials entirely so new ones can take their place
            cursor.execute("DELETE FROM trials WHERE state = 'RUNNING'")
            
            # Clean up related data (trial_params, trial_values, etc.)
            cursor.execute("DELETE FROM trial_params WHERE trial_id NOT IN (SELECT trial_id FROM trials)")
            cursor.execute("DELETE FROM trial_values WHERE trial_id NOT IN (SELECT trial_id FROM trials)")
            cursor.execute("DELETE FROM trial_user_attributes WHERE trial_id NOT IN (SELECT trial_id FROM trials)")
            cursor.execute("DELETE FROM trial_intermediate_values WHERE trial_id NOT IN (SELECT trial_id FROM trials)")
            
            conn.commit()
            logger.info(f"Deleted {len(running_trials)} incomplete trials - new trials will replace them")
            
            for trial_num, start_time in running_trials:
                logger.info(f"  - Deleted Trial {trial_num} (started: {start_time})")
        
        conn.close()
        return len(running_trials)
        
    except Exception as e:
        logger.error(f"Error cleaning up incomplete trials: {e}")
        return 0

def get_effective_remaining_trials():
    """Get the number of trials that still need to be completed."""
    completed, failed, running, incomplete_trials = get_trial_status()
    
    # Count incomplete trials as needing to be redone
    incomplete_count = len(incomplete_trials)
    
    # Effective remaining = target - completed (incomplete will be retried)
    effective_remaining = TARGET_TRIALS - completed
    
    return effective_remaining, completed, failed, running, incomplete_trials

def log_trial_status(logger):
    """Log detailed trial status."""
    completed, failed, running, incomplete_trials = get_trial_status()
    total_attempted = completed + failed + running
    
    logger.info(f"Trial Status: {completed} completed, {failed} failed, {running} running/stuck")
    logger.info(f"Total attempted: {total_attempted}, Target: {TARGET_TRIALS}")
    
    if incomplete_trials:
        logger.warning(f"Found {len(incomplete_trials)} incomplete trials:")
        for trial_num, state, start_time, complete_time in incomplete_trials:
            logger.warning(f"  - Trial {trial_num}: {state} (started: {start_time})")

def check_for_recent_crashes(logger, max_age_minutes=30):
    """Check for trials that started recently but never completed."""
    db_path = os.path.join(OUTPUT_DIR, DB_FILE)
    if not os.path.exists(db_path):
        return False
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Find trials that started in the last N minutes but are still running
        cursor.execute("""
            SELECT number, datetime_start FROM trials 
            WHERE state = 'RUNNING' 
            AND datetime_start > datetime('now', '-{} minutes')
        """.format(max_age_minutes))
        
        recent_incomplete = cursor.fetchall()
        conn.close()
        
        if recent_incomplete:
            logger.warning(f"Found {len(recent_incomplete)} trials that started recently but never completed:")
            for trial_num, start_time in recent_incomplete:
                logger.warning(f"  - Trial {trial_num} started at {start_time}")
            return True
        
        return False
        
    except Exception as e:
        logger.error(f"Error checking for recent crashes: {e}")
        return False

def get_completed_trials():
    """Get number of completed trials from the database."""
    completed, _, _, _ = get_trial_status()
    return completed

def check_system_health():
    """Check if system is healthy enough to continue."""
    # Check memory usage
    memory_percent = psutil.virtual_memory().percent
    if memory_percent > MAX_MEMORY_PERCENT:
        return False, f"Memory usage too high: {memory_percent:.1f}%"
    
    # Check disk space
    disk_usage = psutil.disk_usage(OUTPUT_DIR)
    disk_percent = (disk_usage.used / disk_usage.total) * 100
    if disk_percent > 95:
        return False, f"Disk usage too high: {disk_percent:.1f}%"
    
    return True, "System healthy"

def cleanup_system():
    """Perform system cleanup before restart."""
    logger = logging.getLogger(__name__)
    
    # Kill any remaining Python processes running HPO
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            if proc.info['name'] == 'python3' and proc.info['cmdline']:
                cmdline = ' '.join(proc.info['cmdline'])
                if 'hyperparameter_optimization.py' in cmdline:
                    logger.info(f"Killing orphaned process: {proc.info['pid']}")
                    proc.kill()
    except Exception as e:
        logger.warning(f"Error during process cleanup: {e}")
    
    # Force garbage collection
    import gc
    gc.collect()
    
    # Wait for system to stabilize
    time.sleep(5)

def run_hpo_session(logger, remaining_trials):
    """Run a single HPO session."""
    logger.info(f"Starting HPO session for {remaining_trials} trials...")
    
    # Modify the HPO script temporarily to run only remaining trials
    env = os.environ.copy()
    env['HPO_TRIALS_OVERRIDE'] = str(min(remaining_trials, MAX_TRIALS_PER_SESSION))
    
    try:
        # Run the HPO script
        result = subprocess.run([
            sys.executable, HPO_SCRIPT
        ], 
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
        timeout=MAX_RUNTIME_HOURS * 3600,
        capture_output=True,
        text=True
        )
        
        if result.returncode == 0:
            logger.info("HPO session completed successfully")
            return True, "Success"
        elif result.returncode == -11:  # SIGSEGV
            logger.warning("HPO session ended with segmentation fault")
            return False, "Segmentation fault"
        else:
            logger.warning(f"HPO session failed with return code: {result.returncode}")
            logger.warning(f"STDERR: {result.stderr[-500:]}")  # Last 500 chars
            return False, f"Exit code {result.returncode}"
            
    except subprocess.TimeoutExpired:
        logger.error("HPO session timed out after 1 hour")
        return False, "Timeout"
    except Exception as e:
        logger.error(f"Unexpected error running HPO: {e}")
        return False, str(e)

def main():
    logger = setup_logging()
    logger.info("=== HPO Restart Manager Started ===")
    logger.info(f"Target trials: {TARGET_TRIALS}")
    logger.info(f"HPO script: {HPO_SCRIPT}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    consecutive_failures = 0
    total_sessions = 0
    
    while True:
        # Log detailed trial status
        log_trial_status(logger)
        
        # Clean up any incomplete trials from previous crashes
        cleaned_trials = cleanup_incomplete_trials(logger)
        if cleaned_trials > 0:
            logger.info(f"Cleaned up {cleaned_trials} incomplete trials for retry")
        
        # Check for recent crashes before starting new session
        if check_for_recent_crashes(logger):
            logger.info("Recent incomplete trials detected - already cleaned up above")
        
        # Check current progress using effective remaining trials
        remaining_trials, completed, failed, running, incomplete_trials = get_effective_remaining_trials()
        
        logger.info(f"Progress: {completed}/{TARGET_TRIALS} trials completed")
        logger.info(f"Remaining to complete: {remaining_trials}")
        
        if remaining_trials <= 0:
            logger.info("🎉 All trials completed successfully!")
            break
        
        # Check system health
        healthy, health_msg = check_system_health()
        if not healthy:
            logger.warning(f"System health check failed: {health_msg}")
            logger.info("Waiting for system to recover...")
            time.sleep(RESTART_DELAY * 2)
            continue
        
        logger.info(f"System healthy: {health_msg}")
        
        # Run HPO session
        total_sessions += 1
        success, error_msg = run_hpo_session(logger, remaining_trials)
        
        if success:
            consecutive_failures = 0
            logger.info(f"Session {total_sessions} completed successfully")
        else:
            consecutive_failures += 1
            logger.error(f"Session {total_sessions} failed: {error_msg}")
            
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error(f"Too many consecutive failures ({consecutive_failures})")
                logger.error("Performing system cleanup and extended wait...")
                cleanup_system()
                time.sleep(RESTART_DELAY * 3)
                consecutive_failures = 0  # Reset after cleanup
            else:
                logger.info(f"Waiting {RESTART_DELAY}s before restart...")
                time.sleep(RESTART_DELAY)
        
        # Always do some cleanup between sessions
        cleanup_system()
    
    logger.info(f"HPO restart manager completed after {total_sessions} sessions")
    
    # Final status report
    logger.info("=== Final Trial Summary ===")
    log_trial_status(logger)

if __name__ == "__main__":
    main()
