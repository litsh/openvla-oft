import os
import subprocess
from multiprocessing import Pool
import math

# --- CONFIGURATION ---
# Define the number of tasks in your specific suite manually here to start
# (Or write a small util to fetch it dynamically)
NUM_TASKS_IN_SUITE = 8172 # 2591 for libero_goal, 8172 for libero_mix. 

PYTHON_SCRIPT = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/experiments/robot/libero/libero_rlds_generator.py"
OUTPUT_BASE_DIR = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/multiview_libero_mix_rlds"
NUM_GPUS = 8
MAX_WORKERS = 96  # 12 workers per H100 is safe. 12 * 8 = 96. Fits in 120 Cores.



def run_worker(task_id):
    """Worker function to run tfds build for a single task."""
    
    # 1. Assign GPU via Round Robin
    gpu_id = task_id % NUM_GPUS
    
    # 2. Create a unique output directory for this task to prevent write locks
    # format: .../data_shards/task_0, .../data_shards/task_1
    task_output_dir = os.path.join(OUTPUT_BASE_DIR, f"task_{task_id}")
    
    # 3. Prepare Environment Variables
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["WORKER_TASK_INDEX"] = str(task_id)
    env["MUJOCO_GL"] = "egl" # Ensure GPU rendering
    
    # 4. Construct Command
    # We use --overwrite because each shard dir is unique and fresh
    cmd = [
        "tfds", "build", PYTHON_SCRIPT,
        f"--data_dir={task_output_dir}",
        "--overwrite"
    ]
    
    print(f"🚀 Spawning Task {task_id} on GPU {gpu_id} -> {task_output_dir}")
    
    # 5. Execute
    with open(f"logs/log_task_{task_id}.txt", "w") as log_file:
        subprocess.run(cmd, env=env, stdout=log_file, stderr=log_file)
        
    print(f"✅ Task {task_id} Finished.")

if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    
    # List of all tasks to process
    all_tasks = list(range(NUM_TASKS_IN_SUITE))
    
    # Use Multiprocessing Pool to run them in parallel
    # This automatically limits concurrency to 'processes=MAX_WORKERS'
    with Pool(processes=MAX_WORKERS) as pool:
        pool.map(run_worker, all_tasks)
        
    print("All tasks completed.")
    # run_worker(0)
    
    