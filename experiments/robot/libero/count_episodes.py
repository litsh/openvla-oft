import os
import json
import glob

# --- CONFIGURATION ---
# The parent folder containing task_0, task_1, etc.
SHARD_ROOT = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/huggingface/libero_plus_camparam_rlds"
DATASET_NAME = "libero_mix"
# DATASET_NAME = "libero_object"
VERSION = "1.0.0"

def inspect_shards():
    task_dirs = glob.glob(os.path.join(SHARD_ROOT, "task_*"))
    task_dirs = ["/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/huggingface/libero_plus_camparam_rlds"]
    valid_shards = []
    total_episodes = 0
    empty_shards = 0

    print(f"Scanning {len(task_dirs)} directories...")

    for d in task_dirs:
        # Construct path to dataset_info.json
        info_path = os.path.join(d, DATASET_NAME, VERSION, "dataset_info.json")
        if not os.path.exists(info_path):
            empty_shards += 1
            continue
    
        with open(info_path, 'r') as f:
            info = json.load(f)
        
        # Extract count from train split
        # Structure usually: info['splits'][0]['statistics']['numExamples'] 
        # OR info['splits'][0]['numShards']
        
        # Find the 'train' split
        train_split = next((s for s in info.get('splits', []) if s['name'] == 'train'), None)
        
        if train_split:
            count = sum([int(l) for l in train_split['shardLengths']])
            if count > 0:
                valid_shards.append({
                    'path': d,
                    'count': count,
                    'tfrecord_path': os.path.join(d, DATASET_NAME, VERSION)
                })
                total_episodes += count
            else:
                empty_shards += 1
        else:
            empty_shards += 1


    print("-" * 40)
    print(f"Total Directories Scanned: {len(task_dirs)}")
    print(f"Empty/Failed Tasks:      {empty_shards}")
    print(f"Valid Tasks:             {len(valid_shards)}")
    print("-" * 40)
    print(f"TOTAL EPISODES:          {total_episodes}")
    print("-" * 40)
    
    return valid_shards, total_episodes

if __name__ == "__main__":
    inspect_shards()