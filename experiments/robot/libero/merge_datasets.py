import os
import shutil
import json
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
SOURCE_ROOT = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/multiview_libero_mix_rlds"
TARGET_DIR = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/multiview_libero_mix_rlds_MERGED"

DATASET_NAME = "libero_plus_goal"
VERSION = "1.0.0"

def merge_multi_shard_tasks():
    # 1. Search for all dataset_info.json files (one per task folder)
    search_pattern = os.path.join(SOURCE_ROOT, "task_*", DATASET_NAME, VERSION, "dataset_info.json")
    info_files = glob.glob(search_pattern)
    
    # Sort task folders by ID (task_0, task_1...)
    def get_task_id(path):
        parts = path.split(os.sep)
        for p in parts:
            if p.startswith("task_"):
                return int(p.split("_")[1])
        print(f"Exception occurred for path: {path}")
        exit(-1)

    info_files.sort(key=get_task_id)
    
    print(f"Found {len(info_files)} task directories.")

    # 2. Prepare Master Lists
    # We will flatten everything into a single list of files to copy
    # Structure: [{'src': path, 'length': "6", 'bytes': 12345}, ...]
    all_files_to_copy = [] 
    
    total_bytes = 0
    template_info = None # We will grab the first valid json to use as a template

    # 3. Scan Phase
    print("Scanning and mapping files...")
    
    for info_path in info_files:
        try:
            with open(info_path, 'r') as f:
                data = json.load(f)
            
            # Save template if not set
            if template_info is None:
                template_info = data
            
            # Get split info
            split_data = data['splits'][0]
            shard_lengths = split_data.get('shardLengths', [])
            
            # Skip empty tasks
            if not shard_lengths or shard_lengths == ["0"]:
                continue

            # Find tfrecord files in this specific task folder
            shard_dir = os.path.dirname(info_path)
            tf_files = glob.glob(os.path.join(shard_dir, "*.tfrecord*"))
            
            # CRITICAL: Sort these files to match the order in shardLengths
            # File format is usually: ...-00000-of-00002, ...-00001-of-00002
            # We sort by the chunk index (the first number after 'tfrecord-')
            def get_shard_index(fname):
                # extract "00000" from "...tfrecord-00000-of-XXXXX"
                try:
                    suffix = fname.split("tfrecord-")[-1]
                    idx = suffix.split("-of-")[0]
                    return int(idx)
                except:
                    return 0
            
            tf_files.sort(key=get_shard_index)

            # Validation: The number of files MUST match the number of entries in shardLengths
            if len(tf_files) != len(shard_lengths):
                print(f"⚠️ Mismatch in {shard_dir}: Found {len(tf_files)} files but JSON lists {len(shard_lengths)} shards. Skipping this task to avoid corruption.")
                exit(-1)

            # Map files to their metadata
            # We don't have per-file byte counts easily in JSON (it sums them), 
            # so we just add the total bytes for the folder to the global sum
            total_bytes += int(split_data.get('numBytes', 0))

            for i, f_path in enumerate(tf_files):
                all_files_to_copy.append({
                    'src_path': f_path,
                    'length': shard_lengths[i] # The specific count for this specific file
                })

        except Exception as e:
            print(f"Error reading {info_path}: {e}")

    # 4. Process the Merge
    total_global_shards = len(all_files_to_copy)
    print(f"Total valid TFRecord files to merge: {total_global_shards}")
    
    # Prepare Target Directory
    final_path = os.path.join(TARGET_DIR, DATASET_NAME, VERSION)
    os.makedirs(final_path, exist_ok=True)

    master_shard_lengths = []
    
    print("Copying and renaming...")
    for global_idx, item in enumerate(tqdm(all_files_to_copy)):
        # Append the length to the master list
        master_shard_lengths.append(item['length'])
        
        # New Filename: dataset-train.tfrecord-00000-of-00150
        idx_str = f"{global_idx:05d}"
        total_str = f"{total_global_shards:05d}"
        new_name = f"{DATASET_NAME}-train.tfrecord-{idx_str}-of-{total_str}"
        
        dest_path = os.path.join(final_path, new_name)
        shutil.copy2(item['src_path'], dest_path)

    # 5. Write Master JSON
    if template_info:
        # Update Globals
        template_info['splits'][0]['numBytes'] = str(total_bytes)
        template_info['splits'][0]['shardLengths'] = master_shard_lengths
        
        # Recalculate total examples
        total_examples = sum(int(x) for x in master_shard_lengths)
        if 'statistics' not in template_info['splits'][0]:
            template_info['splits'][0]['statistics'] = {}
        template_info['splits'][0]['statistics']['numExamples'] = str(total_examples)
        
        # Update numShards
        template_info['splits'][0]['numShards'] = str(total_global_shards)

        # Write
        out_json_path = os.path.join(final_path, "dataset_info.json")
        with open(out_json_path, 'w') as f:
            json.dump(template_info, f, indent=2)
            
        # Copy features.json
        src_features = os.path.join(os.path.dirname(all_files_to_copy[0]['src_path']), "features.json")
        if os.path.exists(src_features):
             shutil.copy2(src_features, os.path.join(final_path, "features.json"))

        print("✅ MERGE SUCCESSFUL")
        print(f"Total Episodes: {total_examples}")
        print(f"Final Path: {final_path}")
    else:
        print("Failed: No valid input data found.")

if __name__ == "__main__":
    merge_multi_shard_tasks()