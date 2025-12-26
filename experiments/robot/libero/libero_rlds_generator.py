"""
Unified Libero-to-RLDS Generator.
Runs Libero simulation and writes directly to RLDS (TFRecord) format, 
bypassing intermediate HDF5 storage to save disk space.

Usage:
    tfds build /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/experiments/robot/libero/libero_rlds_generator.py \
        --data_dir /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/multiview_libero_goal_rlds \
        --overwrite
"""

import os
# Force MuJoCo to use EGL for headless GPU rendering
os.environ["MUJOCO_GL"] = "egl" 
import sys
import numpy as np
import tensorflow_datasets as tfds
tfds.core.utils.gcs_utils._is_gcs_disabled = True
import robosuite.utils.transform_utils as T
import tqdm
import h5py
import random
random.seed(123)
from etils import epath
# --- LIBERO IMPORTS ---
# Adjust these paths to where your LIBERO code actually lives
sys.path.append("/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/LIBERO-plus")
from libero.libero import benchmark

sys.path.append("/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
)

# --- CONFIGURATION ---
LIBERO_TASK_SUITE = "libero_mix"  # Change to libero_spatial, libero_object, etc.
RAW_DATA_DIR = "/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/LIBERO/libero/datasets/"
IMAGE_RESOLUTION = 256
VISIBLE_VIEWS = ["agentview_image", "robot0_eye_in_hand_image", "birdview_image", "sideview_image"]
demo_file_paths = []
for suite_name in os.listdir(RAW_DATA_DIR):
    suite_demo_fns = os.listdir(os.path.join(RAW_DATA_DIR, suite_name))
    demo_file_paths.extend([os.path.join(RAW_DATA_DIR, suite_name, fn) for fn in suite_demo_fns])
# 1. Setup Libero Benchmark
benchmark_dict = benchmark.get_benchmark_dict(help=True)
task_suite = benchmark_dict[LIBERO_TASK_SUITE]()
num_tasks_in_suite = task_suite.n_tasks

def is_noop(action, prev_action=None, threshold=1e-4):
    """
    Returns whether an action is a no-op action.

    A no-op action satisfies two criteria:
        (1) All action dimensions, except for the last one (gripper action), are near zero.
        (2) The gripper action is equal to the previous timestep's gripper action.

    Explanation of (2):
        Naively filtering out actions with just criterion (1) is not good because you will
        remove actions where the robot is staying still but opening/closing its gripper.
        So you also need to consider the current state (by checking the previous timestep's
        gripper action as a proxy) to determine whether the action really is a no-op.
    """
    # Special case: Previous action is None if this is the first action in the episode
    # Then we only care about criterion (1)
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold

    # Normal case: Check both criteria (1) and (2)
    gripper_action = action[-1]
    prev_gripper_action = prev_action[-1]
    return np.linalg.norm(action[:-1]) < threshold and gripper_action == prev_gripper_action

class LIBEROPlusGoal(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder that runs Libero simulation and generates RLDS directly."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'Initial release with direct sim-to-rlds.'}
    @tfds.core.utils.classproperty
    @classmethod
    def code_path(cls):
        """Return builder file path explicitly to avoid namespace package issues."""
        return epath.Path(__file__)
    
    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        # Camera views we saved during regeneration
                        'agentview_rgb': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg', doc='Agent view RGB'),
                        'eye_in_hand_rgb': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg', doc='Eye-in-hand RGB'),
                        'birdview_rgb': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg', doc='Top/bird view RGB'),
                        'sideview_rgb': tfds.features.Image(shape=(256, 256, 3), dtype=np.uint8, encoding_format='jpeg', doc='Side view RGB'),
                        'state': tfds.features.Tensor(
                            shape=(8,),
                            dtype=np.float32,
                            doc='Robot EEF state (6D pose, 2D gripper).',
                        ),
                        'joint_state': tfds.features.Tensor(
                            shape=(7,),
                            dtype=np.float32,
                            doc='Robot joint angles.',
                        )
                    }),
                    'action': tfds.features.Tensor(
                        shape=(7,),
                        dtype=np.float32,
                        doc='Robot EEF action.',
                    ),
                    'discount': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Discount if provided, default to 1.'
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward if provided, 1 on final step for demos.'
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on first step of the episode.'
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode.'
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode if it is a terminal step, True for demos.'
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language Instruction.'
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the original data file.'
                    ),
                    'episode_id': tfds.features.Text(),
                }),
            }))

    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""
        # We don't download anything, we just run the generator
        return {
            'train': self._generate_examples(),
        }

    def _generate_examples(self):
        """Yields examples directly from simulation."""
        print(f"Starting generation for suite: {LIBERO_TASK_SUITE} with {num_tasks_in_suite} tasks.")
        # If running in parallel, we only process ONE task per process
        target_task_idx = os.environ.get("WORKER_TASK_INDEX")
        
        if target_task_idx is not None:
            target_task_idx = int(target_task_idx)
            # Create a range of just this one task
            task_range = range(target_task_idx, target_task_idx + 1)
            print(f"--- WORKER STARTED: Processing Task ID {target_task_idx} ---")
        else:
            # Fallback to serial processing (original behavior)
            task_range = range(num_tasks_in_suite)

        
        # 2. Iterate over the defined range
        for task_id in task_range:
            successs_count = 0 
        # for task_id in tqdm.tqdm(range(num_tasks_in_suite), desc=f"Progress: "):
            task = task_suite.get_task(task_id)
            env, task_description = get_libero_env(task, "llava", resolution=IMAGE_RESOLUTION)
            
            # Clean task description for language instruction
            language_instruction = task_description
            
            # Find the corresponding raw HDF5 file
            orig_data_path = None
            for demo_fp in demo_file_paths:
                demo_task_name = demo_fp.split("/")[-1][:-len("_demo.hdf5")]
                if task.name.startswith(demo_task_name):
                    orig_data_path = demo_fp
                    break
            # Load raw data (actions/states)
            with h5py.File(orig_data_path, "r") as orig_data_file:
                orig_data = orig_data_file["data"]
                num_demos = len(orig_data.keys())

                assert os.path.exists(orig_data_path), f"Cannot find raw data file {orig_data_path}."
                init_states = task_suite.get_task_init_states(task_id)
                print(f"Processing Task {task_id}: {task.name} with ({len(init_states)} initial states.)")
                # selected_init_states = random.sample(range(len(init_states)), 6)
                selected_init_states = list(range(len(init_states)))
                random.shuffle(selected_init_states)
                for state_id in selected_init_states:
                    if successs_count >= 6:
                        print(f"Have got {successs_count} trajectories for this task.")
                        break
                    init_s = init_states[state_id]
                    
                    # selected_demos = random.sample(range(num_demos), 3)
                    selected_demos = list(range(num_demos))
                    random.shuffle(selected_demos)
                    # 3. Replay loop
                    # for i in tqdm.tqdm(selected_demos, desc=f"Task {task_id}"):
                    for i in selected_demos:
                        demo_key = f"demo_{i}"
                        demo_data = orig_data[demo_key]
                        orig_actions = demo_data["actions"][()]
                        orig_states = demo_data["states"][()]

                        # Reset Env
                        env.reset()
                        env.set_init_state(init_s)
                        # Settle
                        for _ in range(10):
                            obs, reward, done, info = env.step(get_libero_dummy_action("llava"))

                        # Buffers for the current episode
                        # Set up new data lists
                        episode_steps = []
                        prev_action = None
                        
                        
                        # --- SIMULATION LOOP ---
                        for step_idx, action in enumerate(orig_actions):
                            # Filter No-Op
                            if is_noop(action, prev_action):
                                continue
                            
                            prev_action = action
                            
                            # if step_idx == 0:
                            #     # In the first timestep, since we're using the original initial state to initialize the environment,
                            #     # copy the initial state (first state in episode) over from the original HDF5 to the new one
                            #     # states.append(orig_states[0])
                            #     state_vec = orig_states[0]
                            # else:
                            #     # For all other timesteps, get state from environment and record it
                            #     # states.append(env.sim.get_state().flatten())
                            #     state_vec = env.sim.get_state().flatten()
        
                            # 1. Capture Data
                            # IMPORTANT: Flip images 180 degrees as per your requirement
                            agentview = obs['agentview_image'][::-1, ::-1]
                            eye_in_hand = obs['robot0_eye_in_hand_image'][::-1, ::-1]
                            birdview = obs['birdview_image'][::-1, ::-1]
                            sideview = obs['sideview_image'][::-1, ::-1]
                            ee_pos = obs["robot0_eef_pos"]
                            ee_quat = obs["robot0_eef_quat"]
                            gripper_qpos = obs["robot0_gripper_qpos"]
                            joint_pos = obs["robot0_joint_pos"]
                            
                            state_vec = np.asarray(np.concatenate([ee_pos, T.quat2axisangle(ee_quat), gripper_qpos], axis=-1), np.float32)
                            # 2. Add step to episode buffer
                            episode_steps.append({
                                'observation': {
                                    'agentview_rgb': agentview,
                                    'eye_in_hand_rgb': eye_in_hand,
                                    'birdview_rgb': birdview,
                                    'sideview_rgb': sideview,
                                    'state': state_vec,
                                    'joint_state': joint_pos.astype(np.float32),
                                },
                                'action': action.astype(np.float32),
                                'language_instruction': language_instruction,
                                'is_terminal': False, # Update later
                                'is_first': False,    # Update later
                                'is_last': False,     # Update later
                                'reward': 0.0,        # Update later
                                'discount': 1.0,
                            })

                            # 3. Step Environment
                            obs, reward, done, info = env.step(action)
                            
                            if done:
                                break # Episode ended early by env?
                        
                        # --- END OF EPISODE CHECKS ---
                        # Check if successful (your script checked `done` at the end)
                        # Note: Libero `done` usually means success.
                        if done: 
                            # Fix up metadata for the sequence
                            total_steps = len(episode_steps)
                            if total_steps == 0: continue

                            for t, step in enumerate(episode_steps):
                                step['is_first'] = (t == 0)
                                step['is_last'] = (t == total_steps - 1)
                                step['is_terminal'] = (t == total_steps - 1)
                                step['reward'] = 1.0 if (t == total_steps - 1) else 0.0

                            # Create the RLDS sample
                            sample = {
                                'steps': episode_steps,
                                'episode_metadata': {
                                    'file_path': orig_data_path,
                                    'episode_id': f"{task.name}_{demo_key}"
                                }
                            }
                            successs_count += 1
                            # Yield the sample to TFDS writer
                            yield f"{task.name}_init_state_{state_id}_{demo_key}", sample
                            
                            break
                        else:
                            # Demo failed replay
                            print(f"Replay {task.name}_init_state_{state_id}_{demo_key} and got failed.")
                            pass 

            env.close()

if __name__ == "__main__":
    # This entry point allows you to run "python libero_rlds_generator.py" 
    # But usually you run "tfds build libero_rlds_generator.py"
    print("Please run this script using: tfds build libero_rlds_generator.py --data_dir /path/to/output")