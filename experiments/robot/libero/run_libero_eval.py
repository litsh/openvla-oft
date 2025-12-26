"""
run_libero_eval.py

Evaluates a trained policy in a LIBERO simulation benchmark task suite.
"""
import os
from datetime import timedelta
import random
# Prevent tokenizer parallelism issues in forked children
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union
import draccus
import numpy as np
import tqdm
import torch  # <-- ADD THIS
import torch.distributed as dist  # <-- ADD THIS

sys.path.append("/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft")
import experiments.robot.openvla_utils as openvla_utils_module # <-- ADD THIS
sys.path.append("/inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/LIBERO-plus")
from libero.libero import benchmark

import wandb

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import (
    get_action_head,
    get_noisy_action_projector,
    get_processor,
    get_proprio_projector,
    resize_image_for_policy,
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"
    LIBERO_SPATIAL_OCCLUDED = "libero_spatial_occluded"
    LIBERO_GOAL_OCCLUDED = "libero_goal_occluded"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,  # longest training demo has 193 steps
    TaskSuite.LIBERO_OBJECT: 280,  # longest training demo has 254 steps
    TaskSuite.LIBERO_GOAL: 300,  # longest training demo has 270 steps
    TaskSuite.LIBERO_10: 520,  # longest training demo has 505 steps
    TaskSuite.LIBERO_90: 400,  # longest training demo has 373 steps
    TaskSuite.LIBERO_SPATIAL_OCCLUDED: 220,  # matches spatial suite timing; adjust if demos differ
    TaskSuite.LIBERO_GOAL_OCCLUDED: 300,  # matches goal suite timing; adjust if demos differ
}

# Some suites reuse the same action normalization statistics as other datasets.
TASK_SUITE_NORM_FALLBACKS = {
    TaskSuite.LIBERO_SPATIAL_OCCLUDED.value: TaskSuite.LIBERO_SPATIAL.value,
    TaskSuite.LIBERO_GOAL_OCCLUDED.value: TaskSuite.LIBERO_GOAL.value,
    "libero_goal": "libero_plus_goal"
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 1                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = True                         # Whether to include proprio state in input
    visible_views: Optional[str] = None              # Comma-separated list of visible camera views

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    num_open_loop_steps: int = 8                     # Number of actions to execute open-loop before requerying policy

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL  # Task suite
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task
    initial_states_path: str = "DEFAULT"             # "DEFAULT", or path to initial states JSON file
    env_img_res: int = 256                           # Resolution for environment images (not policy input resolution)

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    local_log_dir: str = "./experiments/logs"        # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project

    seed: int = 7                                    # Random Seed (for reproducibility)
    # fmt: on
    exp_name: str = "empty_exp_name"


def cleanup_distributed():
    """Clean up distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()

def validate_config(cfg: GenerateConfig) -> None:
    """Validate configuration parameters."""
    assert cfg.pretrained_checkpoint is not None, "pretrained_checkpoint must not be None!"

    if "image_aug" in str(cfg.pretrained_checkpoint):
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"

    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    # Validate task suite
    assert cfg.task_suite_name in [suite.value for suite in TaskSuite], f"Invalid task suite: {cfg.task_suite_name}"


def initialize_model(cfg: GenerateConfig):
    """Initialize model and associated components."""
    # Load model
    model = get_model(cfg)

    # Load proprio projector if needed
    proprio_projector = None
    if cfg.use_proprio:
        proprio_projector = get_proprio_projector(
            cfg,
            model.llm_dim,
            proprio_dim=8,  # 8-dimensional proprio for LIBERO
        )

    # Load action head if needed
    action_head = None
    if cfg.use_l1_regression or cfg.use_diffusion:
        action_head = get_action_head(cfg, model.llm_dim)

    # Load noisy action projector if using diffusion
    noisy_action_projector = None
    if cfg.use_diffusion:
        noisy_action_projector = get_noisy_action_projector(cfg, model.llm_dim)

    # Get OpenVLA processor if needed
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)
        check_unnorm_key(cfg, model)

    return model, action_head, proprio_projector, noisy_action_projector, processor


def check_unnorm_key(cfg: GenerateConfig, model) -> None:
    """Check that the model contains the action un-normalization key."""
    if cfg.unnorm_key:
        return
    # Initialize unnorm_key
    primary_key = cfg.task_suite_name
    fallback_key = TASK_SUITE_NORM_FALLBACKS.get(primary_key)

    # Build a list of acceptable keys to check in order of preference
    candidate_keys = [primary_key, f"{primary_key}_no_noops"]
    if fallback_key is not None:
        candidate_keys.extend([fallback_key, f"{fallback_key}_no_noops"])
    for key in candidate_keys:
        if key in model.norm_stats:
            cfg.unnorm_key = key
            return
    raise AssertionError(
        f"Action un-norm key {primary_key} not found in VLA `norm_stats`! Checked {candidate_keys}."
    )

    
def setup_logging(cfg: GenerateConfig):
    """Set up logging to file and optionally to wandb."""
    # --- MODIFIED: Check rank ---
    rank = dist.get_rank() if dist.is_initialized() else 0

    # Create run ID
    run_id = f"EVAL-{cfg.task_suite_name}-{cfg.model_family}-{DATE_TIME}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
    # --- MODIFIED: Only rank 0 creates log file and wandb ---
    if rank != 0:
        cfg.use_wandb = False
        log_file = open(os.devnull, "w")  # Other ranks log to nowhere
        return log_file, None, run_id
    
    # Set up local logging (Rank 0 only)
    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to local log file: {local_log_filepath}")

    # Initialize Weights & Biases logging if enabled (Rank 0 only)
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    # --- MODIFIED: Only log on rank 0 ---
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def load_initial_states(cfg: GenerateConfig, task_suite, task_id: int, log_file=None):
    """Load initial states for the given task."""
    # Get default initial states
    initial_states = task_suite.get_task_init_states(task_id)

    # If using custom initial states, load them from file
    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)
        log_message(f"Using initial states from {cfg.initial_states_path}", log_file)
        return initial_states, all_initial_states
    else:
        log_message("Using default initial states", log_file)
        return initial_states, None


def prepare_observation(obs, resize_size, cfg=None):
    """Prepare observation for policy input."""
    if cfg.visible_views is None:
        # Get preprocessed images
        img = get_libero_image(obs)
        wrist_img = get_libero_wrist_image(obs)

        # Resize images to size expected by model
        img_resized = resize_image_for_policy(img, resize_size)
        wrist_img_resized = resize_image_for_policy(wrist_img, resize_size)

        # Prepare observations dict
        observation = {
            "full_image": img_resized,
            "wrist_image": wrist_img_resized,
            "state": np.concatenate(
                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            ),
        }
        return observation, img  # Return both processed observation and original image for replay
    else:
        view_names = getattr(cfg, "visible_views", None)
        processed_imgs = {}
        replay_image = None
        
        for idx, view_name in enumerate(view_names):
            # env_key = resolve_libero_obs_key(view_name, obs)
            img = obs[view_name][::-1, ::-1]  # same 180° rotation as before
            if "agentview" in view_name:
                replay_image = img
            resized = resize_image_for_policy(img, resize_size)
            processed_imgs[view_name] = resized
        observation = processed_imgs
        observation["state"] = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        )
        return observation, replay_image
    

def process_action(action, model_family):
    """Process action before sending to environment."""
    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
    action = normalize_gripper_action(action, binarize=True)

    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    if model_family == "openvla":
        action = invert_gripper_action(action)

    return action


def run_episode(
    cfg: GenerateConfig,
    env,
    task_description: str,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    initial_state=None,
    log_file=None,
):
    """Run a single episode in the environment."""
    # Reset environment
    env.reset()

    # Set initial state if provided
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    # Initialize action queue
    if cfg.num_open_loop_steps != NUM_ACTIONS_CHUNK:
        print(f"WARNING: cfg.num_open_loop_steps ({cfg.num_open_loop_steps}) does not match the NUM_ACTIONS_CHUNK "
              f"({NUM_ACTIONS_CHUNK}) constant defined in prismatic.vla.constants! For best performance (in terms of "
               "both speed and success rate), we recommend executing the full action chunk.")
    action_queue = deque(maxlen=cfg.num_open_loop_steps)

    # Setup
    t = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]

    # Run episode
    success = False
    try:
        while t < max_steps + cfg.num_steps_wait:
            # Do nothing for the first few timesteps to let objects stabilize
            if t < cfg.num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                t += 1
                continue

            # Prepare observation
            observation, img = prepare_observation(obs, resize_size, cfg=cfg)
            replay_images.append(img)

            # If action queue is empty, requery model
            if len(action_queue) == 0:
                # Query model to get action
                actions = get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                )
                action_queue.extend(actions)

            # Get action from queue
            action = action_queue.popleft()

            # Process action
            action = process_action(action, cfg.model_family)

            # Execute action in environment
            obs, reward, done, info = env.step(action.tolist())
            if done:
                success = True
                break
            t += 1
    except Exception as e:
        log_message(f"Episode error: {e}", log_file)
        success = False  # treat as failure, continue outward
    # except Exception as e:
    #     log_message(f"Episode error: {e}", log_file)

    return success, replay_images


# [REPLACE THIS FUNCTION]
def run_task(
    cfg: GenerateConfig,
    task_suite,
    task_id: int,
    model,
    resize_size,
    processor=None,
    action_head=None,
    proprio_projector=None,
    noisy_action_projector=None,
    total_episodes=0,
    total_successes=0,
    log_file=None,
    episode_indices: Optional[list] = None,  # <-- MODIFICATION: Accept specific episodes
):
    """Run evaluation for a single task."""
    # Get task
    task = task_suite.get_task(task_id)

    # Get initial states
    initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file)

    # Initialize environment and get task description
    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
    if task_description.startswith("multiview "):
        task_description = task_description.replace("multiview ", "")
        
    # --- MODIFIED: Use provided episode_indices or default to all ---
    if episode_indices is None:
        episode_indices = list(range(cfg.num_trials_per_task))
        
    # Check if this process is rank 0
    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    
    # Start episodes
    task_episodes, task_successes = 0, 0
    
    for episode_idx in episode_indices:
    # --- END MODIFICATION ---
    
        log_message(f"\nTask: {task_description}", log_file)

        # Handle initial state
        if cfg.initial_states_path == "DEFAULT":
            # Use default initial state
            initial_state = initial_states[episode_idx]
        else:
            # Get keys for fetching initial episode state from JSON
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            # Skip episode if expert demonstration failed to complete the task
            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping task {task_id} episode {episode_idx} due to failed expert demo!", log_file)
                continue

            # Get initial state
            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {episode_idx} (global tracker: {task_episodes + 1})...", log_file) # Modified log

        # Run episode
        success, replay_images = run_episode(
            cfg,
            env,
            task_description,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            initial_state,
            log_file,
        )

        # Update counters
        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1
        
        # Save replay video
        save_rollout_video(
            replay_images, episode_idx, success=success, task_description=task_description, task_suite_name=cfg.task_suite_name, task_id=task_id, exp_name=cfg.exp_name, log_file=log_file
        )

        # Log results
        log_message(f"Success: {success}", log_file)
        log_message(f"Rank's local episodes completed so far: {total_episodes}", log_file)
        log_message(f"Rank's local successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)", log_file)

    # Log task results
    task_success_rate = float(task_successes) / float(task_episodes) if task_episodes > 0 else 0
    
    # Note: total_success_rate is now local to the rank, aggregation happens in eval_libero
    
    log_message(f"Rank's success rate for this task: {task_success_rate}", log_file)
    log_message(f"Rank's current total success rate: {float(total_successes) / float(total_episodes) if total_episodes > 0 else 0}", log_file)


    # Log to wandb if enabled (only rank 0)
    if cfg.use_wandb:
        wandb.log(
            {
                f"success_rate_per_task/{task_description}": task_success_rate,
                f"num_episodes_per_task/{task_description}": task_episodes,
            }
        )

    return total_episodes, total_successes

# [REPLACE THIS FUNCTION]
@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    """Main function to evaluate a trained policy on LIBERO benchmark tasks."""
    os.environ['NCCL_BLOCKING_WAIT'] = '0'  # not to enforce timeout
    # --- MODIFIED: Get distributed info (Draccus already initialized it) ---
    is_distributed = dist.is_initialized()
    if is_distributed:
        # 1. Check if the process group is already initialized (e.g., by torchrun default)
        if dist.is_initialized():
            # If it is initialized, destroy it so we can re-initialize with our custom timeout
            dist.destroy_process_group()

        # 2. Re-initialize with the long timeout needed for evaluation
        dist.init_process_group(
            backend="nccl", 
            init_method="env://", 
            timeout=timedelta(minutes=240) # 4 hours
        )
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        
        # Get local_rank from environment variable (set by torchrun)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        logger.info(f"Distributed group initialized by draccus: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        is_distributed = False
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        logger.info("Not running in distributed mode.")
    # --- END MODIFICATION ---

    # --- NEW: MONKEY-PATCH HELPER SCRIPT ---
    # The helper script openvla_utils.py likely has a hardcoded
    # global `DEVICE = torch.device("cuda:0")`. We must override
    # it here in each process to use the correct local_rank device.
    try:
        openvla_utils_module.DEVICE = device
        logger.info(f"[Rank {rank}] Monkey-patched openvla_utils.DEVICE to {device}")
    except AttributeError:
        logger.warning(f"[Rank {rank}] Could not find global 'DEVICE' in openvla_utils. If model loading fails, this might be why.")
    # --- END PATCH ---
    # parse visible views
    def parse_visible_views(cfg):
        if not cfg.visible_views:
            return
        views = tuple(v.strip() for v in cfg.visible_views.split(",") if v.strip())
        if not views:
            raise ValueError("--visible_views must list at least one camera key")
        cfg.visible_views = views
        cfg.num_images_in_input = len(views)
    parse_visible_views(cfg)

    # Validate configuration
    validate_config(cfg)

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Initialize model and components
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)

    # --- MODIFIED: Move model to correct device variable ---
    model.to(device)
    if action_head: action_head.to(device)
    if proprio_projector: proprio_projector.to(device)
    if noisy_action_projector: noisy_action_projector.to(device)
    # --- END MODIFICATION ---

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    cfg.local_log_dir = os.path.join(cfg.local_log_dir, cfg.exp_name)
    # Setup logging
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    # --- MODIFIED: Create a global list of all (task_id, episode_idx) pairs ---
    all_work_items = []
    for task_id in range(num_tasks):
        # We need to load initial states here just to check for expert failures
        # if using custom initial states. This is a bit inefficient but necessary.
        _initial_states, all_initial_states_json = None, None
        if cfg.initial_states_path != "DEFAULT":
             with open(cfg.initial_states_path, "r") as f:
                all_initial_states_json = json.load(f)
             task = task_suite.get_task(task_id)
             _env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
             if task_description.startswith("multiview "):
                task_description = task_description.replace("multiview ", "")
             initial_states_task_key = task_description.replace(" ", "_")
             del _env # clean up env
        
        for episode_idx in range(cfg.num_trials_per_task):
            # If using custom states, check if the expert demo failed
            if all_initial_states_json:
                episode_key = f"demo_{episode_idx}"
                try:
                    if not all_initial_states_json[initial_states_task_key][episode_key]["success"]:
                        if rank == 0: # Log skip message only once
                             logger.info(f"Skipping Task {task_id} Ep {episode_idx} from global list due to failed expert demo.")
                        continue # Don't add this episode to the work list
                except KeyError:
                    if rank == 0:
                        logger.warning(f"KeyError checking expert demo success for Task {task_id} Ep {episode_idx}. Assuming success.")
            
            all_work_items.append((task_id, episode_idx))
    if is_distributed:
        # Use the config seed to ensure ALL ranks shuffle the list in the EXACT same order.
        # If they shuffle differently, they will run overlapping tasks and results will be wrong.
        random.Random(cfg.seed).shuffle(all_work_items)
        logger.info(f"[Rank {rank}] Work items shuffled with seed {cfg.seed}.")
        # Split the global list of work items
        work_items_for_this_rank_list = all_work_items[rank::world_size]
    else:
        work_items_for_this_rank_list = all_work_items

    # Group work items by task_id to avoid re-loading envs unnecessarily
    tasks_to_run_for_this_rank = {}
    for (task_id, episode_idx) in work_items_for_this_rank_list:
        if task_id not in tasks_to_run_for_this_rank:
            tasks_to_run_for_this_rank[task_id] = []
        tasks_to_run_for_this_rank[task_id].append(episode_idx)
    # --- END MODIFICATION ---


    log_message(f"Task suite: {cfg.task_suite_name}", log_file)

    # Log this message from all ranks to confirm the split
    logger.info(
        f"[Rank {rank}] Processing {len(work_items_for_this_rank_list)} episodes "
        f"across {len(tasks_to_run_for_this_rank)} tasks. Total global episodes: {len(all_work_items)}."
    )


    # Start evaluation
    total_episodes, total_successes = 0, 0
    # --- MODIFIED: Loop over the grouped tasks and their specific episode indices ---
    for task_id, episode_indices in tqdm.tqdm(
        tasks_to_run_for_this_rank.items(), 
        desc=f"Rank {rank} Task Progress",
        disable=(rank != 0) # Only rank 0 shows the outer progress bar
    ):
        # We pass the rank's current totals, and they are updated by run_task
        total_episodes, total_successes = run_task(
            cfg,
            task_suite,
            task_id,
            model,
            resize_size,
            processor,
            action_head,
            proprio_projector,
            noisy_action_projector,
            total_episodes,
            total_successes,
            log_file,
            episode_indices=episode_indices,  # <-- Pass the specific episodes
        )
    # --- END MODIFICATION ---
    

    if is_distributed:
        # Use Gloo-based object collectives to avoid NCCL at shutdown time.
        payload = {"succ": int(total_successes), "episodes": int(total_episodes)}
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, payload)  # implicit Gloo use
        global_successes = sum(p["succ"] for p in gathered)
        global_episodes  = sum(p["episodes"] for p in gathered)
    else:
        global_successes, global_episodes = total_successes, total_episodes

    # Calculate final success rate
    final_success_rate = float(global_successes) / float(global_episodes) if global_episodes > 0 else 0

    # --- MODIFIED: Only log final results on rank 0 ---
    if rank == 0:
        log_message("Final results:", log_file)
        log_message(f"Total episodes: {int(global_episodes)}", log_file)
        log_message(f"Total successes: {int(global_successes)}", log_file)
        log_message(f"Overall success rate: {final_success_rate:.4f} ({final_success_rate * 100:.1f}%)", log_file)

        # Log to wandb if enabled
        if cfg.use_wandb:
            wandb.log(
                {
                    "success_rate/total": final_success_rate,
                    "num_episodes/total": global_episodes,
                }
            )
            if local_log_filepath:
                wandb.save(local_log_filepath)

    # --- DELETED redundant wandb logging block ---

    # Close log file
    if log_file:
        log_file.close()
    
    if is_distributed:
        try:
            dist.barrier()
        except Exception as e:
            logger.warning(f"Barrier failed during cleanup: {e}")
        finally:
            cleanup_distributed()
    return final_success_rate

if __name__ == "__main__":
    eval_libero()
    
    
