export MUJOCO_GL=osmesa
export MJLIB_PATH=$HOME/.mujoco/mujoco200/bin/libmujoco200.so
export MJKEY_PATH=$HOME/.mujoco/mujoco200/mjkey.txt
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco200/bin:$LD_LIBRARY_PATH
export MUJOCO_PY_MJPRO_PATH=$HOME/.mujoco/mujoco200/
export MUJOCO_PY_MJKEY_PATH=$HOME/.mujoco/mujoco200/mjkey.txt
export NUMBA_DISABLE_JIT=1
unset LD_LIBRARY_PATH
n_gpus=8
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=$n_gpus --standalone experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/training_results/base=openvla-4-suites---view=agent+wrist---data=libero_plus_goal_downsampled_18750/openvla-7b-oft-finetuned-libero-spatial-object-goal-10+libero_plus_goal+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--agent+wristviews--100000_chkpt \
  --task_suite_name libero_10 \
  --num_trials_per_task 1 \
  --exp_name bench=10_plus---base=openvla-4-suites---view=agent+wrist---data=libero_plus_goal_downsampled_18750--norm_stats=splits \
  --seed 123 \
  --visible_views agentview_image,robot0_eye_in_hand_image
  

  # --unnorm_key libero_plus_goal \
  # robot0_eye_in_hand_image,birdview_image
