global_batch_size=64
per_gpu_batch_size=8
n_gpus=8
grad_accumulation_steps=$((global_batch_size / n_gpus / per_gpu_batch_size))
WANDB_MODE="offline" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8 \
  torchrun --standalone --nnodes 1 --nproc-per-node $n_gpus vla-scripts/finetune.py \
  --vla_path /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/huggingface/openvla-7b \
  --data_root_dir /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/original_libero_multiview \
  --dataset_name libero_goal \
  --run_root_dir /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/training_results/base=openvla---view=agentview---data=original_libero_multiview_one_suite \
  --wandb_entity "tsli23-Fudan University School of Management" \
  --wandb_project "openvla-oft" \
  --use_l1_regression False \
  --use_diffusion False \
  --use_film False \
  --use_proprio True \
  --batch_size $per_gpu_batch_size \
  --grad_accumulation_steps $grad_accumulation_steps \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 150005 \
  --save_freq 50000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --merge_lora_during_training False \
  --lr_warmup_steps 0 \
  --run_id_note agent \
  --visible_views agentview_rgb \
  --num_images_in_input 1  > ./training_results/logs/base=openvla---view=agentview---data=original_libero_multiview_one_suite.log 2>&1
  
  # --visible_views eye_in_hand_rgb,birdview_rgb