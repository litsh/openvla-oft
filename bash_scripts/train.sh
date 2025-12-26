global_batch_size=64
per_gpu_batch_size=8
n_gpus=8
grad_accumulation_steps=$((global_batch_size / n_gpus / per_gpu_batch_size))
WANDB_MODE="offline" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8 \
  torchrun --standalone --nnodes 1 --nproc-per-node $n_gpus vla-scripts/finetune.py \
  --vla_path /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/huggingface/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 \
  --data_root_dir /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/data_storage/multiview_libero_mix_rlds_MERGED_18750_splits \
  --dataset_name multiview_libero_mix_rlds_MERGED_18750_splits \
  --run_root_dir /inspire/hdd/project/socialsimulation/chenfangke-253108540237/tsli/openvla-oft/training_results/multiview_libero_mix_rlds_MERGED_18750_splits_statistics \
  --wandb_entity "tsli23-Fudan University School of Management" \
  --wandb_project "openvla-oft" \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --use_proprio True \
  --batch_size $per_gpu_batch_size \
  --grad_accumulation_steps $grad_accumulation_steps \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 1 \
  --save_freq 25000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --merge_lora_during_training False \
  --lr_warmup_steps 5000 \
  --run_id_note agent+wristviews \
  --visible_views agentview_rgb,eye_in_hand_rgb \
  --num_images_in_input 2 \
  --scheduler_type libero_plus_mixdata > ./training_results/logs/multiview_libero_mix_rlds_MERGED_18750_splits_statistics.log 2>&1
  
  # --visible_views eye_in_hand_rgb,birdview_rgb
  
                    