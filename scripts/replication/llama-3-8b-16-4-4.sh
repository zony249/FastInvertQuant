#!/bin/bash 

#SBATCH --account=aip-lilimou 
#SBATCH --nodes=1 
#SBATCH --cpus-per-task=4 
#SBATCH --gpus-per-node=4 
#SBATCH --mem=96G 
#SBATCH --time=0-16:00
#SBATCH --job-name=llama-3-8b-spinquant
#SBATCH --output=logs/%j-%n-%x




# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# nnodes determines the number of GPU nodes to utilize (usually 1 for an 8 GPU node)
# nproc_per_node indicates the number of GPUs per node to employ.

nvidia-smi 
nvidia-smi topo -m  

export WANDB_PROJECT="fast-invertible-affine-quant"
export WANDB_NAME="llama-3-8b-spinquant-rotation"


torchrun --nnodes=1 --nproc_per_node=4 optimize_rotation.py \
--input_model meta-llama/Meta-Llama-3-8B  \
--output_rotation_path $SCRATCH/runs/spinquant_rotations-8b \
--output_dir $SCRATCH/runs/spinquant_model-8b/ \
--logging_dir "runs/logs" \
--model_max_length 2048 \
--fp16 False \
--bf16 True \
--log_on_each_node False \
--per_device_train_batch_size 2 \
--logging_steps 1 \
--learning_rate 1.5 \
--weight_decay 0. \
--lr_scheduler_type "cosine" \
--gradient_checkpointing True \
--gradient_accumulation_steps 1 \
--save_safetensors False \
--max_steps 100 \
--w_bits 16 \
--a_bits 4 \
--k_bits 4 \
--v_bits 4 \
--w_clip \
--a_asym \
--k_asym \
--v_asym \
--k_groupsize 128 \
--v_groupsize 128 \
