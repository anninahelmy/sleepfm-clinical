#!/bin/bash

dataset_name=dataset_sleepfm_sphyncs
splits=train,validation,test
num_workers=16
model_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/checkpoints/model_base/"
split_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/dataset_split.json"
channel_groups_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/channel_groups.json"
embedding_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/embeddings/"

python generate_embeddings.py \
    --num_workers $num_workers \
    --batch_size 16 \
    --model_path $model_path \
    --dataset_name $dataset_name \
    --splits $splits \
    --num_workers $num_workers \
    --split_path $split_path \
    --channel_groups_path $channel_groups_path \
    --embedding_path $embedding_path