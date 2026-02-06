#!/bin/bash

model_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/checkpoints/model_sleep_staging_iSPHYNCS/SleepEventLSTMClassifier_BAS_RESP_EKG_EMG_20260204_072816"
dataset="dataset_sleepfm_sphyncs"
split="test"

python evaluate_sleep_staging.py \
    --output_path $model_path \
    --split $split \
    --dataset $dataset