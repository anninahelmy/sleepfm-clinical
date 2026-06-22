#!/bin/bash

model_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/checkpoints/model_sleep_staging/SleepEventLSTMClassifier_BAS_RESP_EKG_EMG_20260430_151627"
dataset="dataset_sleepfm_sphyncs"
config_path="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/checkpoints/model_sleep_staging/SleepEventLSTMClassifier_BAS_RESP_EKG_EMG_20260430_151627/config.json"
split="test"

python evaluate_sleep_staging.py \
    --output_path $model_path \
    --split $split \
    --dataset $dataset \
    --config_path $config_path \