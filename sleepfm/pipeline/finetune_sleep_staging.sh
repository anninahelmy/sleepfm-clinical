config_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/configs/config_finetune_sleep_events.yaml'
channel_groups_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/channel_groups.json'
checkpoint_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/checkpoints/model_sleep_staging_iSPHYNCS'
split_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/dataset_split.json'

python finetune_sleep_staging.py \
    --config_path $config_path \
    --channel_groups_path $channel_groups_path \
    --checkpoint_path $checkpoint_path \
    --split_path $split_path \
    --train_split train 