config_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/configs/config_generate_attention_lstm.yaml'
channel_groups_path='/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs/channel_groups.json'



python generate_attention_lstm_embeddings.py \
    --config_path $config_path \
    --channel_groups_path $channel_groups_path \