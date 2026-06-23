#!/bin/bash

root_dir=/media/annina/Extreme_SSD1/SPHYNCS/Processed/electrophysiology/raw_cropped/
target_dir=/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/data/dataset_sleepfm_sphyncs

num_threads=10
num_files=-1
resample_rate=128

python3 preprocessing.py \
    --root_dir $root_dir \
    --target_dir $target_dir \
    --num_threads $num_threads \
    --num_files $num_files \
    --resample_rate $resample_rate

    