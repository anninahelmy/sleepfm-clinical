import click
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger
import os
import sys
from tqdm import tqdm
import random
import numpy as np
from sleepfm.utils import *
from sleepfm.models.dataset import DisorderEmbeddingExtractionDataset as Dataset
from sleepfm.models.dataset import disorder_embedding_collate_fn as collate_fn
from sleepfm.models.models import AttentionLSTMEmbeddings  # new head. (essentially the same as COXPH but we rename the varaibles to avoid confusion)


def set_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@click.command("generate_attention_lstm_embeddings")
@click.option("--config_path", type=str, default="../configs/config_generate_attention_lstm.yaml")
@click.option("--channel_groups_path", type=str, default="../configs/channel_groups.json")
def generate_attention_lstm_embeddings(
    config_path,
    channel_groups_path):

    config = load_config(config_path)
    channel_groups = load_data(channel_groups_path)

    set_seed(config.get("seed", 10))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model_params = config.get("model_params", {})
    model = AttentionLSTMEmbeddings(**model_params).to(device)

    # log layers of model 
    for name, param in model.named_parameters():
        logger.info(f"Layer: {name} | Trainable: {param.requires_grad} | Shape: {param.shape}")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        logger.info(f"Using {torch.cuda.device_count()} GPUs")

    if "checkpoint_dir" in config:
        checkpoint_path = os.path.join(config["checkpoint_dir"], "best.pth")
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
            new_state = {}
            for k, v in state.items():
                if k.startswith("module."):
                    new_state[k[len("module."):]] = v
                else:
                    new_state[k] = v
            state = new_state
            logger.info(f"Original checkpoint keys: {list(state.keys())}")
            # only load the attention and lstm layers, not the final head
            for k in list(state.keys()):
                if k.startswith("disease_heads.") or k.startswith("classifier."):
                    del state[k]


            missing, unexpected = model.load_state_dict(state, strict=False)
            logger.info(f"Loaded. Missing: {missing} | Unexpected: {unexpected}")
            
            # freeze all
            for p in model.parameters():
                p.requires_grad = False
        else:
            logger.warning(f"Checkpoint not found at {checkpoint_path}. Training from scratch.")
    
    
    total_layers, total_params = count_parameters(model)
    logger.info(f"Trainable parameters: {total_params / 1e6:.2f}M | Layers: {total_layers}")


    dataset = Dataset(config, channel_groups, splits=["train", "validation", "test"])
    dataloader = DataLoader(dataset, 
                            batch_size=config.get("batch_size", 1), 
                            num_workers=config.get("num_workers", 4), 
                            shuffle=False, 
                            collate_fn=collate_fn, 
                            pin_memory=True)

    logger.info(f"Dataset samples: {len(dataset)}")
    logger.info(f"Batch size: {config.get('batch_size', 1)} | Num workers: {config.get('num_workers', 4)}")
    
    model.eval() 
    for batch in dataloader: 
        x_data, y_data, padded_mask, ids = batch 
        x_data, y_data, padded_mask, ids = x_data.to(device), y_data.to(device), padded_mask.to(device), ids

        with torch.no_grad(): 
            embeddings = model(x_data, padded_mask) 
            # save embeddings with corresponding ids
            id = ids[0]  # get the first id in the batch (since batch size is 1)
            embeddings = embeddings.cpu().numpy()  # move to CPU and convert to numpy

            logger.info(f"Generated embedding for ID: {id} with shape: {embeddings.shape}")
            logger.info(f"Saving embedding for ID: {id} at {config.get('embedding_dir', 'embeddings')}/attention_lstm/{id}_embedding.npy")
            save_embeddings(embeddings, id, f'{config.get("embedding_dir", "embeddings")}/attention_lstm')
             

def save_embeddings(embeddings, id, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{id}_embedding.npy")
    np.save(output_path, embeddings)
    logger.info(f"Saved embedding for ID: {id} at {output_path}")


if __name__ == '__main__':
    generate_attention_lstm_embeddings()