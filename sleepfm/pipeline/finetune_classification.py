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
from sleepfm.models.dataset import DisorderDataset as Dataset
from sleepfm.models.dataset import disorder_collate_fn as collate_fn
from sleepfm.models.models import DiagnosisFinetuneFullLSTMClassifier  # new head. (essentially the same as COXPH but we rename the varaibles to avoid confusion)


def set_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@click.command("finetuneclassification")
@click.option("--config_path", type=str, default="../configs/config_finetune_disease_prediction.yaml")
@click.option("--channel_groups_path", type=str, default="../configs/channel_groups.json")
def finetune_classification(config_path, channel_groups_path):
    config = load_config(config_path)
    channel_groups = load_data(channel_groups_path)

    set_seed(config.get("seed", 10))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ---- Model ----
    # You will modify the model to output logits [B, 3]
    model_params = config.get("model_params", {})
    model = DiagnosisFinetuneFullLSTMClassifier(**model_params).to(device)

    ##@TODO: add option for loading pretrained weights here. Best, we remove the final layer weights. 
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        logger.info(f"Using {torch.cuda.device_count()} GPUs")

    total_layers, total_params = count_parameters(model)
    logger.info(f"Trainable parameters: {total_params / 1e6:.2f}M | Layers: {total_layers}")

   
    train_dataset = Dataset(config, channel_groups, split="train")
    val_dataset = Dataset(config, channel_groups, split="validation")

    batch_size = config.get("batch_size", 1)
    num_workers = config.get("num_workers", 4)

    logger.info(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    logger.info(f"Batch size: {batch_size} | Num workers: {num_workers}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    

    # ---- Optim / Loss ----
    optimizer = optim.AdamW(model.parameters(), lr=config.get("lr", 1e-4))
    criterion = nn.CrossEntropyLoss()

    # ---- Train ----
    num_epochs = config.get("epochs", 10)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            # Expect: (inputs..., y)
            x_data, y, padded_mask, hdf5_path_list = batch
            x_data, padded_mask, y, hdf5_path_list = x_data.to(device), padded_mask.to(device), y.to(device), hdf5_path_list  # hdf5_path_list is a list of strings, so we don't move it to device
            y = y.to(device).long()

            logits = model(x_data, padded_mask)          # must be [B, 3]
            loss = criterion(logits, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)
        logger.info(f"Epoch {epoch+1}: train_loss={train_loss:.4f}")
        
        # ---- Val ----
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}"):
                x_data, y, padded_mask, hdf5_path_list = batch
                x_data, padded_mask, y, hdf5_path_list = x_data.to(device), padded_mask.to(device), y.to(device), hdf5_path_list  # hdf5_path_list is a list of strings, so we don't move it to device
                y = y.to(device).long()

                logits = model(x_data, padded_mask)          # must be [B, 3]
                loss = criterion(logits, y)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.numel()

        val_loss /= max(len(val_loader), 1)
        acc = correct / max(total, 1)
        logger.info(f"Epoch {epoch+1}: val_loss={val_loss:.4f} | val_acc={acc:.4f}")


if __name__ == "__main__":
    finetune_classification()