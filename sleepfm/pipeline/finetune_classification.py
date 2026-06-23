import click
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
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
from sleepfm.models.dataset import EmbeddingDataset as Dataset
from sleepfm.models.dataset import disorder_embedding_collate_fn as collate_fn
from sleepfm.models.models import ClassificationTask  # new head. (essentially the same as COXPH but we rename the varaibles to avoid confusion)
import wandb 
from datetime import datetime
from torch.utils.data import WeightedRandomSampler
from sleepfm.models.earlystopping import EarlyStopping


def set_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@click.command("finetuneclassification")
@click.option("--config_path", type=str, default="../configs/config_finetune_disorder.yaml")
def finetune_classification(config_path):
    config = load_config(config_path)
    print(config)
    set_seed(config.get("seed", 10))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ---- Model ----
    # You will modify the model to output logits [B, 3]
    model_params = config.get("model_params", {})
    model = ClassificationTask(**model_params).to(device)

    total_layers, total_params = count_parameters(model)
    logger.info(f"Trainable parameters: {total_params / 1e6:.2f}M | Layers: {total_layers}")

   
    train_dataset = Dataset(config, split="train")
    val_dataset = Dataset(config, split="validation")

    ## Dataloader with Weighted Random Sampler for class imbalance
    train_labels = [label for _, _, label in train_dataset.index]  # adapt if needed
    counts = np.bincount(train_labels, minlength=3)
    logger.info(f"Train label distribution: {counts}")

    class_weights = 1.0 / (counts + 1e-6)
    sample_weights = torch.as_tensor(class_weights[train_labels], dtype=torch.double)

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # unweighted loss function 
    criterion = nn.CrossEntropyLoss()  
    batch_size = config.get("batch_size", 8)
    num_workers = config.get("numx_workers", 4)

    if config['use_wandb']:
        current_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        wandb.init(project="SleepFM-iSPHYNCS", name=f"{config['task']}_{current_timestamp}", config=config, entity = "mariecheferli")
    
    if config.get("wandb_type") == "sweep" and not config.get("use_wandb", False):
        raise ValueError("wand_type is set to 'sweep' but use_wandb is False. Please set use_wandb to True to use sweeps.")

    if config['wandb_type'] == 'sweep':
        wandb_config = wandb.config
        config['lr'] = wandb_config.lr
        config['weight_decay'] = wandb_config.weight_decay
        config['optimizer'] = wandb_config.optimizer
        config['batch_size'] = wandb_config.batch_size

    opt_name = config.get("optimizer", "adamw").lower()
    lr = config.get("lr", 1e-4)
    wd = config.get("weight_decay", 1e-5)
    batch_size = config.get("batch_size", 8)

    if opt_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    elif opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    elif opt_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=wd
        )

    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    num_epochs = config.get("epochs", 10)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        sampler=sampler
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    earlyStopping = EarlyStopping(patience = 5, checkpoint_path = config.get("checkpoint_dir", "./checkpoints"), checkpoint_name = config.get("checkpoint_name", "best_model"), margin=0.01, save_checkpoints=config.get("save_checkpoints", False))


    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            x_data, y, ids = batch
            x_data, y = x_data.to(device), y.to(device)

            logits = model(x_data)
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
        all_preds = []
        all_y = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}"):
                x_data, y, ids = batch
                x_data, y = x_data.to(device), y.to(device)
                y = y.to(device).long()

                logits = model(x_data)    
                loss = criterion(logits, y)
                val_loss += loss.item()

                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.numel()
                all_preds.append(preds)
                all_y.append(y)

        val_loss /= max(len(val_loader), 1)
        acc = correct / max(total, 1)
        all_preds = torch.cat(all_preds)
        all_y = torch.cat(all_y)
        f1_macro, f1_weighted, accuracy = compute_metrics(all_preds, all_y)
        logger.info(f"Epoch {epoch+1}: val_loss={val_loss:.4f} | val_acc={acc:.4f} | val_f1_macro={f1_macro:.4f} | val_f1_weighted={f1_weighted:.4f} | val_accuracy_sklearn={accuracy:.4f}")
        if config['use_wandb']:
            wandb.log({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": acc,
                "epoch": epoch + 1, 
                "val_f1_macro": f1_macro,
                "val_f1_weighted": f1_weighted,
                "val_accuracy_sklearn": accuracy
            })
        
        earlyStopping(val_loss, model)

def compute_metrics(preds, labels): 
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    f1_macro = f1_score(labels, preds, average='macro')
    f1_weighted = f1_score(labels, preds, average='weighted')
    accuracy = accuracy_score(labels, preds)
    
    return f1_macro, f1_weighted, accuracy


if __name__ == "__main__":
    finetune_classification()