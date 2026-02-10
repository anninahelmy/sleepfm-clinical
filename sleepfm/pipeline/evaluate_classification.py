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
from sleepfm.utils import save_data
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
@click.option("--config_path", type=str, default="/home/annina/Documents/iSPHYNCS_contrastive_RAW/sleepfm-clinical-iSPHYNCS/sleepfm-clinical/sleepfm/configs/config_finetune_disorder.yaml")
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
    
    
    checkpoint_path = os.path.join(config.get("checkpoint_dir", "."), "best_model.pth")
    if os.path.isfile(checkpoint_path):
        logger.info(f"Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint)
        logger.info("Checkpoint loaded successfully")
    else:
        logger.error(f"Checkpoint '{checkpoint_path}' not found")
        return
    
    total_layers, total_params = count_parameters(model)
    logger.info(f"Trainable parameters: {total_params / 1e6:.2f}M | Layers: {total_layers}")

   
    test_dataset = Dataset(config, split="test")
    
    # set batach size to 1 for evaluation. 
    batch_size = 1
    num_workers = config.get("num_workers", 4)

    if config['use_wandb']:
        current_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        wandb.init(project="SleepFM-iSPHYNCS", name=f"{config['task']}_{current_timestamp}", config=config, entity = "mariecheferli")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    ## load the checkpoint with the best val loss
    model.eval()

    all_logits = []
    all_preds = []
    all_y = []
    all_ids = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Test"):
            x_data, y, ids = batch
            x_data, y = x_data.to(device), y.to(device)
            y = y.to(device).long()

            logits = model(x_data)    
            preds = logits.argmax(dim=1)
            probs = torch.softmax(logits, dim=1) 
            all_preds.append(preds.cpu())
            all_y.append(y.cpu())
            all_ids.extend(ids)
            all_logits.append(logits.cpu())
    
    all_preds = torch.cat(all_preds)
    all_y = torch.cat(all_y)
    all_logits = torch.cat(all_logits)
    all_ids = np.array(all_ids)

    ypred_path = os.path.join(config.get("save_path", "."), "test/ypred.pickle")
    ytrue_path = os.path.join(config.get("save_path", "."), "test/ytrue.pickle")
    logits_path = os.path.join(config.get("save_path", "."), "test/all_logits.pickle")
    ids_path = os.path.join(config.get("save_path", "."), "test/all_ids.pickle")
    save_data(all_preds, ypred_path)
    save_data(all_y, ytrue_path)
    save_data(all_logits, logits_path)
    save_data(all_ids, ids_path)


def compute_metrics(preds, labels): 
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    f1_macro = f1_score(labels, preds, average='macro')
    f1_weighted = f1_score(labels, preds, average='weighted')
    accuracy = accuracy_score(labels, preds)
    
    return f1_macro, f1_weighted, accuracy


if __name__ == "__main__":
    finetune_classification()