import os
import torch
from loguru import logger

class EarlyStopping:
    def __init__(self, patience, checkpoint_path, checkpoint_name, margin=0, save_checkpoints=True):
        self.patience = patience
        self.margin = margin
        self.save_checkpoints = save_checkpoints
        
        self.checkpoint_path = checkpoint_path
        self.checkpoint_name = checkpoint_name if '.pth' in checkpoint_name else f'{checkpoint_name}.pth'
        if self.save_checkpoints:
            os.makedirs(self.checkpoint_path, exist_ok=True)
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.margin:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                logger.info(f"Early stopping triggered. No improvement in validation loss for {self.patience} consecutive epochs.")
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model):
        if self.save_checkpoints:
            torch.save(model.state_dict(), os.path.join(self.checkpoint_path, self.checkpoint_name))    
            logger.info(f"Validation loss improved. Model checkpoint saved to {os.path.join(self.checkpoint_path, self.checkpoint_name)}")