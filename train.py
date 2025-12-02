"""
Training Pipeline for Vietnamese Sign Language Recognition
COMPLETE REWRITE - Support for Baseline and Enhanced Models

Project VSL Learning - Sudo Code 2025
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from typing import Dict, Optional, Tuple, List
import logging
from tqdm import tqdm
import json
import os
from pathlib import Path
import wandb
from datetime import datetime
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import VSLConfig
from utils.dataset import VSLDataModule
from models.lstm_attention import create_model
from utils.augmentation import MixupAugmentation
from utils.contrastive_loss import CombinedLoss

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# METRICS
# ============================================================================

class VSLMetrics:
    """Comprehensive metrics for VSL recognition"""
    
    def __init__(self, num_classes: int, label_names: Optional[Dict] = None):
        self.num_classes = num_classes
        self.label_names = label_names or {}
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.predictions = []
        self.targets = []
        self.losses = []
    
    def update(self, preds: torch.Tensor, targets: torch.Tensor, loss: float):
        """Update metrics with batch results"""
        self.predictions.extend(preds.cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
        self.losses.append(loss)
    
    def compute(self) -> Dict:
        """Compute all metrics"""
        preds = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # Basic metrics
        accuracy = accuracy_score(targets, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, preds, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support = \
            precision_recall_fscore_support(
                targets, preds, average=None, zero_division=0
            )
        
        # Confusion matrix
        cm = confusion_matrix(targets, preds)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'loss': np.mean(self.losses) if self.losses else 0,
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'support_per_class': support.tolist(),
            'confusion_matrix': cm.tolist()
        }
        
        return metrics
    
    def get_classification_report(self) -> str:
        """Generate detailed classification report"""
        from sklearn.metrics import classification_report
        
        preds = np.array(self.predictions)
        targets = np.array(self.targets)
        
        labels = np.unique(np.concatenate([preds, targets]))
        target_names = [self.label_names.get(i, f"Class_{i}") for i in labels]
        
        return classification_report(
            targets, preds, 
            labels=labels,
            target_names=target_names,
            zero_division=0
        )


# ============================================================================
# EARLY STOPPING
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 20, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop


# ============================================================================
# MAIN TRAINER
# ============================================================================

class VSLTrainer:
    """
    Main trainer class for VSL recognition
    Supports both Baseline and Enhanced models with Contrastive Learning
    """
    
    def __init__(self, config: VSLConfig, use_wandb: bool = False):
        self.config = config
        self.device = torch.device(config.device)
        
        # Print configuration
        logger.info("\n" + "=" * 80)
        logger.info("INITIALIZING VSL TRAINER")
        logger.info("=" * 80)
        config.print_config()
        
        # Initialize wandb if requested
        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(
                project="vsl-recognition",
                config=self._get_wandb_config(),
                name=f"vsl_{config.model.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        
        # Create data module
        logger.info("\n📊 Loading data...")
        self.data_module = VSLDataModule(config)
        
        # Load label mapping
        with open(os.path.join(config.data.log_path, 'label_map.json'), 'r', encoding='utf-8') as f:
            self.label_map = json.load(f)
        self.idx_to_label = {v: k for k, v in self.label_map.items()}
        logger.info(f"✓ Loaded {len(self.label_map)} classes")
        
        # Create model
        logger.info("\n🏗️  Creating model...")
        self.model = create_model(config).to(self.device)
        logger.info(f"✓ Model created: {config.model.model_type}")
        
        # Setup loss function
        self._setup_criterion()
        
        # Setup optimizer
        self._setup_optimizer()
        
        # Setup scheduler
        self._setup_scheduler()
        
        # Mixed precision training
        self.scaler = GradScaler() if config.training.use_amp else None
        if self.scaler:
            logger.info("✓ Using Automatic Mixed Precision (AMP)")
        
        # Metrics
        self.train_metrics = VSLMetrics(config.model.num_classes, self.idx_to_label)
        self.val_metrics = VSLMetrics(config.model.num_classes, self.idx_to_label)
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.training.early_stopping_patience
        )
        
        # Mixup augmentation
        self.mixup = MixupAugmentation(alpha=0.2)
        
        # Best model tracking
        self.best_val_accuracy = 0
        self.best_val_f1 = 0
        
        logger.info("\n✅ Trainer initialized successfully!")
        logger.info("=" * 80)
    
    def _get_wandb_config(self) -> Dict:
        """Get config dict for wandb"""
        return {
            'model_type': self.config.model.model_type,
            'batch_size': self.config.training.batch_size,
            'learning_rate': self.config.training.learning_rate,
            'num_epochs': self.config.training.num_epochs,
            'optimizer': self.config.training.optimizer,
            'scheduler': self.config.training.scheduler_type,
            'use_contrastive': self.config.contrastive.use_contrastive,
            'contrastive_weight': self.config.contrastive.contrastive_weight,
            'lstm_hidden_size': self.config.model.lstm_hidden_size,
        }
    
    def _setup_criterion(self):
        """Setup loss function"""
        if self.config.contrastive.use_contrastive:
            logger.info("\n🔗 CONTRASTIVE LEARNING ENABLED")
            logger.info(f"  CE Weight: {self.config.contrastive.ce_weight}")
            logger.info(f"  Contrastive Weight: {self.config.contrastive.contrastive_weight}")
            logger.info(f"  Temperature: {self.config.contrastive.temperature}")
            
            self.criterion = CombinedLoss(
                temperature=self.config.contrastive.temperature,
                ce_weight=self.config.contrastive.ce_weight,
                contrastive_weight=self.config.contrastive.contrastive_weight
            )
            self.use_contrastive = True
        else:
            logger.info("\n📊 Using standard CrossEntropy loss")
            self.criterion = nn.CrossEntropyLoss()
            self.use_contrastive = False
    
    def _setup_optimizer(self):
        """Setup optimizer"""
        if self.config.training.optimizer == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif self.config.training.optimizer == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif self.config.training.optimizer == "sgd":
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                momentum=0.9,
                weight_decay=self.config.training.weight_decay
            )
        
        logger.info(f"✓ Optimizer: {self.config.training.optimizer}")
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler"""
        if self.config.training.scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs,
                eta_min=1e-6
            )
        elif self.config.training.scheduler_type == "reduce_on_plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        
        logger.info(f"✓ Scheduler: {self.config.training.scheduler_type}")
    
    def train_epoch(self, dataloader) -> Dict:
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch_idx, (keypoints, labels, metadata) in enumerate(progress_bar):
            keypoints = keypoints.to(self.device)
            labels = labels.to(self.device)
            
            # Get attention masks
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(self.device)
            
            # Apply mixup augmentation (optional)
            use_mixup = np.random.random() < 0.5 and self.model.training
            if use_mixup:
                keypoints, labels_a, labels_b, lam = self.mixup(keypoints, labels)
            
            # Forward pass
            with autocast(enabled=self.config.training.use_amp):
                # Model forward
                outputs = self.model(keypoints, masks, return_features=self.use_contrastive)
                logits = outputs['logits']
                
                # Compute loss
                if self.use_contrastive and not use_mixup:
                    # Combined loss (CE + Contrastive)
                    features = outputs.get('features', outputs.get('raw_features'))
                    if features is None:
                        raise ValueError(
                            "Model must return 'features' when use_contrastive=True"
                        )
                    loss, loss_dict = self.criterion(logits, features, labels)
                else:
                    # Standard CE loss
                    if use_mixup:
                        loss = lam * nn.CrossEntropyLoss()(logits, labels_a) + \
                               (1 - lam) * nn.CrossEntropyLoss()(logits, labels_b)
                    else:
                        loss = nn.CrossEntropyLoss()(logits, labels)
                    loss_dict = {'total_loss': loss.item()}
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.gradient_clip_val
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.gradient_clip_val
                )
                self.optimizer.step()
            
            # Update metrics
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                if not use_mixup:
                    self.train_metrics.update(preds, labels, loss.item())
            
            # Update progress bar
            progress_bar.set_postfix(loss_dict)
            
            # Log to wandb
            if self.use_wandb and batch_idx % 10 == 0:
                log_dict = {f'train/{k}': v for k, v in loss_dict.items()}
                log_dict['train/lr'] = self.optimizer.param_groups[0]['lr']
                wandb.log(log_dict)
        
        return self.train_metrics.compute()
    
    @torch.no_grad()
    def validate(self, dataloader) -> Dict:
        """Validate the model"""
        self.model.eval()
        self.val_metrics.reset()
        
        progress_bar = tqdm(dataloader, desc="Validation")
        
        for keypoints, labels, metadata in progress_bar:
            keypoints = keypoints.to(self.device)
            labels = labels.to(self.device)
            
            # Get attention masks
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(self.device)
            
            # Forward pass
            outputs = self.model(keypoints, masks, return_features=False)
            logits = outputs['logits']
            
            # Compute loss
            loss = nn.CrossEntropyLoss()(logits, labels)
            
            # Update metrics
            preds = logits.argmax(dim=-1)
            self.val_metrics.update(preds, labels, loss.item())
            
            progress_bar.set_postfix({'loss': loss.item()})
        
        return self.val_metrics.compute()
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.config.data.checkpoint_path,
            f'checkpoint_epoch_{epoch}.pth'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(
                self.config.data.checkpoint_path,
                'best_model.pth'
            )
            torch.save(checkpoint, best_path)
            logger.info(f"✓ Saved best model - Accuracy: {metrics['accuracy']:.4f}")
    
    def train(self):
        """Main training loop"""
        train_loader = self.data_module.train_dataloader()
        val_loader = self.data_module.val_dataloader()
        
        logger.info("\n" + "=" * 80)
        logger.info(f"STARTING TRAINING FOR {self.config.training.num_epochs} EPOCHS")
        logger.info("=" * 80)
        
        for epoch in range(1, self.config.training.num_epochs + 1):
            logger.info(f"\n{'='*40}")
            logger.info(f"Epoch {epoch}/{self.config.training.num_epochs}")
            logger.info(f"{'='*40}")
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                       f"Acc: {train_metrics['accuracy']:.4f}, "
                       f"F1: {train_metrics['f1']:.4f}")
            
            # Validation
            val_metrics = self.validate(val_loader)
            logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                       f"Acc: {val_metrics['accuracy']:.4f}, "
                       f"F1: {val_metrics['f1']:.4f}")
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train/accuracy': train_metrics['accuracy'],
                    'train/f1': train_metrics['f1'],
                    'val/accuracy': val_metrics['accuracy'],
                    'val/f1': val_metrics['f1'],
                    'val/loss': val_metrics['loss']
                })
            
            # Check for best model
            is_best = val_metrics['accuracy'] > self.best_val_accuracy
            if is_best:
                self.best_val_accuracy = val_metrics['accuracy']
                self.best_val_f1 = val_metrics['f1']
            
            # Save checkpoint
            if epoch % 5 == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Learning rate scheduling
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics['loss'])
            else:
                self.scheduler.step()
            
            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                logger.info("\n⏹️  Early stopping triggered!")
                break
        
        logger.info("\n" + "=" * 80)
        logger.info("🎉 TRAINING COMPLETED!")
        logger.info("=" * 80)
        logger.info(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        logger.info(f"Best validation F1: {self.best_val_f1:.4f}")
        logger.info("=" * 80)
    
    @torch.no_grad()
    def test(self):
        """Test the model on test set"""
        test_loader = self.data_module.test_dataloader()
        
        # Load best model
        best_checkpoint = torch.load(
            os.path.join(self.config.data.checkpoint_path, 'best_model.pth'),
            map_location=self.device,
            weights_only=False
        )
        self.model.load_state_dict(best_checkpoint['model_state_dict'])
        
        logger.info("\n" + "=" * 80)
        logger.info("🧪 TESTING BEST MODEL")
        logger.info("=" * 80)
        
        test_metrics = self.validate(test_loader)
        
        # Print detailed results
        logger.info("\n📊 Test Results:")
        logger.info(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall:    {test_metrics['recall']:.4f}")
        logger.info(f"  F1 Score:  {test_metrics['f1']:.4f}")
        
        # Print classification report
        self.val_metrics.reset()
        for keypoints, labels, metadata in test_loader:
            keypoints = keypoints.to(self.device)
            labels = labels.to(self.device)
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(self.device)
            
            outputs = self.model(keypoints, masks, return_features=False)
            preds = outputs['logits'].argmax(dim=-1)
            self.val_metrics.update(preds, labels, 0)
        
        logger.info("\n📋 Classification Report:")
        logger.info("\n" + self.val_metrics.get_classification_report())
        
        # Save test results
        results_path = os.path.join(self.config.data.log_path, 'test_results.json')
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        
        logger.info(f"\n💾 Results saved to: {results_path}")
        logger.info("=" * 80)
        
        return test_metrics


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train VSL Recognition Model')
    parser.add_argument('--model', type=str, default='enhanced_lstm_attention',
                       choices=['lstm_attention', 'enhanced_lstm_attention'],
                       help='Model type to train')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config preset (baseline, enhanced, lightweight, high_accuracy)')
    parser.add_argument('--wandb', action='store_true',
                       help='Use Weights & Biases logging')
    parser.add_argument('--no_contrastive', action='store_true',
                       help='Disable contrastive learning')
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning rate')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        from utils.config import (get_baseline_config, get_enhanced_config, 
                                 get_lightweight_config, get_high_accuracy_config)
        
        config_map = {
            'baseline': get_baseline_config,
            'enhanced': get_enhanced_config,
            'lightweight': get_lightweight_config,
            'high_accuracy': get_high_accuracy_config
        }
        
        if args.config in config_map:
            config = config_map[args.config]()
        else:
            logger.error(f"Unknown config preset: {args.config}")
            return
    else:
        config = VSLConfig()
    
    # Apply overrides
    config.model.model_type = args.model
    
    if args.no_contrastive:
        config.contrastive.use_contrastive = False
    
    if args.lr is not None:
        config.training.learning_rate = args.lr
    
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    
    # Create trainer
    trainer = VSLTrainer(config, use_wandb=args.wandb)
    
    # Train model
    trainer.train()
    
    # Test model
    test_metrics = trainer.test()


if __name__ == "__main__":
    main()