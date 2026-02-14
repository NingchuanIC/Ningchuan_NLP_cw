"""
Training script for PCL binary classification using RoBERTa with class-weighted loss
and optimized input representation.

Proposed improvements over baseline:
1. Class Imbalance-Aware Training: Use weighted loss function
2. Optimised Input Representation: Max sequence length of 100 tokens
3. Task-Specific Fine-Tuning: Lower learning rate + early stopping on F1-PCL
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

from transformers import (
    RobertaTokenizer, RobertaForSequenceClassification,
    get_linear_schedule_with_warmup
)

from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PCLBinaryDataset(Dataset):
    """PyTorch Dataset for PCL binary classification"""
    
    def __init__(
        self,
        texts: list,
        labels: list,
        tokenizer,
        max_length: int = 100
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text)
        
        # Tokenize with padding and truncation
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class PCLTrainer:
    """Trainer class for PCL binary classification model"""
    
    def __init__(
        self,
        model_name: str = 'roberta-base',
        max_seq_length: int = 100,
        learning_rate: float = 2e-5,
        batch_size: int = 32,
        num_epochs: int = 10,
        warmup_steps: int = 500,
        device: str = None,
        output_dir: str = './results',
        random_seed: int = 42
    ):
        """
        Initialize trainer with configuration
        
        Args:
            model_name: HuggingFace model name
            max_seq_length: Maximum sequence length (proposed: 100 tokens)
            learning_rate: Learning rate (proposed: lower rate 2e-5)
            batch_size: Batch size for training
            num_epochs: Number of training epochs
            warmup_steps: Warmup steps for learning rate scheduler
            device: Device to use (cuda/cpu)
            output_dir: Directory to save results
            random_seed: Random seed for reproducibility
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.warmup_steps = warmup_steps
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seed
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.model = RobertaForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            output_hidden_states=False
        ).to(self.device)
        
        # Training state
        self.best_f1_pcl = 0.0
        self.patience_counter = 0
        self.early_stopping_patience = 3
        self.best_model_state = None
        
        logger.info(f"Model initialized: {model_name}")
    
    def compute_metrics(self, predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Compute evaluation metrics. Focus on PCL class (class 1).
        
        Args:
            predictions: Predicted labels [0, 1]
            labels: True labels [0, 1]
        
        Returns:
            Dictionary with various metrics
        """
        metrics = {
            'accuracy': accuracy_score(labels, predictions),
            'precision_weighted': precision_score(labels, predictions, average='weighted', zero_division=0),
            'recall_weighted': recall_score(labels, predictions, average='weighted', zero_division=0),
            'f1_weighted': f1_score(labels, predictions, average='weighted', zero_division=0),
            
            # Focus on PCL class (1) - this is the key metric per proposal
            'precision_pcl': precision_score(labels, predictions, pos_label=1, zero_division=0),
            'recall_pcl': recall_score(labels, predictions, pos_label=1, zero_division=0),
            'f1_pcl': f1_score(labels, predictions, pos_label=1, zero_division=0),
        }
        
        return metrics
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer,
        scheduler,
        class_weights: Dict[int, float]
    ) -> float:
        """
        Train for one epoch with class-weighted loss
        
        Args:
            train_loader: DataLoader for training data
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            class_weights: Dictionary mapping class_id to weight
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            
            # Apply class weights to loss (proposal: class imbalance-aware training)
            weights = torch.tensor(
                [class_weights.get(i, 1.0) for i in range(2)],
                dtype=torch.float,
                device=self.device
            )
            class_weight_mask = weights[labels]
            weighted_loss = loss * class_weight_mask
            weighted_loss = weighted_loss.mean()
            
            # Backward pass
            optimizer.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += weighted_loss.item()
            pbar.set_postfix({'loss': weighted_loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        logger.info(f"Training loss: {avg_loss:.4f}")
        return avg_loss
    
    def evaluate(self, eval_loader: DataLoader) -> Tuple[Dict[str, float], np.ndarray]:
        """
        Evaluate model on validation/test set
        
        Args:
            eval_loader: DataLoader for evaluation data
        
        Returns:
            Tuple of (metrics_dict, predictions)
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(eval_loader, desc="Evaluating", leave=False)
            for batch in pbar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=1).cpu().numpy()
                
                all_preds.extend(predictions)
                all_labels.extend(labels.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = self.compute_metrics(all_preds, all_labels)
        
        return metrics, all_preds
    
    def train(
        self,
        train_df: pd.DataFrame,
        dev_df: pd.DataFrame,
        class_weights: Dict[int, float]
    ) -> Dict:
        """
        Complete training loop with early stopping based on validation F1-PCL
        
        Args:
            train_df: DataFrame with columns ['text', 'binary_label']
            dev_df: DataFrame with columns ['text', 'binary_label']
            class_weights: Class weights for imbalance handling
        
        Returns:
            Dictionary with training results
        """
        logger.info("=" * 50)
        logger.info("Starting training with proposed approach:")
        logger.info("1. Class-weighted loss for imbalance handling")
        logger.info("2. Max sequence length: 100 tokens")
        logger.info(f"3. Learning rate: {self.learning_rate} (lower rate)")
        logger.info(f"4. Early stopping on validation F1-PCL")
        logger.info("=" * 50)
        
        # Create datasets and dataloaders
        train_dataset = PCLBinaryDataset(
            texts=train_df['text'].tolist(),
            labels=train_df['binary_label'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_seq_length
        )
        
        dev_dataset = PCLBinaryDataset(
            texts=dev_df['text'].tolist(),
            labels=dev_df['binary_label'].tolist(),
            tokenizer=self.tokenizer,
            max_length=self.max_seq_length
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        # Setup optimizer and scheduler
        total_steps = len(train_loader) * self.num_epochs
        
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        history = {
            'train_loss': [],
            'dev_metrics': []
        }
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            logger.info(f"{'='*50}")
            
            # Train
            train_loss = self.train_epoch(train_loader, optimizer, scheduler, class_weights)
            history['train_loss'].append(train_loss)
            
            # Evaluate
            dev_metrics, _ = self.evaluate(dev_loader)
            history['dev_metrics'].append(dev_metrics)
            
            # Log metrics
            logger.info(f"Accuracy: {dev_metrics['accuracy']:.4f}")
            logger.info(f"F1 (weighted): {dev_metrics['f1_weighted']:.4f}")
            logger.info(f"F1 (PCL): {dev_metrics['f1_pcl']:.4f} [KEY METRIC]")
            logger.info(f"Precision (PCL): {dev_metrics['precision_pcl']:.4f}")
            logger.info(f"Recall (PCL): {dev_metrics['recall_pcl']:.4f}")
            
            # Early stopping based on F1-PCL (proposal: task-specific stopping criterion)
            if dev_metrics['f1_pcl'] > self.best_f1_pcl:
                self.best_f1_pcl = dev_metrics['f1_pcl']
                self.patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
                logger.info("✓ New best F1-PCL! Saving model...")
            else:
                self.patience_counter += 1
                logger.info(f"No improvement. Patience: {self.patience_counter}/{self.early_stopping_patience}")
                
                if self.patience_counter >= self.early_stopping_patience:
                    logger.info("Early stopping triggered!")
                    break
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"Restored best model with F1-PCL: {self.best_f1_pcl:.4f}")
        
        return history
    
    def save_model(self, path: str):
        """Save model and tokenizer"""
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model and tokenizer"""
        self.model = RobertaForSequenceClassification.from_pretrained(path).to(self.device)
        self.tokenizer = RobertaTokenizer.from_pretrained(path)
        logger.info(f"Model loaded from {path}")


def main():
    parser = argparse.ArgumentParser(description='Train PCL binary classification model')
    parser.add_argument('--data_path', type=str, default='Dont_Patronize_Me_Trainingset/dontpatronizeme_pcl.tsv',
                        help='Path to training data')
    parser.add_argument('--output_dir', type=str, default='./BestModel',
                        help='Output directory for model')
    parser.add_argument('--max_length', type=int, default=100,
                        help='Maximum sequence length (proposal: 100 tokens)')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate (proposal: lower rate)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='Number of epochs')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Import data utils
    import sys
    sys.path.insert(0, 'src')
    from data_utils import (
        load_pcl_dataset, convert_to_binary_labels,
        create_train_dev_split, calculate_class_weights,
        analyze_text_length
    )
    
    # Load and process data
    logger.info("Loading data...")
    df = load_pcl_dataset(args.data_path)
    df = convert_to_binary_labels(df)
    
    # Analyze text length (EDA result: max length = 100 tokens covers ~95%)
    logger.info("Analyzing text length distribution...")
    analyze_text_length(df['text'].tolist())
    
    # Create train/dev split
    train_df, dev_df = create_train_dev_split(df, dev_size=0.2)
    
    # Calculate class weights
    train_labels = train_df['binary_label'].values
    class_weights = calculate_class_weights(train_labels)
    
    # Initialize trainer with proposed hyperparameters
    trainer = PCLTrainer(
        model_name='roberta-base',
        max_seq_length=args.max_length,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        device=None,
        output_dir=args.output_dir,
        random_seed=args.seed
    )
    
    # Train model
    history = trainer.train(train_df, dev_df, class_weights)
    
    # Save model
    trainer.save_model(str(trainer.output_dir / 'pytorch_model_roberta'))
    
    # Save training history and config
    with open(trainer.output_dir / 'training_config.json', 'w') as f:
        json.dump({
            'model_name': 'roberta-base',
            'max_seq_length': args.max_length,
            'learning_rate': args.learning_rate,
            'batch_size': args.batch_size,
            'num_epochs': args.num_epochs,
            'seed': args.seed,
            'best_f1_pcl': trainer.best_f1_pcl,
        }, f, indent=2)
    
    logger.info("\n" + "="*50)
    logger.info("Training completed!")
    logger.info(f"Best F1-PCL: {trainer.best_f1_pcl:.4f}")
    logger.info(f"Model saved to: {trainer.output_dir}")
    logger.info("="*50)


if __name__ == '__main__':
    main()
