#!/usr/bin/env python
"""
Main training script for PCL binary classification
Run this script to train the model with proposed approach
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from train import PCLTrainer
from data_utils import (
    load_pcl_dataset, 
    convert_to_binary_labels,
    create_train_dev_split, 
    calculate_class_weights,
    analyze_text_length
)


def main():
    parser = argparse.ArgumentParser(
        description='Train PCL binary classification model with proposed enhancements'
    )
    parser.add_argument(
        '--data_path', 
        type=str, 
        default='Dont_Patronize_Me_Trainingset/dontpatronizeme_pcl.tsv',
        help='Path to training data'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default='./BestModel',
        help='Output directory for model'
    )
    parser.add_argument(
        '--max_length', 
        type=int, 
        default=100,
        help='Maximum sequence length (proposed: 100 tokens)'
    )
    parser.add_argument(
        '--learning_rate', 
        type=float, 
        default=2e-5,
        help='Learning rate (proposed: lower rate)'
    )
    parser.add_argument(
        '--batch_size', 
        type=int, 
        default=16,
        help='Batch size'
    )
    parser.add_argument(
        '--num_epochs', 
        type=int, 
        default=10,
        help='Number of epochs'
    )
    parser.add_argument(
        '--seed', 
        type=int, 
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("PCL Binary Classification with Proposed Enhancements")
    print("="*70)
    print("\nProposed Improvements:")
    print("1. Class Imbalance-Aware Training (weighted loss)")
    print("2. Optimised Input Representation (max_length=100)")
    print("3. Task-Specific Fine-Tuning (early stopping on F1-PCL)")
    print("="*70 + "\n")
    
    # Load and process data
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Loading data...")
    df = load_pcl_dataset(args.data_path)
    df = convert_to_binary_labels(df)
    
    # Analyze text length
    logger.info("Analyzing text length distribution...")
    analyze_text_length(df['text'].tolist())
    
    # Create train/dev split
    train_df, dev_df = create_train_dev_split(df, dev_size=0.2)
    
    # Calculate class weights
    train_labels = train_df['binary_label'].values
    class_weights = calculate_class_weights(train_labels)
    
    # Initialize trainer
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
    trainer.save_model(str(Path(trainer.output_dir) / 'pytorch_model_roberta'))
    
    logger.info("\n" + "="*70)
    logger.info("Training completed successfully!")
    logger.info(f"Best F1-PCL: {trainer.best_f1_pcl:.4f}")
    logger.info(f"Model saved to: {trainer.output_dir}")
    logger.info("="*70)


if __name__ == '__main__':
    main()
