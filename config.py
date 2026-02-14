"""
Configuration file for PCL classification training
Modify these settings to experiment with different hyperparameters
"""

# Data configuration
DATA_CONFIG = {
    'data_path': 'Dont_Patronize_Me_Trainingset/dontpatronizeme_pcl.tsv',
    'skip_disclaimer_lines': 4,
    'train_dev_split': 0.2,  # 20% for validation
}

# Model configuration
MODEL_CONFIG = {
    'model_name': 'roberta-base',
    'num_labels': 2,
    'max_length': 100,  # Proposed: covers ~95% of dataset
}

# Training configuration (Proposed approach)
TRAINING_CONFIG = {
    'learning_rate': 2e-5,  # Proposed: lower learning rate
    'batch_size': 16,
    'num_epochs': 10,
    'warmup_steps': 500,
    'early_stopping_patience': 3,
    'early_stopping_metric': 'f1_pcl',  # Stop based on F1-PCL (proposed)
    'use_class_weights': True,  # Class imbalance handling (proposed)
}

# Output configuration
OUTPUT_CONFIG = {
    'output_dir': './BestModel',
    'save_model': True,
    'save_config': True,
}

# Device configuration
DEVICE_CONFIG = {
    'device': 'cuda',  # 'cuda' or 'cpu'
    'mixed_precision': False,  # fp16 training if available
}

# Random seed for reproducibility
RANDOM_SEED = 42

# Logging configuration
LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_steps': 100,
}
