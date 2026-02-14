"""
Data loading and preprocessing utilities for PCL binary classification task
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


def load_pcl_dataset(filepath: str, skip_disclaimer_lines: int = 4) -> pd.DataFrame:
    """
    Load PCL dataset from TSV file, skipping disclaimer lines.
    
    Args:
        filepath: Path to dontpatronizeme_pcl.tsv
        skip_disclaimer_lines: Number of disclaimer lines to skip (default: 4)
    
    Returns:
        DataFrame with columns: par_id, art_id, keyword, country_code, text, label
    """
    df = pd.read_csv(
        filepath,
        sep='\t',
        skiprows=skip_disclaimer_lines,
        names=['par_id', 'art_id', 'keyword', 'country_code', 'text', 'label'],
        dtype={'par_id': int, 'art_id': str, 'keyword': str, 'country_code': str, 'text': str, 'label': int}
    )
    logger.info(f"Loaded {len(df)} instances from {filepath}")
    return df


def convert_to_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert multi-class labels (0-4) to binary labels.
    - Labels {0, 1} -> 0 (No PCL)
    - Labels {2, 3, 4} -> 1 (PCL)
    
    Args:
        df: DataFrame with 'label' column
    
    Returns:
        DataFrame with binary labels
    """
    df = df.copy()
    # Filter out rows with missing text values
    initial_count = len(df)
    df = df.dropna(subset=['text'])
    filtered_count = len(df)
    if filtered_count < initial_count:
        logger.info(f"Filtered out {initial_count - filtered_count} rows with missing text")
    
    df['binary_label'] = df['label'].apply(lambda x: 1 if x >= 2 else 0)
    logger.info(f"Converted to binary labels. Distribution:\n{df['binary_label'].value_counts()}")
    return df


def analyze_text_length(texts: List[str]) -> Dict[str, float]:
    """
    Analyze text length distribution encoded with basic tokenization.
    
    Args:
        texts: List of text strings
    
    Returns:
        Dictionary with percentiles and statistics
    """
    lengths = [len(text.split()) for text in texts if isinstance(text, str)]
    lengths = np.array(lengths)
    
    stats = {
        'mean': float(np.mean(lengths)),
        'median': float(np.median(lengths)),
        'std': float(np.std(lengths)),
        'min': int(np.min(lengths)),
        'max': int(np.max(lengths)),
        'p95': float(np.percentile(lengths, 95)),
        'p99': float(np.percentile(lengths, 99)),
    }
    
    logger.info(f"Text length statistics:\n{stats}")
    return stats


def create_train_dev_split(
    df: pd.DataFrame,
    dev_size: float = 0.2,
    stratify_col: str = 'binary_label',
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/dev split from training data.
    This dev set will be used for hyperparameter tuning and final evaluation.
    
    Args:
        df: DataFrame with all training data
        dev_size: Proportion for dev set (default: 0.2)
        stratify_col: Column to stratify by (default: binary_label)
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, dev_df)
    """
    train_df, dev_df = train_test_split(
        df,
        test_size=dev_size,
        stratify=df[stratify_col] if stratify_col in df.columns else None,
        random_state=random_state
    )
    
    logger.info(f"Split data into train ({len(train_df)}) and dev ({len(dev_df)})")
    logger.info(f"Train label distribution:\n{train_df['binary_label'].value_counts()}")
    logger.info(f"Dev label distribution:\n{dev_df['binary_label'].value_counts()}")
    
    return train_df, dev_df


def calculate_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """
    Calculate class weights to handle imbalance.
    Weight = total_samples / (num_classes * samples_per_class)
    
    Args:
        labels: Binary label array
    
    Returns:
        Dictionary mapping class_id to weight
    """
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    num_classes = len(unique)
    
    weights = {}
    for cls_id, count in zip(unique, counts):
        weight = total / (num_classes * count)
        weights[cls_id] = weight
        logger.info(f"Class {cls_id}: weight={weight:.4f} (samples={count})")
    
    return weights
