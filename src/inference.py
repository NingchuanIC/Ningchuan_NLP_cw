"""
Inference script for making predictions on test data
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import logging

logger = logging.getLogger(__name__)


class PCLInference:
    """Inference class for PCL predictions"""
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize inference model
        
        Args:
            model_path: Path to saved model directory
            device: Device to use (cuda/cpu)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.tokenizer = RobertaTokenizer.from_pretrained(model_path)
        self.model = RobertaForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()
        
        logger.info(f"Model loaded from {model_path}")
    
    def predict(self, texts: list, max_length: int = 100, batch_size: int = 32) -> np.ndarray:
        """
        Make predictions on texts
        
        Args:
            texts: List of text strings
            max_length: Maximum sequence length
            batch_size: Batch size for inference
        
        Returns:
            Array of predicted labels [0, 1]
        """
        predictions = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize batch
                encodings = self.tokenizer(
                    batch_texts,
                    max_length=max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                input_ids = encodings['input_ids'].to(self.device)
                attention_mask = encodings['attention_mask'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(batch_preds)
        
        return np.array(predictions)


def predict_on_test_set(model_path: str, test_filepath: str, output_path: str):
    """
    Make predictions on test set and save results
    
    Args:
        model_path: Path to saved model
        test_filepath: Path to test data (TSV format)
        output_path: Path to save predictions
    """
    # Load test data (skip disclaimer lines)
    test_df = pd.read_csv(
        test_filepath,
        sep='\t',
        skiprows=4,
        names=['par_id', 'art_id', 'keyword', 'country_code', 'text', 'label'],
    )
    
    # Initialize inference model
    inference = PCLInference(model_path)
    
    # Make predictions
    logger.info("Making predictions on test set...")
    predictions = inference.predict(test_df['text'].tolist())
    
    # Save results
    test_df['predicted_label'] = predictions
    test_df.to_csv(output_path, sep='\t', index=False)
    
    logger.info(f"Predictions saved to {output_path}")
    logger.info(f"Prediction distribution: {np.bincount(predictions)}")
