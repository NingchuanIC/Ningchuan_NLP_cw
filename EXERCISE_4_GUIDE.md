# Exercise 4 Implementation Guide: PCL Binary Classification

## Overview

This guide walks you through implementing your proposed approach for PCL binary classification using RoBERTa-base with three key enhancements:

1. **Class Imbalance-Aware Training** - Class-weighted loss function
2. **Optimised Input Representation** - Maximum sequence length of 100 tokens
3. **Task-Specific Fine-Tuning** - Early stopping based on validation F1-PCL score

## Step-by-Step Instructions

### Step 1: Environment Setup

Install all required dependencies:

```bash
pip install -r requirements.txt
```

Required packages:
- `torch` - Deep learning framework
- `transformers` - HuggingFace pre-trained models
- `scikit-learn` - Evaluation metrics
- `pandas`, `numpy` - Data processing
- `tqdm` - Progress bars
- `matplotlib`, `seaborn` - Visualization

### Step 2: Review the Proposed Approach

The implementation clearly demonstrates all three proposed improvements:

**File**: `notebooks/PCL_RoBERTa_Training.ipynb`

Key sections in the notebook:
- **Section 4**: Class weight calculation (addresses class imbalance)
- **Section 3**: Text length analysis validates 100-token max length
- **Section 7**: Training setup shows lower learning rate (2e-5)
- **Section 8**: Training loop with early stopping on F1-PCL

### Step 3: Train the Model

#### Option A: Using Jupyter Notebook (Recommended)

```bash
jupyter notebook notebooks/PCL_RoBERTa_Training.ipynb
```

The notebook provides:
- ✓ Complete data exploration and analysis
- ✓ Class weight calculation
- ✓ Model training with visualization
- ✓ Comprehensive evaluation metrics
- ✓ Automatic model saving to BestModel folder

Simply run all cells from top to bottom. The notebook will:
1. Load and explore the dataset
2. Analyze text length distribution
3. Calculate class weights
4. Initialize RoBERTa model
5. Create data loaders (max_length=100)
6. Train with weighted loss and early stopping
7. Evaluate and display results
8. Save model to BestModel folder

**Expected runtime**: 30-60 minutes on GPU, 2-4 hours on CPU

#### Option B: Using Command Line Script

```bash
python run_training.py \
  --data_path Dont_Patronize_Me_Trainingset/dontpatronizeme_pcl.tsv \
  --output_dir ./BestModel \
  --max_length 100 \
  --learning_rate 2e-5 \
  --batch_size 16 \
  --num_epochs 10 \
  --seed 42
```

### Step 4: Verify Model Output

After training, check the BestModel folder:

```
BestModel/
├── pytorch_model_roberta/
│   ├── pytorch_model.bin          # Model weights
│   ├── config.json                # Model configuration
│   ├── vocab.json                 # Tokenizer vocabulary
│   └── merges.txt                 # BPE tokenizer
├── training_config.json           # Training metrics
└── README.md                       # Model documentation
```

### Step 5: Document Results

The notebook and script automatically:
- Log all training metrics to console
- Save training configuration to `BestModel/training_config.json`
- Display final validation metrics
- Show confusion matrix and classification report

Key metrics to report:
- **F1-PCL**: ~0.75+ (primary metric for minority class)
- **Recall-PCL**: High recall to detect patronizing language
- **Precision-PCL**: Balance false positives

### Step 6: Git Workflow

Commit your work to GitHub/GitLab:

```bash
# Initialize or navigate to existing repo
git status
git add -A
git commit -m "Implement Exercise 4: PCL classification with proposed approach"
git push origin main
```

**Important**: After the submission deadline, change your repository to **PUBLIC**:
- GitHub: Settings → Visibility → Public
- GitLab: Settings → General → Visibility → Public

### Step 7: Prepare Submission

The repository should contain:

```
📦 Repository Root
├── BestModel/
│   ├── pytorch_model_roberta/     ✓ Must include model files
│   ├── training_config.json       ✓ Must include metrics
│   └── README.md                  ✓ Must include documentation
│
├── notebooks/
│   └── PCL_RoBERTa_Training.ipynb ✓ Complete training code
│
├── src/
│   ├── data_utils.py
│   ├── train.py
│   └── inference.py
│
├── Dont_Patronize_Me_Trainingset/
│   └── dontpatronizeme_pcl.tsv    ✓ Training data
│
├── requirements.txt               ✓ Dependencies
├── README.md                      ✓ Project documentation
├── config.py                      ✓ Configuration
└── run_training.py                ✓ Training script
```

## Verification Checklist

Before final submission, verify:

- [ ] Training data loaded correctly (check dataset statistics)
- [ ] Class weights calculated properly (should show imbalance ratio ~9:1)
- [ ] Text length analysis shows coverage at 100 tokens
- [ ] Model training completed with early stopping
- [ ] Validation F1-PCL metric is recorded
- [ ] Model files saved to BestModel/pytorch_model_roberta/
- [ ] training_config.json contains final metrics
- [ ] Notebook runs successfully from top to bottom
- [ ] Repository is clean with no uncommitted changes
- [ ] Repository is marked as PUBLIC

## Expected Results

With the proposed approach, you should see:

| Metric | Expected Value |
|--------|---|
| Validation Accuracy | ~0.85+ |
| Validation F1 (weighted) | ~0.70+ |
| **Validation F1 (PCL)** | **~0.65-0.75** ← PRIMARY |
| Validation Precision (PCL) | ~0.60+ |
| Validation Recall (PCL) | ~0.60+ |

The **F1-PCL** metric is the key indicator of improvement over baseline.

## Troubleshooting

### Out of Memory Error
- Reduce batch_size: `--batch_size 8`
- Use Google Colab with GPU

### Model Not Improving
- Check class weights are being applied
- Verify data splits are stratified
- Ensure learning rate is 2e-5 (not higher)

### Training Too Slow
- Using CPU? Switch to GPU
- Use Colab: https://colab.research.google.com

## Code Structure Overview

### `notebooks/PCL_RoBERTa_Training.ipynb`
Main training notebook with:
- Data loading and exploration
- Class weight calculation  
- Model training with weighted loss
- Early stopping on F1-PCL
- Results visualization
- Model saving

### `src/data_utils.py`
Data processing utilities:
- Load PCL dataset
- Convert to binary labels
- Stratified train/dev split
- Calculate class weights
- Text length analysis

### `src/train.py`
standalone training script with:
- PCLDataset class for PyTorch
- PCLTrainer class with full training loop
- Metrics computation
- Model saving functionality

### `src/inference.py`
Inference utilities for making predictions on new data

## Submission Checklist for GTAs

When GTAs assess your work, they will check:

1. **Code Quality**
   - ✓ All three proposed improvements are implemented
   - ✓ Code is well-documented with comments
   - ✓ No hardcoded values, all configurable
   - ✓ Proper error handling

2. **Alignment with Proposal**
   - ✓ Class weights applied to loss function
   - ✓ Max length = 100 tokens (not 512)
   - ✓ Learning rate = 2e-5 (lower than default)
   - ✓ Early stopping on validation F1-PCL

3. **Model and Code**
   - ✓ Model files in BestModel/pytorch_model_roberta/
   - ✓ Complete notebook or training script included
   - ✓ Configuration saved (training_config.json)
   - ✓ Code is reproducible

4. **Documentation**
   - ✓ README explains proposed approach
   - ✓ Hyperparameters documented
   - ✓ Results and metrics clearly reported

## Additional Resources

- **RoBERTa paper**: https://arxiv.org/abs/1907.11692
- **Don't Patronize Me dataset**: https://github.com/Perez-AlmendrosC/dontpatronizeme
- **HuggingFace transformers**: https://huggingface.co/transformers/
- **PyTorch tutorial**: https://pytorch.org/tutorials/

## Final Notes

- The proposed approach directly addresses class imbalance in the dataset
- Implementation maintains architectural simplicity (standard RoBERTa-base)
- Code is fully reproducible with fixed random seed
- All components (data loading, training, evaluation) are included
- Ready for submission after training completes

Good luck with your submission! 🚀
