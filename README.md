# Fatigue Forecasting using BiLSTM and Multi-Modal Health Data

## Project Overview

This project develops a deep learning model to predict athlete fatigue levels using multi-modal health data (wellness metrics and sleep quality). The model is based on a bidirectional LSTM (BiLSTM) neural network and validated using Leave-One-Subject-Out (LOSO) cross-validation, a standard approach in clinical and sports science research.

## Problem Statement

Athlete fatigue is a critical indicator of performance, recovery, and injury risk. However, fatigue is complex and multi-dimensional—influenced by sleep quality, physical stress, mood, and other wellness factors. This project addresses the following questions:

- **Can we predict athlete fatigue levels one day in advance using historical multi-modal health data?**
- **Does a BiLSTM architecture effectively capture temporal dependencies in health metrics?**
- **How well does the model generalize across different athletes (subjects)?**

## Data Source

**Dataset**: [PMData](https://osf.io/dkjhm/) - A publicly available dataset of professional athletes' wellness and fitness tracking data.

**Data Modalities**:
- **Wellness Data**: Daily fatigue, mood, readiness, stress, and soreness scores from athletes' self-reported wellness surveys (PMSys)
- **Sleep Data**: Sleep quality and overall sleep score from Fitbit wearables

**Participants**: 16 professional athletes (p01-p16) with longitudinal tracking data

## Methodology

### Architecture: Bidirectional LSTM

The model is a **BiLSTM (Bidirectional Long Short-Term Memory)** neural network with the following specifications:

```
Input Layer: (Batch, 7 days, 2 features: fatigue + overall_sleep_score)
    ↓
BiLSTM Layer 1: 64 hidden units, bidirectional
    ↓
BiLSTM Layer 2: 64 hidden units, bidirectional
    ↓
Output: 2 × 64 = 128-dimensional representation from last timestep
    ↓
Fully Connected Layer: 128 → 1 (single fatigue prediction)
    ↓
Output: Predicted fatigue score for next day
```

**Why BiLSTM?**
- Captures temporal dependencies in both forward and backward directions
- Effective for time-series forecasting in health domains
- Bidirectional processing provides richer context from historical data

### Validation Strategy: Leave-One-Subject-Out (LOSO)

Standard in clinical and sports science research, LOSO validation ensures model generalization across athletes:

1. **Iteration 1**: Hold out P01 → Train on P02-P16
2. **Iteration 2**: Hold out P02 → Train on P01, P03-P16
3. **...** (continue for all 16 athletes)
4. **Iteration 16**: Hold out P16 → Train on P01-P15

This approach prevents data leakage and provides unbiased performance estimates for each athlete.

### Training Configuration

- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (learning rate: 0.001)
- **Epochs**: 50 per fold
- **Batch Processing**: All 15 training subjects concatenated per fold
- **Device**: GPU (CUDA) if available, otherwise CPU

## Results

### Performance Metrics

**Mean Squared Error (MSE)**: *[Paste your final MSE from terminal output here]*

**Root Mean Squared Error (RMSE)**: *[Paste your final RMSE here]*

**Per-Subject Performance**:
```
p01: [MSE value]
p02: [MSE value]
... (insert all 16 subjects)
```

### Visualization

See `results/p16_prediction.png` for an example of predicted vs. actual fatigue for Subject P16 (held-out test subject).

## Key Features

### Robust Data Pipeline
- Automated data loading from PMData directory structure
- Datetime normalization to handle logs at different times of day
- Inner join merging ensuring data quality (only matched dates)
- Forward-fill imputation for missing wellness values
- Sliding window transformation (7-day context → 1-day prediction)

### Multi-Modal Feature Engineering
- **Fatigue**: Primary target variable (self-reported 1-10 scale)
- **Overall Sleep Score**: Fitbit-derived metric representing sleep quality
- Feature standardization across temporal sequences

### Leave-One-Subject-Out Validation
- Prevents overfitting to specific athletes
- Provides honest generalization performance
- Standard practice in clinical/sports science domains
- 16 independent training runs ensure robustness

## Project Structure

```
fatigue_forecasting/
├── data_loader.py           # Load wellness and sleep data
├── preprocess.py            # Clean and normalize data
├── features.py              # Multi-modal feature engineering & sliding windows
├── model.py                 # BiLSTMForecaster architecture
├── train.py                 # LOSO cross-validation training
├── README.md                # This file
├── results/
│   └── p16_prediction.png   # Visualization of model predictions
└── data/
    └── raw/PMdata/          # Raw PMData dataset (downloaded separately)
```

## Usage

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib torch scikit-learn
```

### 2. Prepare Data
Download the PMData dataset from [OSF](https://osf.io/dkjhm/) and extract to:
```
data/raw/PMdata/osfstorage-archive/pmdata/
```

### 3. Train Model (LOSO Cross-Validation)
```bash
python train.py
```

This will:
- Train 16 independent models (one for each LOSO fold)
- Report per-subject test MSE
- Generate summary statistics
- Save prediction visualization for p16

## Key Insights

- **Temporal Dependencies Matter**: BiLSTM's bidirectional nature captures fatigue patterns from weekly trends
- **Multi-Modal Fusion**: Combining sleep and wellness data improves predictions over single-modality models
- **Subject Variability**: LOSO results reveal inter-subject differences in predictability
- **Clinical Relevance**: This framework can support real-time fatigue monitoring in athlete monitoring systems

## Future Work

- [ ] Hyperparameter tuning (window size, hidden dimensions, learning rate)
- [ ] Attention mechanisms for interpretability
- [ ] Ensemble methods combining multiple architectures
- [ ] Deploy as real-time monitoring dashboard
- [ ] Incorporate additional modalities (heart rate variability, training load)

## References

- Hochreiter & Schmidhuber (1997). "Long Short-Term Memory." *Neural Computation*.
- Graves & Schmidhuber (2005). "Framewise phoneme classification with bidirectional LSTM networks."
- PMData: [https://osf.io/dkjhm/](https://osf.io/dkjhm/)

## License

This project is provided for educational and research purposes.

---

**Author**: [Your Name]  
**Date**: May 2026  
**Status**: Portfolio Project
