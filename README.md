# Brain MRI AI

Machine learning project for brain MRI image analysis.

## Project structure

```
brain-mri-ai/
├── data/           # Raw and processed MRI data
├── notebooks/      # Jupyter notebooks for exploration
├── src/
│   ├── dataset.py  # Data loading and preprocessing
│   ├── model.py    # Model definitions
│   ├── train.py    # Training pipeline
│   └── evaluate.py # Evaluation metrics and inference
├── outputs/        # Checkpoints, logs, and results
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
pip install kaggle
```

## Download dataset

This project uses the [Kaggle Brain Tumor MRI dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

1. Create a Kaggle API token: Kaggle → Account → API → **Create New Token**
2. Save `kaggle.json` to `%USERPROFILE%\.kaggle\` (Windows) or `~/.kaggle/` (Mac/Linux)
3. Run:

```bash
python download_data.py
```

Expected layout after download:

```
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    └── ...
```

Verify the dataset:

```bash
python src/dataset.py
```
