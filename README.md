# Tri-modal Clinical Fusion Network (TCFN)

This project implements the Tri-modal Clinical Fusion Network (TCFN) as described in the paper. The network integrates three modalities: visual features from medical imaging, structured clinical descriptions (Text), and diagnostic probability distributions (Probability), using a Mamba-Attention fusion mechanism.

## Workspace Structure

- `src/01_dataset_preparation.ipynb`: Handles image preprocessing, data augmentation, and PyTorch `Dataset`/`DataLoader` definition.
- `src/02_qwen3_api_knowledge_generation.ipynb`: Uses Qwen-VL and Qwen-Max APIs to generate structured clinical descriptions (P1 phase) and probability distributions (P2 phase).
- `src/03_model_training.ipynb`: Defines the TCFN model architecture (DINOv2 + CLIP + Mamba-Attention) and handles the training loop.
- `data/`: Directory for storing raw images and generated `.csv` knowledge files.

## Getting Started

### 1. Dataset Preparation
Open `src/01_dataset_preparation.ipynb` to:
- Configure image size and augmentation strategies.
- Generate an example CSV and verify the `TriModalDataset` class.

### 2. LLM Knowledge Generation
Open `src/02_qwen3_api_knowledge_generation.ipynb` to:
- Configure your DashScope/Qwen API Key.
- Generate Phase P1 (descriptions) and Phase P2 (probabilities) for your medical images.
- Results are saved to `data/generated_knowledge.csv`.

### 3. Model Training
Open `src/03_model_training.ipynb` to:
- Load the merged dataset from the previous step.
- Train the TCFN model which performs modal adaptation and fusion.
- Monitor training metrics and save checkpoints.

## Dependencies

- PyTorch
- Transformers (HuggingFace)
- Timm (PyTorch Image Models)
- Dashscope (Aliyun Qwen API)
- Pandas, Numpy, Pillow, tqdm
