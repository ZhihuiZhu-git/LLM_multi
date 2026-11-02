# Tri-modal Clinical Fusion Network (TCFN)

This project implements the Tri-modal Clinical Fusion Network (TCFN) as described in the paper. The network integrates three modalities: visual features from medical imaging, structured clinical descriptions (Text), and diagnostic probability distributions (Probability), using a Mamba-Attention fusion mechanism.

## Workspace Structure

- `01_dataset_preparation.ipynb`: Handles image preprocessing, data augmentation, and PyTorch `Dataset`/`DataLoader` definition.
- `02_qwen3_api_knowledge_generation.ipynb`: Uses Qwen-VL and Qwen-Max APIs to generate structured clinical descriptions (P1 phase) and probability distributions (P2 phase).
- `03_model_training.ipynb`: Defines the TCFN model architecture (DINOv2 + CLIP + Mamba-Attention) and handles the training loop.
- `04_evaluation.ipynb`: Computes OA, macro F1, AUC, confusion matrix, per-class sensitivity/specificity, and the calibration (ECE, Brier score, reliability diagram) of the LVLM probabilities.
- `05_ablation_and_statistics.ipynb`: Summarizes the ablation variants over repeated seeds and runs the paired t-test with Cohen's d.
- `data/`: Directory for storing raw images and generated `.csv` knowledge files.

## Getting Started

### 1. Dataset Preparation
Open `01_dataset_preparation.ipynb` to:
- Configure image size and augmentation strategies.
- Generate an example CSV and verify the `TriModalDataset` class.

### 2. LLM Knowledge Generation
Open `02_qwen3_api_knowledge_generation.ipynb` to:
- Configure your DashScope/Qwen API Key.
- Generate Phase P1 (descriptions) and Phase P2 (probabilities) for your medical images.
- Results are saved to `data/generated_knowledge.csv`.

### 3. Model Training
Open `03_model_training.ipynb` to:
- Load the merged dataset from the previous step.
- Train the TCFN model which performs modal adaptation and fusion.
- Monitor training metrics and save checkpoints.
- Set the random seed (`SEED = 42` for the single-run results; seeds 42-44 for the three-run means in Table 1).
- Run `save_run_outputs` at the end to write `logs/test_predictions.csv` and to append one `(variant, seed, OA, F1)` row to `logs/ablation_results.csv`. For the ablation variants (`VARIANT`, set in the configuration cell) and the repeated runs (`SEED`), run the notebook once per setting.
- Note: the Mamba block in this notebook is a multi-head self-attention stand-in (see the note in the notebook); replace it with the official Mamba implementation to match the architecture described in the paper.

### 4. Evaluation
Open `04_evaluation.ipynb` to:
- Load `logs/test_predictions.csv` (`y_true`, `y_pred`, `model_prob_*`, `lvlm_prob_*`), written by notebook 03.
- Compute the test-set metrics and the calibration of the LVLM probabilities.

### 5. Ablation and Statistics
Open `05_ablation_and_statistics.ipynb` to:
- Load `logs/ablation_results.csv` (`variant`, `seed`, `OA`, `F1`), written by notebook 03 (one row per variant and seed).
- Report mean ± SD per variant and the paired t-test between two variants.

## Dependencies

- PyTorch
- Transformers (HuggingFace)
- Timm (PyTorch Image Models)
- Dashscope (Aliyun Qwen API)
- Pandas, Numpy, Pillow, tqdm
- scikit-learn, SciPy, Matplotlib
