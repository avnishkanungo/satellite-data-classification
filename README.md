# Satellite Data Fine-tuning (sat-data-finetuning)

This project fine-tunes a Vision Transformer (ViT) on the EuroSAT-RGB dataset using Quantized Low-Rank Adaptation (QLoRA). By utilizing PEFT (Parameter-Efficient Fine-Tuning) and 4-bit quantization, we are able to efficiently adapter-tune a pre-trained ImageNet model for satellite image classification tasks.

## Model and Dataset
- **Base Model:** [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k)
- **Dataset:** [timm/eurosat-rgb](https://huggingface.co/datasets/timm/eurosat-rgb) (10 classes: Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, Pasture, Permanent Crop, Residential, River, Sea Lake)

## Evaluation Metrics
- **Validation Accuracy (on 10% split):** ~98.24%
- **Test Accuracy (on 20% holdout split):** ~97.79%

## Requirements

This project uses Python 3.12+ and `pyproject.toml` for dependency management. The main dependencies are:
- `torch` & `torchvision` (CUDA 12.1)
- `transformers` & `peft`
- `datasets`
- `bitsandbytes` & `accelerate` (For 4-bit quantization and efficient training)
- `tqdm`, `tensorboard`, `Pillow`

### Installation

If you are using `uv` (as indicated by the `pyproject.toml` file), you can install the dependencies by running:

```bash
uv pip install -e .
```

Alternatively, setup a standard virtual environment and install using pip:
```bash
python -m venv .venv
source .venv/bin/activate
pip install .
```

## Project Structure
- `training_script/training.py`: Handles downloading the dataset, wrapping the ViT with QLoRA, training the adapter, and logging metrics using TensorBoard.
- `test_script/test.py`: Evaluates the trained LoRA adapter on a 20% holdout test split of the dataset to calculate final accuracy.
- `inference_script/inference.py`: Loads the base model in 4-bit and attaches the trained LoRA adapter to perform single-image classification inference.

## How to Run

### 1. Training
Run the training script to begin fine-tuning the model. This will train the adapters and save them to the `vit-eurosat-lora` directory. Logs are saved to `./logs/eurosat_finetuning`.

```bash
python training_script/training.py
```
To view training metrics, start TensorBoard:
```bash
tensorboard --logdir=./logs
```

### 2. Testing
To calculate the overall accuracy on the 20% test dataset split, run the test script. This will dynamically load the adapters saved from the training phase.

```bash
python test_script/test.py
```

### 3. Inference
To get a prediction on a single satellite image, use the inference script. Ensure you have an image prepared (e.g., `test_image.jpg`), and update the path in the script if needed.

```bash
python inference_script/inference.py
```
> **Note**: Modify the image path at the bottom of `inference_script/inference.py` to point to the image you want to classify:
> `class_name, confidence = predict("path/to/your/image.jpg")`
