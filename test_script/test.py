import os
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import ViTForImageClassification, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm

# --- 1. CONFIGURATION ---
BASE_MODEL_ID = "google/vit-base-patch16-224-in21k"

# Dynamically construct the path to the LoRA adapter directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
LORA_ADAPTER_PATH = os.path.join(PROJECT_DIR, "vit-eurosat-lora")

DATASET_ID = "timm/eurosat-rgb"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8

# EuroSAT Class Mapping
CLASSES = [
    "Annual Crop", "Forest", "Herbaceous Vegetation", "Highway", 
    "Industrial", "Pasture", "Permanent Crop", "Residential", 
    "River", "Sea Lake"
]

def main():
    # --- 2. DATASET PREPARATION (70-10-20 Split) ---
    print("Loading dataset...")
    raw_dataset = load_dataset(DATASET_ID, split="train")
    # Matching the exact same split defined in training.py
    train_testvalid = raw_dataset.train_test_split(test_size=0.3, seed=42)
    test_valid = train_testvalid['test'].train_test_split(test_size=0.66, seed=42)
    test_dataset = test_valid['test']  # The 20% test set

    print(f"Test dataset size: {len(test_dataset)}")

    # Preprocessing pipeline from inference.py/training.py
    inference_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def preprocess(batch):
        pixel_values = [inference_transform(img.convert("RGB")) for img in batch["image"]]
        return {"pixel_values": pixel_values, "label": batch["label"]}

    test_dataset = test_dataset.with_transform(preprocess)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # --- 3. LOAD THE MODEL (The QLoRA Way) ---
    print("Loading base model in 4-bit...")
    # Using the fix from earlier: avoiding quantizing the classifier head
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["classifier"],
    )

    base_model = ViTForImageClassification.from_pretrained(
        BASE_MODEL_ID, 
        num_labels=len(CLASSES), 
        quantization_config=bnb_config, 
        device_map="auto"
    )

    print(f"Attaching LoRA adapters from {LORA_ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
    model.eval()

    # --- 4. RUN INFERENCE ON TEST SET ---
    print("Running inference on test dataset...")
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            inputs = batch["pixel_values"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            
            with torch.amp.autocast('cuda'):
                outputs = model(inputs).logits
                probabilities = torch.nn.functional.softmax(outputs, dim=-1)
                confidence, predicted_idx = torch.max(probabilities, dim=1)
                
            total += labels.size(0)
            correct += predicted_idx.eq(labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\nFinal Test Accuracy on {total} images: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
