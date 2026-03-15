import torch
from PIL import Image
from transformers import ViTForImageClassification, BitsAndBytesConfig
from peft import PeftModel
from torchvision import transforms

# --- 1. CONFIGURATION ---
BASE_MODEL_ID = "google/vit-base-patch16-224-in21k"
LORA_ADAPTER_PATH = "./vit-eurosat-lora"  # Path where you saved model.save_pretrained()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# EuroSAT Class Mapping
CLASSES = [
    "Annual Crop", "Forest", "Herbaceous Vegetation", "Highway", 
    "Industrial", "Pasture", "Permanent Crop", "Residential", 
    "River", "Sea Lake"
]

# --- 2. LOAD THE MODEL (The QLoRA Way) ---
print("Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_skip_modules=["classifier"],
)

# Load base model
base_model = ViTForImageClassification.from_pretrained(
    BASE_MODEL_ID, 
    num_labels=len(CLASSES), 
    quantization_config=bnb_config, 
    device_map="auto"
)

# Load and attach the LoRA adapters
print("Attaching LoRA adapters...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
model.eval()

# --- 3. PREPROCESSING PIPELINE ---
# Must match the training transforms exactly
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict(image_path):
    # Load and transform image
    image = Image.open(image_path).convert("RGB")
    pixel_values = inference_transform(image).unsqueeze(0).to(DEVICE) # Add batch dimension
    
    # Run Inference
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            outputs = model(pixel_values).logits
            probabilities = torch.nn.functional.softmax(outputs, dim=-1)
            confidence, predicted_idx = torch.max(probabilities, dim=1)
            
    class_name = CLASSES[predicted_idx.item()]
    conf_score = confidence.item() * 100
    
    return class_name, conf_score

# --- 4. RUN A TEST ---
# Replace 'test_image.jpg' with a real path to a satellite image
class_name, confidence = predict("/home/akanungo/sat-data-finetuning/inference_script/test_image.jpg")
print(f"Prediction: {class_name} ({confidence:.2f}%)")