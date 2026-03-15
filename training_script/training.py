import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from transformers import ViTForImageClassification, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import os

# --- 1. CONFIGURATION ---
MODEL_ID = "google/vit-base-patch16-224-in21k"
DATASET_ID = "timm/eurosat-rgb"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4
EPOCHS = 3
LEARNING_RATE = 2e-4
SAVE_DIR = "./vit-eurosat-lora" # Where the adapter will live

# --- 2. OBSERVABILITY SETUP (TensorBoard) ---
writer = SummaryWriter(log_dir="./logs/eurosat_finetuning")

# --- 3. DATASET PREPARATION (70-10-20 Split) ---
raw_dataset = load_dataset(DATASET_ID, split="train")
train_testvalid = raw_dataset.train_test_split(test_size=0.3, seed=42)
test_valid = train_testvalid['test'].train_test_split(test_size=0.66, seed=42)

dataset_dict = {'train': train_testvalid['train'], 'val': test_valid['train'], 'test': test_valid['test']}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def preprocess(batch):
    pixel_values = [transform(img.convert("RGB")) for img in batch["image"]]
    return {"pixel_values": pixel_values, "label": batch["label"]}

for split in dataset_dict:
    dataset_dict[split] = dataset_dict[split].with_transform(preprocess)

train_loader = DataLoader(dataset_dict['train'], batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(dataset_dict['val'], batch_size=BATCH_SIZE)
test_loader = DataLoader(dataset_dict['test'], batch_size=BATCH_SIZE)

# --- 4. QLORA MODEL SETUP ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_skip_modules=["classifier"],
)

model = ViTForImageClassification.from_pretrained(
    MODEL_ID, num_labels=10, quantization_config=bnb_config, device_map="auto"
)

model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=16, lora_alpha=16, target_modules=["query", "value"], 
    lora_dropout=0.05, bias="none", modules_to_save=["classifier"],
)
model = get_peft_model(model, lora_config)

# --- 5. TRAINING ENGINE WITH MEMORY TRACKING ---
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda')

def run_epoch(loader, epoch, is_train=True):
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(loader, desc="Train" if is_train else "Val")
    
    for i, batch in enumerate(pbar):
        inputs = batch["pixel_values"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        with torch.amp.autocast('cuda'):
            outputs = model(inputs).logits
            loss = criterion(outputs, labels)
            if is_train: loss = loss / GRAD_ACCUM_STEPS

        if is_train:
            scaler.scale(loss).backward()
            if (i + 1) % GRAD_ACCUM_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        
        # Metrics
        current_loss = loss.item() * (GRAD_ACCUM_STEPS if is_train else 1)
        total_loss += current_loss
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Record Memory Usage
        mem_used = torch.cuda.memory_allocated(DEVICE) / (1024**2) # In MB
        
        # Log to TensorBoard
        step = epoch * len(loader) + i
        if is_train:
            writer.add_scalar("Loss/train", current_loss, step)
            writer.add_scalar("Memory/Allocated_MB", mem_used, step)

        pbar.set_postfix(acc=100.*correct/total, mem=f"{mem_used:.0f}MB")

    avg_acc = 100.*correct/total
    return total_loss/len(loader), avg_acc

# --- 6. MAIN LOOP & SAVING ---
for epoch in range(EPOCHS):
    train_loss, train_acc = run_epoch(train_loader, epoch, is_train=True)
    val_loss, val_acc = run_epoch(val_loader, epoch, is_train=False)
    
    writer.add_scalar("Accuracy/Val", val_acc, epoch)
    print(f"Epoch {epoch} Summary: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

# SAVE ONLY THE LORA ADAPTERS
model.save_pretrained(SAVE_DIR)
print(f"LoRA adapters saved to {SAVE_DIR}")
writer.close()