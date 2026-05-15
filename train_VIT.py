print("Loading os...")
import os
print("OS Loaded!")
print("Loading torch...")
import torch
print("Torch Loaded!")
print("Loading numpy...")
import numpy as np
print("Numpy Loaded!")
print("Loading transformers...")
from transformers import (
    ViTImageProcessor, 
    ViTForImageClassification, 
    TrainingArguments, 
    Trainer
)
from transformers import DefaultDataCollator
print("Transformers Loaded!")
print("Loading ptflops...")
from ptflops import get_model_complexity_info
print("Ptflops Loaded!")
print("Loading evaluate...")
import evaluate
print("Evaluate Loaded!")
print("Loading datasets...")
from datasets import load_dataset
print("Datasets Loaded!")
print("Loading visualization tools...")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
print("Visualization tools Loaded!")
# 1. Setup Dataset (Local Folders)
data_path = "helmet_VIT_classification-5"
dataset = load_dataset("imagefolder", data_files={
    "train": f"{data_path}/train/**",
    "validation": f"{data_path}/valid/**"
})

labels = dataset["train"].features["label"].names
label2id, id2label = {l: i for i, l in enumerate(labels)}, {i: l for i, l in enumerate(labels)}

from torchvision.transforms import (
    CenterCrop,
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)

# 2. Preprocessing
model_checkpoint = "google/vit-base-patch16-224-in21k"
image_processor = ViTImageProcessor.from_pretrained(model_checkpoint)

size = image_processor.size["height"]
normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)

_train_transforms = Compose([
    RandomResizedCrop(size),
    RandomHorizontalFlip(),
    ColorJitter(brightness=0.2, saturation=0.2), # Matches YOLO hsv_v=0.1, hsv_s=0.25
    ToTensor(),
    normalize,
])

_val_transforms = Compose([
    Resize(size),
    CenterCrop(size),
    ToTensor(),
    normalize,
])

def train_transforms(examples):
    examples["pixel_values"] = [_train_transforms(img.convert("RGB")) for img in examples["image"]]
    examples["labels"] = examples["label"]
    return examples

def val_transforms(examples):
    examples["pixel_values"] = [_val_transforms(img.convert("RGB")) for img in examples["image"]]
    examples["labels"] = examples["label"]
    return examples

# Apply transformations
train_ds = dataset["train"].with_transform(train_transforms)
val_ds = dataset["validation"].with_transform(val_transforms)

# 3. Load Model
model = ViTForImageClassification.from_pretrained(
    model_checkpoint,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

# 4. Metrics Calculation (P, R, Accuracy)
clf_metrics = evaluate.combine(["accuracy", "precision", "recall"])

def compute_metrics(p):
    predictions = np.argmax(p.predictions, axis=1)
    return clf_metrics.compute(predictions=predictions, references=p.label_ids)

training_args = TrainingArguments(
    output_dir="./helmet_vit_results2",
    per_device_train_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=10,
    learning_rate=2e-5,
    remove_unused_columns=False, # STOP the early deletion
    load_best_model_at_end=True,
    logging_dir='./logs',
)

# 6. Define a Custom Collator to filter out non-tensor data
def col_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example["labels"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

# 7. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    data_collator=col_fn, # Use our custom filter function here
)

# 7. Execution
print("Starting Training...")
train_results = trainer.train()

# 8. Final Evaluation & Stats
metrics = trainer.evaluate()
total_params = sum(p.numel() for p in model.parameters())

# Calculate GFLOPs
with torch.cuda.device(0) if torch.cuda.is_available() else torch.cpu:
    macs, _ = get_model_complexity_info(model, (3, 224, 224), as_strings=False, print_per_layer_stat=False)
    gflops = (macs * 2) / 1e9

# 9. Output Ultralytics-style Summary
print("\n" + "="*60)
print(f"{'Class':<15} {'Images':<10} {'P':<10} {'R':<10} {'Accuracy':<10}")
print("-" * 60)
print(f"{'all':<15} {len(dataset['validation']):<10} {metrics['eval_precision']:<10.3f} {metrics['eval_recall']:<10.3f} {metrics['eval_accuracy']:<10.3f}")
print("-" * 60)
print(f"Speed: {metrics['eval_runtime']/len(dataset['validation'])*1000:.1f}ms inference per image")
print(f"Training completed in {train_results.metrics['train_runtime']/3600:.3f} hours.")
print(f"Model Summary: {model.config.num_hidden_layers} layers, {total_params:,} parameters, {gflops:.1f} GFLOPs")
print("="*60)

# 10. Generate Confusion Matrix
print("\nGenerating Confusion Matrix...")
predictions = trainer.predict(val_ds)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix - ViT Helmet Detection')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved to confusion_matrix.png")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

# 11. Save Weights
torch.save(model.state_dict(), "helmet_vit_model2.pth")
print("Saved: helmet_vit_model2.pth")