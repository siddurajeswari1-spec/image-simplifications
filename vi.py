import torch
from PIL import Image
import requests
from transformers import CLIPProcessor, CLIPModel

# Load model and processor
model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

# Image URL
img_url = "https://images.unsplash.com/photo-1478098711619-5ab0b478d6e6"

# Load image
image = Image.open(requests.get(img_url, stream=True).raw).convert("RGB")

# Candidate labels
labels = [
    "a cat",
    "a dog",
    "a horse",
    "a car",
]

# Preprocess inputs
inputs = processor(
    text=labels,
    images=image,
    return_tensors="pt",
    padding=True
)

# Inference
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits_per_image
    probs = logits.softmax(dim=1)

# Print probabilities
print("Predictions:")
for label, prob in zip(labels, probs[0]):
    print(f"{label}: {prob.item():.4f}")

# Predicted class
best_idx = probs.argmax().item()
print(f"\nPredicted class: {labels[best_idx]}")