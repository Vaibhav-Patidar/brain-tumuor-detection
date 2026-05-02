
import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import json

class_names = ["glioma", "meningioma", "notumor", "pituitary"]

eval_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Linear(2048, 512), nn.BatchNorm1d(512),
    nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 4)
)
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()

def predict_mri(image):
    tensor = eval_tfm(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze().numpy()
    return {class_names[i]: float(probs[i]) for i in range(4)}

gr.Interface(
    fn=predict_mri,
    inputs=gr.Image(type="pil", label="Upload Brain MRI Scan"),
    outputs=gr.Label(num_top_classes=4, label="Diagnosis"),
    title="Brain MRI Tumor Classifier",
    description="Upload a brain MRI scan. Model will classify into: Glioma, Meningioma, No Tumor, or Pituitary tumor.",
    examples=[],
    theme="soft"
).launch()
