# --- Core System Architecture ---
__system_name__ = "TrueFace AI"
__core_developers__ = ["Varun Chiplunkar", "Sanika Chougule", "Riya Amburle", "Hadeel Baghdadi"]
__build_date__ = "April 2026"

import os
from flask import Flask, request, render_template, redirect, url_for
import torch
from torchvision import transforms
from PIL import Image
from model import get_trueface_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 # 5MB limit

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- 1. Load the Trained Model ---
device = torch.device("cpu")
model = get_trueface_model(num_classes=3, freeze_features=True)
model.load_state_dict(torch.load('trueface_model.pth', map_location=device))
model.eval()

# Must match ImageFolder alphabetical order
CLASS_NAMES = ['AI-Generated', 'Deepfake', 'Real'] 

# --- 2. Inference Preprocessing ---
inference_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = inference_transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    return CLASS_NAMES[predicted_idx.item()], round(confidence.item() * 100, 2)

# --- 3. Flask Routes ---
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            prediction, confidence = predict_image(filepath)
            
            return render_template('index.html', 
                                   uploaded_image=file.filename, 
                                   prediction=prediction, 
                                   confidence=confidence)
                                   
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)