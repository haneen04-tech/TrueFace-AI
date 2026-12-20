🚀 TrueFace AI — AI-Powered Image Authenticity Detection

Upload an image. Let AI investigate what’s hidden in the pixels.

TrueFace AI is a deep-learning web application that analyzes uploaded images and classifies them into Real, Deepfake, or AI-Generated categories. It uses a pretrained ResNet-18 model with transfer learning and provides a confidence score for each prediction.


GitHub:https://github.com/haneen04-tech/TrueFace-AI.git

📸 Demo & Visuals

<img width="1917" height="932" alt="image" src="https://github.com/user-attachments/assets/348a0c01-ea1a-4cb7-a0d8-6cc3ef592321" />
Detection Result
<img width="1052" height="782" alt="image" src="https://github.com/user-attachments/assets/177d1e54-ca4c-4a6e-9308-e9d8f0f3439f" />



Confidence Score
<img width="1103" height="828" alt="image" src="https://github.com/user-attachments/assets/067c3e9f-ad84-4441-a988-a813f45dc95f" />

<img width="882" height="487" alt="image" src="https://github.com/user-attachments/assets/cca82413-e735-4c70-884a-8bf8f89e7c4f" />

## ✨ Key Features

* **Three-Class Detection:** Identifies images as Real, Deepfake, or AI-Generated.
* **Transfer Learning:** Uses pretrained ResNet-18 and adapts it for three-class classification.
* **Image Preprocessing:** Resizing, center cropping, and ImageNet-based normalization for consistent model input.
* **Confidence Scoring:** Uses Softmax probabilities to display the model's prediction confidence.
* **Web-Based Inference:** Upload an image directly through the Flask application.
* **Image Processing:** Uses PIL and Torchvision for handling and preprocessing uploaded images.


## 🧠 How It Works

1. **User Upload:** The user uploads an image through the web interface.
2. **Image Preprocessing:** The image is processed and transformed into the format expected by ResNet-18.
3. **Feature Extraction:** The trained ResNet-18 model extracts visual features from the image.
4. **Model Prediction:** The final classification layer produces predictions for three classes.
5. **Confidence Estimation:** Softmax converts the model output into class probabilities.
6. **Result Delivery:** The application displays the predicted category and confidence score.



## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python |
| **Deep Learning** | PyTorch, Torchvision |
| **Model** | ResNet-18 |
| **Backend** | Flask |
| **Frontend** | HTML, CSS, JavaScript |
| **Image Processing** | PIL, Torchvision |
| **Training Techniques** | 	Transfer Learning, Fine-Tuning, Data Augmentation, Dropout|
| **Optimizer** |	AdamW |	
| **Loss Function** |CrossEntropyLoss |	
| **Confidence Estimation** |Softmax |


<img width="732" height="740" alt="image" src="https://github.com/user-attachments/assets/8319c809-af27-4f91-9ca2-4cce499b3f52" />




## ⚙️ Getting Started

Follow these steps to set up and run the project locally:

### 1. Clone the Repository
```bash
git clone https://github.com/haneen04-tech/TrueFace-AI.git
cd TrueFace-AI
```


### 2. Create a Virtual Environment
```bash
python -m venv venv
```

### 3. Activate the Environment
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
* **Windows (CMD):**
  ```cmd
  .\venv\Scripts\activate.bat
  ```
* **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the Application
```bash
python app.py
```
Pretrained Model: The trained model weights (trueface_model.pth) are included in the repository, allowing users to perform inference without retraining the model.

Once started, open your web browser and navigate to:
👉 **http://127.0.0.1:5000**

## 🧩 Technical Challenges

* **Consistent Image Preprocessing:** Different image sizes and formats can affect model predictions. A standardized preprocessing pipeline ensures uploaded images are transformed consistently before inference.
* **Adapting ResNet-18:** The original ImageNet model supports many classes, so its final classification layer was replaced to produce predictions for the project's three target classes.
* **Deploying the Model with Flask:** The trained PyTorch model needs to be loaded and connected to the web application's image-upload workflow so predictions can be generated from user uploads.
* **Confidence Estimation:**  Softmax is used to convert model outputs into class probabilities. These probabilities represent prediction confidence but do not guarantee prediction correctness.

## ⚠️ Limitations

* **Data Dependency:** Detection performance depends heavily on the diversity and quality of the training data.
* **Unseen Techniques:** New or unseen image-generation techniques may be harder to classify.
* **Artifact Sensitivity:** Image compression, resizing, and other transformations can affect predictions.
* **Probabilistic Nature:** A confidence score represents the model's estimated probability; it is not proof that an image is authentic or fake.
* **Model Evaluation:** The current training pipeline does not include an independent validation or test split. Therefore, training accuracy alone cannot establish the model's performance on unseen images.
## 🔮 Future Improvements

* **Video Deepfake Detection:** Extend the model to handle video files by extracting frames and analyzing temporal patterns.
* **Model Evaluation:** Introduce independent validation and test datasets to evaluate accuracy, precision, recall, F1-score, and generalization performance.
* **Dataset Expansion:** Train the system on larger, more diverse datasets to improve generalisation across various skin tones, lighting conditions, and camera angles.
* **Cloud Deployment & Scalability:** Deploy the application using cloud infrastructure (like AWS or GCP) with scalable inference containers to handle high concurrent traffic.
## 🤝 Contributing

Contributions, suggestions, and improvements are welcome. Feel free to fork the repository, create a feature branch, and submit a pull request.

## 📄 License

This project is available under the license specified in the repository.

## ✉️ Contact

* **Developer:** Haneen Baghdadi
* **Connect:** Feel free to reach out through GitHub or LinkedIn for questions, suggestions, or collaboration opportunities.

