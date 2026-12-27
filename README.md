# 🥦 Vegetable Image Classification
 
A convolutional neural network (CNN), built from scratch in Keras, that recognizes **15 types of vegetables** from a photo. It comes with a Streamlit web app.
 
**98.6% accuracy on the 3,000-image test set**, with only **167K parameters** (about 2 MB).
 
## Features
 
- Upload a `jpg`, `jpeg`, `png` or `webp` image
- See the predicted vegetable and its confidence
- View the probabilities for all 15 classes and a top 5 chart
- Trained model included, so you can run the app without training
 
## Results
 
| Split      | Images | Accuracy | Loss  |
| ---------- | -----: | -------: | ----: |
| Train*     | 15,000 |   97.84% | 0.081 |
| Validation |  3,000 |   97.83% | 0.074 |
| Test       |  3,000 |   98.63% | 0.062 |
 
\* Measured on augmented training images.
 
Macro-average precision, recall and F1-score on the test set are all **0.99**. The hardest cases were Cauliflower (recall 0.95), Cucumber (recall 0.96) and Pumpkin (precision 0.96). The confusion matrix is in [`notebook.ipynb`](notebook.ipynb).
 
## Model
 
| Layer                  | Output shape   | Parameters |
| ---------------------- | -------------- | ---------: |
| Input                  | 224 × 224 × 3  |          0 |
| Conv2D (32) + ReLU     | 224 × 224 × 32 |        896 |
| MaxPooling             | 112 × 112 × 32 |          0 |
| Conv2D (64) + ReLU     | 112 × 112 × 64 |     18,496 |
| MaxPooling             | 56 × 56 × 64   |          0 |
| Conv2D (128) + ReLU    | 56 × 56 × 128  |     73,856 |
| MaxPooling             | 28 × 28 × 128  |          0 |
| GlobalAveragePooling2D | 128            |          0 |
| Dense (512) + ReLU     | 512            |     66,048 |
| Dropout (0.5)          | 512            |          0 |
| Dense (15) + Softmax   | 15             |      7,695 |
 
**Training setup**
 
- Optimizer: Adam. Loss: categorical cross-entropy. Batch size: 32
- Augmentation: rotation, shift, shear, zoom and horizontal flip
- Early stopping on validation loss (patience 5). Training stopped after 28 of 30 epochs and kept the weights from epoch 23
 
## Dataset
 
[Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) by M Israk Ahmed (CC BY-SA 4.0): 21,000 images, 1,400 per class. The official split is used: 1,000 train, 200 validation and 200 test images per class.
 
**Classes:** Bean, Bitter Gourd, Bottle Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, Tomato
 
## Getting Started
 
### Run the app
 
```bash
git clone https://github.com/youssefhassan-dev/vegetable-image-classification.git
cd vegetable-image-classification
 
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
pip install -r requirements.txt
streamlit run app.py
```
 
On macOS, if `tensorflow-cpu` fails to install, use `pip install tensorflow` instead.
 
### Train the model yourself
 
```bash
pip install kagglehub matplotlib seaborn jupyter
jupyter notebook notebook.ipynb
```
 
The notebook downloads the dataset into `dataset/` and saves the model to `weights/vegetable_cnn_base.keras`, replacing the included one.
 
It reads the images from `dataset/vegetables/{train,validation,test}`. If your folders are different, change the paths in Part 2. If `dataset/` already has files, skip the copy cell.
 
## Project Structure
 
```
vegetable-image-classification/
├── app.py                          # Streamlit app
├── notebook.ipynb                  # Data analysis, training and evaluation
├── requirements.txt                # App dependencies
├── packages.txt                    # System packages for Streamlit Community Cloud
└── weights/
    └── vegetable_cnn_base.keras    # Trained model
```
 
## Limitations
 
- The model always picks one of the 15 classes, even if the photo is not a vegetable.
- It was tested only on images from the same dataset. Accuracy on your own photos may be lower.
 
## Author
 
**Youssef Hassan** · [GitHub](https://github.com/youssefhassan-dev)
 
