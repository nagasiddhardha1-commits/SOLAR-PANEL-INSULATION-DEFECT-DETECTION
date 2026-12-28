# Solar Panel Defect Detection Using CNN and Grad-CAM

## Overview
This project uses deep learning to detect defects in solar panels from Electroluminescence (EL) images. A Convolutional Neural Network (CNN) classifies images into functional and defective categories. Grad-CAM is used to generate heatmaps that highlight the image regions influencing the model's predictions.

## Features
- Solar panel defect classification using CNN.
- Electroluminescence (EL) image processing.
- Grad-CAM-based heatmap visualization.
- Highlights potential defect regions.
- Interactive web interface using Streamlit.

## Dataset
- **Dataset:** ELPV (Electroluminescence Photovoltaic)
- **Total Images:** 2,624
- **Functional:** 1,803
- **Defective:** 821

## Technologies Used
- Python
- TensorFlow / Keras
- CNN
- Grad-CAM
- OpenCV
- NumPy
- Matplotlib
- Streamlit

## Project Workflow
1. Input EL images.
2. Image preprocessing and augmentation.
3. CNN model training.
4. Functional/defective classification.
5. Grad-CAM heatmap generation.
6. Visualization of potential defect regions.

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd solar_defect_detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app/streamlit_app.py
```

## Output
The application displays the predicted class along with a Grad-CAM heatmap highlighting the regions that contributed to the model's prediction.

## Note
Grad-CAM provides visual explanations of the CNN's predictions. It does not perform exact pixel-level defect segmentation.

## Author
Developed as an academic project focused on deep learning-based solar panel defect detection.
