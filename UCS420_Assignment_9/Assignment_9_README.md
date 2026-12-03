# UCS420 – Cognitive Computing | Lab Assignment 9

This package contains two independent Google Colab projects:

1. **Medicine Bottle Label Reading Cognitive Assistant** — OpenCV image preprocessing, EasyOCR, rule-based NLP/information extraction, and a Gradio interface.
2. **Emotion-Aware Cognitive Assistant** — FER-2013 data loading, CNN training with TensorFlow/Keras, OpenCV face detection, evaluation, and a Gradio interface.

## Getting started
- Open each `.ipynb` notebook in Google Colab.
- Run cells from top to bottom in a fresh runtime.
- For the medicine assistant, upload a clear medicine label image to the app.
- For the emotion assistant, first download FER-2013 from https://www.kaggle.com/datasets/msambare/fer2013 and upload its extracted ZIP when prompted.

## Important
The notebooks contain executable implementations, not precomputed results. The emotion model must be trained in Colab before its inference interface can be used. No test metrics are fabricated. Check the actual output from your run and preserve the generated model and evaluation figures.

All outputs are educational prototypes. OCR and expression classification can be wrong. Do not use them to make medical or psychological decisions.
