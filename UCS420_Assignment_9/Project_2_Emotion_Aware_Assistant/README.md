# Emotion-Aware Cognitive Assistant

## Run
1. Download FER-2013 from https://www.kaggle.com/datasets/msambare/fer2013 or use another compatible FER-2013 directory archive.
2. Open `Emotion_Aware_Assistant.ipynb` in Google Colab.
3. Run the installation and dataset cells.
4. Upload the extracted ZIP when prompted, or change `DATA_ROOT` to the dataset directory.
5. Run the notebook sequentially to train, evaluate and launch the assistant.

## Expected dataset layout
`train/<class_name>/*` and `test/<class_name>/*`, where class names are `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

## Notes
- Dataset access may require a Kaggle account.
- Training time and results depend on Colab hardware and dataset version.
- No pretrained model or fabricated accuracy is included; the notebook trains and evaluates the CNN.
- Predictions describe visible expression categories and do not establish actual emotional states.
