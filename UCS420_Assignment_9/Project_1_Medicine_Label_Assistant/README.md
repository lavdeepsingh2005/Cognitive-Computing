# Medicine Bottle Label Reading Cognitive Assistant

## Run
1. Open `Medicine_Label_Assistant.ipynb` in Google Colab.
2. Select Runtime → Run all.
3. Wait for EasyOCR to install and download its English model.
4. Upload a clear medicine label image in the Gradio interface.

## What it does
OpenCV preprocessing → EasyOCR text extraction → conservative rule-based field extraction → plain-language summary.

## Notes
- Internet access is required in Colab for package installation and OCR model weights.
- The first OCR run may take several minutes.
- OCR can misread labels. Verify all fields against the original packaging.
- This is an educational prototype, not a medical device or prescribing tool.
- The `outputs/` and `sample_images/` folders are provided for your own test cases.
