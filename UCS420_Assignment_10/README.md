# UCS420 Assignment 10 – Diabetes Care Information Assistant

**Roll number:** 1024170197  
**Parity:** Odd (last digit 7)  
**Selected topic:** Diabetes Care Information Assistant

## Contents
- `Diabetes_Care_Information_Assistant.ipynb` — Google Colab notebook.
- `requirements.txt` — Python dependencies.
- `sample_queries/test_queries.txt` — sample test queries.
- `outputs/` — place to save your exported metrics, plots and screenshots.

## Run in Google Colab
1. Open https://colab.research.google.com/ and upload/open the notebook.
2. Select Runtime → Run all, or execute the cells sequentially.
3. Allow the notebook to install packages and download NLTK language resources.
4. Review the labelled corpus, taxonomy, concepts and relationships.
5. Train and evaluate the TF-IDF + Logistic Regression classifier.
6. Review the required test cases and launch the Gradio interface.
7. Enter multiple queries, one per line.

## Assignment coverage
- 96 labelled queries across 8 intent categories.
- 4 major taxonomy categories with 2 subcategories each.
- 13 domain concepts and 14 relationships.
- Lowercase conversion, tokenization, stopword removal and lemmatization.
- TF-IDF + Logistic Regression.
- Accuracy, macro precision, macro recall, macro F1 and confusion matrix.
- Knowledge base and rule-based reasoning, including emergency escalation, low-confidence handling, unsupported-query handling and medication safety.
- Interactive multi-query Gradio interface.

## Important
Metrics are computed by the notebook at runtime; no evaluation results are hardcoded. The corpus is manually authored for an academic demonstration and is not a clinically validated dataset. This assistant provides general education only and must not be used for diagnosis, treatment decisions or medication dosing.
