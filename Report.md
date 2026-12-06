# Breast Cancer Diagnosis Using Machine Learning: Analysis

## The problem

Breast cancer is the most commonly diagnosed cancer in women, and accurate diagnosis of biopsy samples is critical for early treatment. The model classifies a tumour as benign or malignant from 30 cell-nucleus measurements, such as texture, concavity and radius, taken from digitised fine-needle aspirate images in the UCI Breast Cancer Wisconsin (Diagnostic) dataset of 569 patients. 

## Results and performance

On 114 unseen test patients, Logistic Regression achieved a 96.5% accuracy, 97.5% precision and 92.9% recall, missing 3 of 42 cancers with one false alarm. Naive Bayes reached 93.9% accuracy and perfect precision, raising no false alarms, but its recall was only 83.3% and it missed 7 cancers. The confusion matrices show both models err more by missing cancers than by raising false alarms. Recall matters more, because a missed cancer is far more harmful than a false alarm, so Logistic Regression is the better model. These figurs come from a single 80/20 split, so a different split would give slightly different scores. 

| Model | Accuracy | Precision | Recall | Missed cancers | False alarms |
|---|---|---|---|---|---|
| Logistic Regression | 96.5% | 97.5% | 92.9% | 3 | 1 |
| Naive Bayes | 93.9% | 100% | 83.3% | 7 | 0 |

## Limitations and ethical considerations

The dataset is small, dates from 1990s and comes from one hospital in Wisconsin, so the model may not generlise to other populations, clinical practices or equipment. It records no age, ethnicity or other demographics, so bias across patient groups cannot even be measured. Even three missed cancers accross in 114 patients would be unacceptable without human oversight, while false alarms cause anxiety and unnecessary invasive tests. The data is public and anonymised, which suits learning but real use would raise questions of accountability when the model is wrong. Patient data also requires consent, anonymisation and secure storage. The model should therefore support pathologists rather than replace them, and would need clinical validation and regulatory approval before real use. 

## Reference

Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993) Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B