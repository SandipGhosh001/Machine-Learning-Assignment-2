# Hotel Booking Cancellation Prediction

## Problem Statement

Predict whether a hotel booking will be cancelled (1) or not (0) using the booking details, and compare 5 classification models on the same dataset.

## Dataset Description

**Source:** Hotel Booking Demand dataset on Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

**Why I chose it:** Cancellations are a real problem for hotels. The dataset is large, has a mix of numeric and categorical features, and has real missing values and duplicates to deal with.

- **Size:** 119,390 rows and 32 columns (87,370 rows after removing duplicates)
- **Target variable:** `is_canceled` (0 = not cancelled, 1 = cancelled)
- **Feature types:** 19 numeric features (e.g. lead_time, adr, adults, booking_changes) and 12 categorical features (e.g. hotel, meal, country, market_segment, deposit_type)
- **Class distribution:** originally 62.96% not cancelled and 37.04% cancelled. After removing duplicates it is 72.5% not cancelled (63,346 rows) and 27.5% cancelled (24,024 rows), so the classes are moderately imbalanced.

## GitHub Repository Link

https://github.com/SandipGhosh001/Machine-Learning-Assignment-2

## Models Used

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7972 | 0.8470 | 0.6830 | 0.4897 | 0.5704 | 0.4529 |
| Decision Tree | 0.8007 | 0.7526 | 0.6366 | 0.6410 | 0.6388 | 0.5012 |
| kNN | 0.7781 | 0.8037 | 0.6042 | 0.5594 | 0.5809 | 0.4309 |
| Naive Bayes | 0.3746 | 0.5673 | 0.3048 | 0.9946 | 0.4666 | 0.1973 |
| Random Forest (Ensemble) | 0.8510 | 0.9094 | 0.7842 | 0.6323 | 0.7001 | 0.6087 |

### Graphs

All metrics together:

![All metrics comparison](images/all_metrics_comparison.png)

Accuracy:

![Accuracy](images/accuracy.png)

AUC:

![AUC](images/auc.png)

Precision:

![Precision](images/precision.png)

Recall:

![Recall](images/recall.png)

F1 Score:

![F1 Score](images/f1_score.png)

MCC:

![MCC](images/mcc.png)

### Observations

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | Good baseline with 79.72% accuracy and an AUC of 0.847. Precision (0.683) is much higher than recall (0.4897), so it misses over half of the actual cancellations. |
| Decision Tree | Accuracy of 80.07% and a much better recall (0.641) than Logistic Regression, so it catches more cancellations. Its AUC is the lowest apart from Naive Bayes (0.7526), probably because the tree is unpruned and overfits. |
| kNN | Accuracy of 77.81%, lower than Logistic Regression and Decision Tree, but its recall and F1 are better than Logistic Regression. Prediction is slow because it calculates distances to all training rows across 246 features. |
| Naive Bayes | Weakest model with 37.46% accuracy and an AUC of 0.5673. Recall is very high (0.9946) only because it predicts almost every booking as cancelled, which gives low precision (0.3048). The independence assumption does not suit these one-hot encoded features. |
| Random Forest (Ensemble) | Best on accuracy (0.8510), precision, F1, MCC and AUC (0.9094). Recall (0.6323) is slightly below the Decision Tree, but overall it is the most balanced model. |
| **Overall Winner for your dataset?** | **Random Forest.** It has the best F1 (0.7001), MCC (0.6087) and AUC (0.9094), which matters because the classes are imbalanced. |

## Preprocessing

- Dropped `company` (94.31% missing). Filled `agent` and `children` with the median and `country` with the mode
- Removed 32,020 duplicate rows (119,390 down to 87,370)
- Dropped `reservation_status` and `reservation_status_date` because they leak the target
- One-hot encoding of the categorical columns (drop_first=True), giving 246 features
- 80:20 stratified train-test split with random_state=42 (69,896 train rows and 17,474 test rows). The test set is saved as `test_data.csv`
- StandardScaler fitted on the training data only. It is used for Logistic Regression, kNN and Naive Bayes (the tree models use unscaled data)

## Model Configurations

- Logistic Regression: max_iter=1000, random_state=42
- Decision Tree: default settings, random_state=42
- kNN: n_neighbors=5
- Naive Bayes: GaussianNB, default settings
- Random Forest: n_estimators=100, random_state=42

## How to Run

1. Install the libraries: `pip install -r requirements.txt`
2. Copy `hotel_bookings.csv` from the `Data Sets` folder next to the notebook (or change the file path in the first code cell)
3. Open `model/2026ct05122_Assignment2.ipynb` in Jupyter or Google Colab and run all cells

## Repository Structure

```
Machine-Learning-Assignment-2/
├── README.md
├── requirements.txt
├── test_data.csv
├── Data Sets/
│   └── hotel_bookings.csv
├── images/
│   └── (metric graphs as PNG)
└── model/
    └── 2026ct05122_Assignment2.ipynb
```
