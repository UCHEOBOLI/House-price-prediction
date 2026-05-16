# -*- coding: utf-8 -*-
"""NBA prediction.ipynb

"""
# importing necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('nba_rookie_data.csv')
df.head()

df.info()

df.describe()

df.corr()

import seaborn as sns
# Plotting the correlation heatmap
corrmat = df.corr()
top_corr_features = corrmat.index
plt.figure(figsize=(15,10))

g=sns.heatmap(df[top_corr_features].corr(),annot=True,cmap="RdYlGn")

df = df.drop(['Name','Field Goal Attempts',	'Field Goal Percent', '3 Point Attempt', '3 Point Percent', 'Free Throw Attempts',	'Free Throw Percent', 'Offensive Rebounds',	'Defensive Rebounds'], axis=1)
df.head()

# Split the data into features and target variable
X = df.drop('TARGET_5Yrs', axis=1)
y = df['TARGET_5Yrs']

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Logistic Regression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
logreg_preds = logreg.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report
# Evaluating Logistic Regression Model
logistic_accuracy = accuracy_score(y_test, logreg_preds)
print(f'Logistic Regression Accuracy: {logistic_accuracy:.2f}')

logistic_class_report = classification_report(y_test, logreg_preds)
print('Logistic Regression Classification Report:\n', logistic_class_report)

"""Logistic Regression:

In evaluating the performance of the Logistic Regression model, I observe a balanced precision-recall trade-off. For Class 0, the precision is 65%, indicating the accuracy of positive predictions, while the recall is 55%, highlighting the model's ability to capture true negatives. In contrast, for Class 1, the precision is higher at 76%, suggesting fewer false positives, and the recall is 83%, indicating a strong ability to capture true positives. The F1-scores, which harmonize precision and recall, are 59% for Class 0 and an impressive 79% for Class 1. The overall accuracy of the Logistic Regression model stands at 72%, showcasing its capability to correctly classify instances across both classes.
"""

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, logreg_preds)

# Using seaborn to create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Class 0', 'Class 1'],
            yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix for Logistic Regression')
plt.show()

"""This means that the model correctly predicted 54 positive cases (TP) and 140  negative cases (TN). The model incorrectly predicted 9 positive cases as negative (FN) and 45 negative cases as positive (FP)."""

# Gaussian Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_preds = nb.predict(X_test)

# Evaluating Naive Bayes Model
nb_accuracy = accuracy_score(y_test, nb_preds)
print(f'Naive Bayes Accuracy: {nb_accuracy:.2f}')

nb_class_report = classification_report(y_test, nb_preds)
print('Naive Bayes Classification Report:\n', nb_class_report)

"""Naive Bayes:

The Naive Bayes model exhibits an interesting trade-off between precision and recall, particularly for Class 0 and Class 1. Class 0 demonstrates a precision of 52%, implying a moderate accuracy in positive predictions, while the recall is a robust 85%, indicating a strong ability to capture true negatives. In Class 1, precision significantly improves to 86%, minimizing false positives, but recall decreases to 54%. This suggests the model is adept at minimizing false positives for Class 1 but may miss some true positives. The F1-scores for Class 0 and Class 1 are 65% and 67%, respectively. The overall accuracy of the Naive Bayes model is 66%.

"""

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, nb_preds)

# Using seaborn to create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Class 0', 'Class 1'],
            yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix for Naive Bayes')
plt.show()

"""This means that the model correctly predicted 84 positive cases (TP) and 92 negative cases (TN). The model incorrectly predicted 11 positive cases as negative (FN) and 15 negative cases as positive (FP)."""

# Neural Network
nn = MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500)
nn.fit(X_train, y_train)
nn_preds = nn.predict(X_test)

# Evaluating Neural Network Model
nn_accuracy = accuracy_score(y_test, nn_preds)
print(f'Neural Network Accuracy: {nn_accuracy:.2f}')

nn_class_report = classification_report(y_test, nn_preds)
print('Neural Network Classification Report:\n', nn_class_report)

"""Neural Network:

The Neural Network model displays a notable precision-recall balance for both classes. In Class 0, the precision is 58%, indicating accurate positive predictions, while the recall is 78%, highlighting the model's ability to capture true negatives effectively. For Class 1, precision is a robust 84%, minimizing false positives, and recall is 67%. The F1-scores for Class 0 and Class 1 are 67% and 75%, respectively. The overall accuracy of the Neural Network model is 71%. These metrics suggest that the Neural Network achieves a good compromise between precision and recall, making it a strong contender for your classification task.

"""

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, nn_preds)

# Using seaborn to create a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Class 0', 'Class 1'],
            yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix for Neural network')
plt.show()

"""This means that the model correctly predicted 94 positive cases (TP) and 97  negative cases (TN). The model incorrectly predicted 6 positive cases as negative (FN) and 3 negative cases as positive (FP).

In summary, each model has its strengths and weaknesses, and the choice depends on the specific requirements the task. If precision is crucial, the Naive Bayes model might be suitable, while the Neural Network excels in achieving a balance between precision and recall. The Logistic Regression model demonstrates a well-rounded performance with a balanced approach to both classes.
"""



