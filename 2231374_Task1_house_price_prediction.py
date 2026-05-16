# -*- coding: utf-8 -*-

# Importing necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('houseprice_data.csv')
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

"""
The heatmap correlation shows the correlation between the price of a house and other features of the house, such as the number of bedrooms, bathrooms, square footage, and location. The darker the color, the stronger the correlation.

Positive correlations

The strongest positive correlations are with the number of bedrooms, bathrooms, and square footage. This means that houses with more bedrooms, bathrooms, and square footage tend to sell for higher prices.

Other positive correlations include:

Grade: Houses with a higher grade tend to sell for higher prices.
Sqft_above: This is the square footage of the house above ground level. Houses with more sqft_above tend to sell for higher prices.
Yr_renovated: Houses that have been renovated recently tend to sell for higher prices.
Zipcode: Houses in more desirable zipcodes tend to sell for higher prices.
Sqft_living15: This is the square footage of the house in 2015. Houses that have appreciated in value since 2015 tend to sell for higher prices.
Negative correlations

There are a few negative correlations, but they are generally weaker than the positive correlations.

Long: Houses that are located further east tend to sell for lower prices.
Sqft lot15: This is the square footage of the lot in 2015. Houses that have depreciated in value since 2015 tend to sell for lower prices.
It is important to note that correlation does not equal causation. Just because two features are correlated does not mean that one causes the other. For example, the fact that the number of bedrooms is correlated with price does not mean that adding more bedrooms to a house will automatically increase its value.

However, the heatmap correlation can be a useful tool for understanding which features are most important to buyers and sellers. It can also be used to identify potential outliers and anomalies.

For example, if you see a house with a high number of bedrooms and bathrooms but a low price, this could be a red flag. It is possible that the house is located in a bad neighborhood or that there is something wrong with the property.

Overall, the heatmap correlation is a valuable tool for understanding and analyzing real estate data."""

df = df.drop(['zipcode', 'lat', 'long', 'sqft_living15', 'sqft_lot15'], axis=1)
df

X = df.drop(['price'], axis=1)
y = df['price']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
# Model development
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Print the results
print(f'Mean Squared Error (MSE): {mse}')
print(f'Root Mean Squared Error (RMSE): {rmse}')
print(f'Mean Absolute Error (MAE): {mae}')
print(f'R-squared (R^2): {r2}')

"""The R^2 value of 0.652 indicates that the model explains a substantial portion of the variability in the target variable. R^2 represents the proportion of the variance in the dependent variable explained by the model. In this case, approximately 65.2% of the variance in the target variable is explained by your model.

The MSE, RMSE, and MAE values provide insights into the magnitude of errors, and while they may seem large, the interpretation depends on the scale of your target variable.

Overall, your model seems to be performing reasonably well, explaining a significant amount of the variance in the target variable. Consider the specific context of your problem and the scale of your target variable when assessing the magnitude of errors. If the scale is reasonable for your application, these results suggest a decent regression model.
"""

# Scatter plot
plt.scatter(y_test, y_pred, alpha=0.5)
plt.title('Actual vs. Predicted Values')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.show()

"""The scattered plot shows the relationship between the actual and predicted values of a regression model. The dots on the plot represent individual data points, with the actual value on the x-axis and the predicted value on the y-axis.

The ideal scenario is for all of the dots to fall on a perfect diagonal line, which would indicate that the model is perfectly predicting the actual values. However, in reality, the dots will always be somewhat scattered. This is because no model is perfect, and there will always be some error in the predictions.

The scattered plot in the image shows that the model is generally doing a good job of predicting the actual values. Most of the dots are close to the diagonal line. However, there are a few outliers that are further away from the line. These outliers may be due to noise in the data or to the model not being able to capture the complexity of the data in these cases.

Overall, the scattered plot shows that the model is generally doing a good job of predicting the actual values. However, there are a few areas where the model could be improved, such as reducing the overprediction bias and capturing the non-linearity of the relationship between the actual and predicted values.
"""

