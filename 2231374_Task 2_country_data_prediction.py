# -*- coding: utf-8 -*-
# importing necessary Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('country_data.csv')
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

"""The squares on the heatmap represent pairs of indicators, and the color of each square represents the strength of the correlation between the two indicators. Red squares indicate a strong positive correlation, blue squares indicate a strong negative correlation, and white squares indicate no correlation.

The strongest correlations on the heatmap are between GDP per capita and other indicators of economic development, such as life expectancy, income, and imports. This is not surprising, as GDP per capita is a good measure of a country's overall economic well-being.
"""

from sklearn.cluster import KMeans

# Extracting relevant features for clustering
features = df[['child_mort', 'exports', 'health', 'imports', 'income', 'inflation', 'life_expec', 'total_fer', 'gdpp']]

# Specifying the number of clusters (you can adjust this)
num_clusters = 3

# Applying K-means clustering
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
df['cluster'] = kmeans.fit_predict(features)

# Displaying the cluster assignments
print(df[['country', 'cluster']])

inertia = []

# Trying different values of k
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(features)
    inertia.append(kmeans.inertia_)

# Plotting the elbow curve
plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Curve for K-means Clustering')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.show()

"""The line chart showing the inertia (also known as within-cluster sum of squares) for different values of K in k-means clustering. Inertia is a measure of how well the data points in each cluster are grouped together. A lower inertia score indicates that the data points in each cluster are more tightly grouped together.

The line chart shows that the inertia score decreases as the value of K increases. This is because as the number of clusters increases, the data points are more likely to be assigned to a cluster with similar data points. However, the inertia score does not decrease indefinitely. At a certain point, the inertia score starts to plateau. This indicates that adding more clusters does not significantly improve the quality of the clustering.

The elbow point on the line chart is the point where the inertia score starts to plateau. This is the optimal value of K for the k-means clustering algorithm. In the image you sent, the elbow point is at K=3. This means that the optimal number of clusters for the data is 3.
"""

# Plotting the clusters based on two features for visualization
plt.scatter(df['income'], df['gdpp'], c=df['cluster'], cmap='viridis')
plt.title('K-means Clustering')
plt.xlabel('Income')
plt.ylabel('GDPP')
plt.show()

"""The k-means clustering algorithm is a machine learning algorithm that groups data points into clusters based on their similarity. In this case, the data points are countries, and the similarity measure is the distance between the countries in income-GDP space.

The cluster graph provides a number of insights into the distribution of countries in income-GDP space. First, it shows that there is a strong correlation between income and GDP. Second, it shows that there is a large gap between the developed countries in Cluster 1 and the underdeveloped countries in Cluster 3. Third, it shows that there is a large and diverse group of countries in Cluster 2.
"""

from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, random_state=42)
tsne_result = tsne.fit_transform(features)

df['tsne1'] = tsne_result[:, 0]
df['tsne2'] = tsne_result[:, 1]

plt.scatter(df['tsne1'], df['tsne2'], c=df['cluster'], cmap='viridis')
plt.title('TSNE Visualization of Clusters')
plt.show()

"""Based on the clustering of the data, I would give the following advice:

* Focus on developing the economies of the countries in Cluster 2. These countries have the potential to achieve rapid economic growth and development. Policymakers in these countries should focus on policies that promote education and skills development, as well as policies that attract investment and create jobs.
* Provide assistance to the countries in Cluster 3. These countries are typically underdeveloped and may need assistance in improving their infrastructure, healthcare, and education systems. Policymakers in developed countries should consider providing financial and technical assistance to these countries.
* Monitor the economic development of the countries in Cluster 1. These countries are typically developed countries, but they are also at risk of economic decline if they do not invest in innovation and productivity. Policymakers in these countries should focus on policies that promote long-term economic growth.
"""

