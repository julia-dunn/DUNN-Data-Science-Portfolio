# Unsupervised Machine Learning: Building and Evaluating Models from Beginning to End
Find this app [here!](https://mlunsupervised-jdunn.streamlit.app/)

## Overview
This app takes the user through the entire process of tidying a dataset, basic exploratory analysis, and three unsupervised machine learning models. First, the user uploads a dataset or selects one of the two provided options (Mall Customers, Titanic). Then, they clean our null values and encode categorical data if necessary. The three tabs instruct the user on what is necessary for a given model, what may indicate over- or under- fitting, and how to optimize the model. This app uses a combination of statistical metrics and visualizations to create a full picture of what each model is doing, how it performs, and what might improve the model. The options include Principal Component Analysis, K-Means Clustering, and Hierarchical Clustering. The app is sequential, you must complete each model before moving on to the next tab. This builds intuition as to how machine learning models are connected to one another. 

## How to Run Locally
First, ensure that the file structure is correct such that the example datasets can be accessed. Your local file structure should remain as follows:
```
MLUnsupervisedAppApp
├──main.py
├──Mall_Customers.csv
├──titanic_data copy.csv
├──requirements.txt
```
Once your files are correctly organized, ensure you have the appropriate notebooks and lirbaries installed. These are described in requirements.txt, but I will repeat them here. 
```
streamlit==1.63.0
pandas==2.2.2
numpy==1.26.4
matplotlib==3.9.2
seaborn==0.13.2
scikit-learn==1.9.1
scipy==1.13.1
```
To install:
```
!pip install streamlit
!pip install pandas
!pip install numpy
!pip install matplotlib
seaborn
!pip install scikit-learn
!pip install scipy
```
To import (already at the top of main.py script):
```
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
```
Once the requirements are installed and imported, the user may then create an integrated terminal inside of the MLStreamlitApp folder and simply run the command:
```
streamlit run main.py
```
## Models and Their Hyperparameters

### Principal Component Analysis
Principal component analysis compresses data into fewer dimensions. This is useful for a variety of applications, but most notably K-means or Hierarchical clustering. The goal is to identify a structure, reduce noise, or uncover a hidden pattern. 

#### Hyperparameters
- Included features (which of the columns in the dataset are included in the training data)
- Scaling
- Number of Principal Components

#### Metrics and Visualizations
![PCA_projection](reference_photos/PCA_projection_income.png)
![PCA_loading_example](reference_photos/PCA_loading_example.png)
![PCA_variance_explained](reference_photos/PCA_variance_explained.png)

### K-Means Clustering
In K-Means clustering, a distance metric is used to create clusters around k centroids. You can then classify the data into k groups based on the clusters, using domain knowledge to infer what the clusters might mean. This allows you to discover hidden or latent structures in unlabeled data.

#### Hyperparameters
- Scaling
- Number of Clusters (k)

#### Metrics and Visualizations
![kmeans_elbow_sil](reference_photos/kmeans_elbow_sil.png)
![kmeans_clusters](reference_photos/kmeans_clusters.png)

### Hierarchical Clustering
Hierarchical clustering uncovers multi-leveled structure in unlabeled data. Unlike K-Means, we can consider many different sized/many numbers of clusters with one model. By working from the ground up, you start with individual observations and build the model up to large generalizations and a small number of groups.

#### Hyperparameters
- Linkage method
- Number of clusters for AgglomerativeClustering
- 
#### Metrics and Visualizations
![hierarchical_clusers](reference_photos/hierarchical_clusters.png)
![hierarchical_sil](reference_photos/hierarchical_sil.png)

## References
- https://stats.stackexchange.com/questions/195446/choosing-the-right-linkage-method-for-hierarchical-clustering
- https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state
- https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_data
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- https://pandas.pydata.org/docs/reference/api/pandas.api.types.is_numeric_dtype.html

## Working Through App with Examples (Video)
