# Unsupervised Machine Learning: Building and Evaluating Models from Beginning to End
Find this app [here!](https://mlunsupervised-jdunn.streamlit.app/)

## Overview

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

#### Hyperparameters

#### Metrics and Visualizations

### K-Means Clustering

#### Hyperparameters

#### Metrics and Visualizations

### Hierarchical Clustering

#### Hyperparameters

#### Metrics and Visualizations

## References

## Working Through App with Examples (Video)
