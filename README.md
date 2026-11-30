# Physicochemical Properties of Wine Analysis

This project implements regression techniques on a dataset housing the physicochemical properties of a subclass of wines to enhance production decisions. ML optimization models extrapolate the physicochemical composition of an ideal product.

# Motivation

Ever been overwhelmed in the wine aisle and wondered if statistical learning can inform your decision making? Ever wanted to understand the chemical differences between wine types and how it affects perceived quality? This report attempts to answer unique questions in oenology and show that data-driven methods can be effectively applied to procure insights into wine production, classification, and quality assurance. 

# Data

This analysis uses the "Wine Quality" dataset donated to the UC Irvine Machine Learning Repository by Cortez et al. in 2009. The data is composed of two csv files, one for red wines and the other for white wines. 

Link to data: https://archive.ics.uci.edu/dataset/186/wine+quality

# Key Features

- Classification and Regression Trees identify the strongest predictor(s) of perceived wine quality.
- LDA, QDA and KNN application indicates that chemical composition aline is sufficient to distinguish between red and white wine types.
- PCA identifies which relationships between chemical properties are most associated with higher quality wines, typically presenting as flavor profile balances.
- A gradient boosted tree model simulates chemical profiles likely to receive a high quality score.

# Insights

Alcohol content emerges as the strongest predictor of perceived quality. LDA achieved perfect classification accuracy when tasked with distinguishing red from white wines, suggesting that wines are highly chemically separable along this feature. PCA suggests that chemical properties manifesting as flavor profile balances, such as acidity vs. preservation, can strongly correlate with perceived quality. The gradient boosted tree model was unable to produce a physicochemical profile associated with a perfect quality score, revealing that perceived quality may be most strongly influenced by non-chemical traits such as terroir or aging.

