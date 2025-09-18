# CSCE 580 Project A Information

## Student Details
- **Name:** Aashish Jayapuram  
- **Email:** aashish@email.sc.edu  

## Project Chosen
**Title:** Model Building and Risk Analysis with Health Survey Data  

**Authors:**  
- Sonya Allin (York University, sallin@yorku.ca)  
- Lisa Zhang (University of Toronto, lczhang@cs.toronto.edu)  
- Mustafa Haiderbhai (University of Toronto)  
- Carolyn Quinlan (University of Toronto)  
- Rutwa Engineer (University of Toronto)  
- Michael Pawliuk (University of Toronto)  

## Description
In this sequence of three programming labs, students build and analyze machine learning models to predict the presence of heart disease using the NHANES survey responses. Students build a decision tree, a logistic regression, and a neural network model. More importantly, these labs integrate discussions surrounding model evaluation, group-level fairness analysis, and bias-variance decomposition.

The first lab scaffolds the exploratory data analysis process to develop an intuition of the data distribution and data limitations. Learners then build decision tree classifiers and perform a grid search for hyperparameters. Learners choose a final model and report the test accuracy, but reflect on the limitations of accuracy as a measurement.

The second lab asks learners to implement stochastic gradient descent and train a logistic regression model. Learners analyze the errors made by the model, with consideration for error types and their differences between sensitive subgroups (men vs women). The lab explores the use of different thresholds for men and women to predict heart disease and asks learners to critically consider the safety of this approach.

The final lab begins with a demonstration of bias-variance decomposition using synthetic data. Learners return to using the NHANES data set and empirically explore sources of error. The lab introduces model averaging techniques, then asks learners to discuss the impact of data on sources of error and risk.

## Summary
This project consists of a sequence of three machine learning labs on health data, with embedded discussions related to model evaluation, risk, subgroup analysis, and bias-variance analysis.

## Topics Covered 
- Lab 1: Decision Trees, Model Evaluation, Hyperparameter Tuning
- Lab 2: Logistic Regression, Subgroup Analysis
- Lab 3: Polynomial Regression, Bias-Variance Decomposition, Ensemble Models

## URL / Other Details
- **Project Page** http://modelai.gettysburg.edu/2025/health/  
- **Dataset Used:** `NHANES-heart.csv` (subset of the NHANES dataset)  
- **Software/Packages:** Jupyter Notebook, Python, numpy, sklearn, matplotlib, pandas, graphviz, pydotplus  

## Audience & Difficulty
Upper-level undergraduate students in a machine learning course; moderate difficulty (each lab ~2–3 hours).

