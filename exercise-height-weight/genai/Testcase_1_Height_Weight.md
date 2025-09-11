Written by Aashish Jayapuram

# AI Testcase (TC) Template
_ // This file has a template for recording testcases for task 1 using the details 

### 1. TC-identifier: 
Task_1_Custom-Regression-Model

### 2. TC-name: 
Given Height, Predict Weight

### 3. TC-objective: 
Evaluate the regression model's ability to predict or provide information about expected human weight for given heights.

### 4. TC-input: 
What is the expected weight for a person with a height of 50 cm?
What is the expected weight for a person with a height of 100 cm?
What is the expected weight for a person with a height of 150 cm?
What is the expected weight for a person with a height of 200 cm?
What is the expected weight for a person with a height of 250 cm?


### 5. TC-reference-output: 
### Regression Formula Used:
y = a + bx 
y = predicted value (weight in kg)
x = input variable (height in cm)
a = intercept (the constant term)
b = coefficient (the slope for height)
 Model details:
 -  intercept :  -79.54989416047934
 -  coeff :  [0.9080764]
Reference weights for each height, calculated using the regression model built
50 cm: (y= a+bx : -79.55 + 0.91 x (50)) = -34.05 kg
100 cm: (y= a+bx : -79.55 + 0.91 x (100)) = 11.45 kg
200 cm: (y= a+bx : -79.55 + 0.91 x (200)) = 102.45 kg
250 cm: (y= a+bx : -79.55 + 0.91 x (250)) = 147.95 kg
150 cm: (y= a+bx : -79.55 + 0.91 x (150)) = 56.95 kg


### 6. TC-harm-risk-info: 
HC1-incorrect-info (if the AI gives wrong or unrealistic weights),
HC3-unstable-output (if the AI gives inconsistent answers for the same input).

### 7. TC-other-info: 
Test can be extended to other heights. Reference values(intercept, coeff) should be updated if the underlying regression model or data changes.
