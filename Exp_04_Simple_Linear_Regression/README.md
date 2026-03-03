# Experiment 04: Simple Linear Regression

## 🎯 Aim

To implement Simple Linear Regression from scratch to understand the relationship between a single independent variable (feature) and a dependent variable (target).

## 💡 Theory

### 1. Simple Linear Regression Model

Simple Linear Regression assumes a linear relationship between the input variable ($x$) and the output variable ($y$).
$$y = \beta_0 + \beta_1 x + \epsilon$$
Where:

- $y$: Dependent variable (Target)
- $x$: Independent variable (Feature)
- $\beta_1$: Slope (Coefficient)
- $\beta_0$: Intercept
- $\epsilon$: Error term

### 2. Least Squares Method

To find the best-fitting line, we minimize the sum of the squares of the vertical deviations between each data point and the line.

- **Slope ($\beta_1$):**
  $$\beta_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}$$
- **Intercept ($\beta_0$):**
  $$\beta_0 = \bar{y} - \beta_1 \bar{x}$$

### 3. Evaluation Metrics

- **Mean Squared Error (MSE):** The average of the squared differences between predicted and actual values.
- **R-squared ($R^2$):** A statistical measure that represents the proportion of the variance for a dependent variable that's explained by an independent variable.

## 📊 Dataset

We use a small synthetic dataset representing the relationship between "Years of Experience" and "Salary".

## 📝 Implementation Details

- **From Scratch**: The core logic is implemented without using high-level ML libraries like `sklearn`.
- **Visualization**: Plots the data points and the regression line.
- **Evaluation**: Calculates and prints MSE and R2 Score.

## 📈 Expected Output

A scatter plot with the best-fit line and performance metrics printed in the console.
