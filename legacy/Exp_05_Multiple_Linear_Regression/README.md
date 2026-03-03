# Experiment 05: Multiple Linear Regression

## 🎯 Aim

To implement Multiple Linear Regression using the Scikit-Learn library to predict house prices based on multiple independent features.

## 💡 Theory

### 1. Multiple Linear Regression Model

Multiple Linear Regression is an extension of simple linear regression used to predict the value of a target variable based on two or more independent variables.
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + ... + \beta_n x_n + \epsilon$$
Where:

- $y$: Predicted House Price
- $x_1, x_2, ..., x_n$: Features (e.g., Square footage, Number of bedrooms, Age of house, etc.)
- $\beta_0$: Intercept
- $\beta_1, ..., \beta_n$: Coefficients for each feature

### 2. Implementation with Scikit-Learn

The `sklearn.linear_model.LinearRegression` class uses the Ordinary Least Squares (OLS) method to fit the model.

- **Key Steps**:
  1. Data Preprocessing (Scaling, Handling Missing Values).
  2. Splitting data into Training and Testing sets.
  3. Fitting the model to the training data.
  4. Evaluating the model using the test data.

## 📊 Dataset

We use the **California Housing Dataset** (available in Scikit-Learn), which contains information about housing in various California districts, including features like median income, house age, and average rooms.

## 📝 Implementation Details

- **Library**: `scikit-learn` for model building and evaluation.
- **Preprocessing**: Feature scaling using `StandardScaler`.
- **Evaluation**: Calculates Mean Squared Error (MSE), Mean Absolute Error (MAE), and R-Squared ($R^2$).
- **Visualization**: A scatter plot comparing "Actual Prices" vs. "Predicted Prices" with an ideal reference line.

## 📈 Expected Output

A set of performance metrics and a visualization showing how well the predicted prices align with the actual values.
