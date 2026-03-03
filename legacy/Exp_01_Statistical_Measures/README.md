# Experiment 01: Statistical Measures

## 🎯 Aim

To write a Python program to compute Central Tendency Measures (Mean, Median, Mode) and Measures of Dispersion (Variance, Standard Deviation).

## 💡 Theory

### Central Tendency

Central tendency refers to a single value that attempts to describe a set of data by identifying the central position within that set of data.

1. **Mean (Arithmetic Average)**: The sum of all values divided by the total number of values.
   $$\mu = \frac{\sum x_i}{N}$$
2. **Median**: The middle value in a data set when it is ordered from least to greatest.
3. **Mode**: The value that appears most frequently in a data set.

### Measures of Dispersion

Dispersion measures how spread out the data is.

1. **Variance ($\sigma^2$)**: The average of the squared differences from the Mean.
   $$\sigma^2 = \frac{\sum (x_i - \mu)^2}{N}$$
2. **Standard Deviation ($\sigma$)**: The square root of the variance. It represents the average distance of each data point from the mean.
   $$\sigma = \sqrt{\sigma^2}$$

## 📊 Dataset

The experiment uses a synthetic dataset of test scores or any numerical array to demonstrate the calculations.

## 📝 Implementation Details

- **Modularity**: Logic is wrapped in functions for reusability.
- **Visualization**: Uses `matplotlib` and `seaborn` to visualize the distribution and indicate statistical measures.
- **Robustness**: Handles cases with no mode or empty data.

## 📈 Expected Output

The program will print the calculated values and display a histogram showing the data distribution with vertical lines for Mean, Median, and Mode.
