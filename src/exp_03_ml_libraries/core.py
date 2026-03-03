import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from typing import Tuple, Dict, Any

from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger(__name__)

class MLPipeline:
    """
    A professional ML pipeline demonstrator using Pandas, Matplotlib, and Scikit-Learn.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        logger.info(f"MLPipeline initialized with DataFrame of shape {df.shape}")

    def exploratory_analysis(self) -> None:
        """Performs EDA and visualizes the dataset."""
        logger.info("Starting Exploratory Data Analysis (EDA)")
        set_style()
        
        plt.figure(figsize=(15, 6))
        
        # Plot 1: Distribution
        plt.subplot(1, 2, 1)
        sns.histplot(self.df['Salary'], bins=15, kde=True, color='royalblue')
        plt.title('Salary Distribution')
        
        # Plot 2: Scatter plot
        plt.subplot(1, 2, 2)
        sns.scatterplot(x='YearsExperience', y='Salary', data=self.df, color='darkorange', s=60)
        plt.title('Experience vs Salary Trend')
        
        plt.tight_layout()
        save_plot("exp_03_eda_visuals.png", folder="output/exp_03")
        plt.show()

    def train_model(self, test_size: float = 0.2) -> Dict[str, Any]:
        """Trains a linear regression model and evaluates performance."""
        logger.info(f"Training Linear Regression model (test_size={test_size})")
        
        X = self.df[['YearsExperience']]
        y = self.df['Salary']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Evaluation visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(X_test, y_test, color='gray', label='Actual Test Data')
        plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
        plt.title('Model Prediction: Experience vs Salary')
        plt.xlabel('Experience (Years)')
        plt.ylabel('Salary ($)')
        plt.legend()
        plt.grid(True)
        
        save_plot("exp_03_model_fit.png", folder="output/exp_03")
        plt.show()
        
        return {
            "Coefficients": model.coef_[0],
            "Intercept": model.intercept_,
            "Score (R2)": model.score(X_test, y_test)
        }
