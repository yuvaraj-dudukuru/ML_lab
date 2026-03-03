import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_10_performance.core import PerformanceAnalyzer
from src.utils.data_loader import load_classification_data
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger("Exp_10_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 10: Performance Analysis Mini-Project")
        
        # 1. Load Data
        X, y, target_names = load_classification_data("wine")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 2. Analyze
        analyzer = PerformanceAnalyzer()
        results_df = analyzer.compare_models(X_train_scaled, X_test_scaled, y_train, y_test)
        
        # 3. Print Results
        print(f"\n {' CLASSIFICATION PERFORMANCE COMPARISON ':=^60}")
        print(results_df.to_string(index=False))
        print("=" * 60)
        
        # 4. Visualization
        df_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        plt.figure(figsize=(14, 8))
        sns.barplot(x="Model", y="Score", hue="Metric", data=df_melted, palette="magma")
        plt.title("Comparative Performance Analysis of Classifiers")
        plt.ylim(0.85, 1.05)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        save_plot("exp_10_model_comparison.png", folder="output/exp_10")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
