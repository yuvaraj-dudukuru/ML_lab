import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_07_knn.core import KNNModel
from src.utils.data_loader import load_classification_data
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger("Exp_07_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 07: K-Nearest Neighbors (KNN)")
        
        # 1. Load Data
        X, y, target_names = load_classification_data("cancer")
        
        # 2. Elbow Analysis
        knn_wrapper = KNNModel()
        error_rates = knn_wrapper.analyze_elbow(X, y)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 40), error_rates, color='blue', linestyle='--', marker='o', markerfacecolor='red')
        plt.title('Error Rate vs. K Value (Elbow Method)')
        plt.xlabel('K')
        plt.ylabel('Error Rate')
        save_plot("exp_07_elbow_plot.png", folder="output/exp_07")
        plt.show()
        
        # 3. Final Model (using an optimal K, e.g., 15)
        optimal_k = 15
        logger.info(f"Training final model with optimal K={optimal_k}")
        final_knn = KNNModel(n_neighbors=optimal_k)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        final_knn.fit(X_train, y_train)
        y_pred = final_knn.predict(X_test)
        
        # 4. Evaluation
        from sklearn.metrics import accuracy_score, classification_report
        print(f"\n {' KNN PERFORMANCE (K={optimal_k}) ':=^50}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("-" * 50)
        print(classification_report(y_test, y_pred, target_names=target_names))
        print("=" * 50)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
