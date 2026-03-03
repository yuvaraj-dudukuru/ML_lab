import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_and_prepare_data():
    """Loads the Wine dataset and splits into scaled training/testing sets."""
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(wine.data, wine.target, test_size=0.3, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, wine.target_names

def run_performance_analysis(X_train, X_test, y_train, y_test):
    """Runs multiple classification models and returns their metrics."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN (K=5)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    results = []
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        })
        
    return pd.DataFrame(results)

def visualize_comparison(df_results):
    """Generates a bar chart comparing the performance of different models."""
    df_melted = df_results.melt(id_vars="Model", var_name="Metric", value_name="Value")
    
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    
    barplot = sns.barplot(x="Model", y="Value", hue="Metric", data=df_melted, palette="viridis")
    
    plt.title('Performance Analysis: Classification Models Comparison', fontsize=16)
    plt.ylim(0.8, 1.05)  # Zoom in to see differences if performance is high
    plt.ylabel('Score')
    plt.xlabel('Algorithm')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add values on top of bars
    for p in barplot.patches:
        if p.get_height() > 0:
            barplot.annotate(format(p.get_height(), '.2f'), 
                           (p.get_x() + p.get_width() / 2., p.get_height()), 
                           ha = 'center', va = 'center', 
                           xytext = (0, 9), 
                           textcoords = 'offset points',
                           fontsize=9)
            
    plt.tight_layout()
    plt.show()

def main():
    print("--- Experiment 10: Performance Analysis Mini-Project ---")
    print("Goal: Compare multiple classifiers on the Wine Dataset.\n")
    
    # 1. Prepare Data
    X_train, X_test, y_train, y_test, target_names = load_prepare_data()
    print(f"Data prepared. Classes: {list(target_names)}\n")
    
    # 2. Run Analysis
    df_results = run_performance_analysis(X_train, X_test, y_train, y_test)
    
    # 3. Print Results Table
    print("Model Performance Summary:")
    print(df_results.to_string(index=False))
    
    # 4. Identification of Best Model
    best_model = df_results.loc[df_results['F1-Score'].idxmax()]
    print(f"\n🚀 Best performing model based on F1-Score: {best_model['Model']} ({best_model['F1-Score']:.4f})")
    
    # 5. Visual Comparison
    visualize_comparison(df_results)

if __name__ == "__main__":
    main()
