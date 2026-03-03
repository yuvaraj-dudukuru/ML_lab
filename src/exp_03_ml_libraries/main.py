import sys
import os
import pandas as pd
import numpy as np

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_03_ml_libraries.core import MLPipeline
from src.utils.logger import setup_logger

logger = setup_logger("Exp_03_Main")

def generate_data() -> pd.DataFrame:
    """Generates synthetic salary data."""
    np.random.seed(42)
    exp = np.random.normal(5, 2, 60).clip(0, 15)
    salary = 30000 + (exp * 5500) + np.random.normal(0, 3000, 60)
    return pd.DataFrame({'YearsExperience': exp, 'Salary': salary})

def run_experiment():
    """Main execution entry point for Experiment 03."""
    try:
        logger.info("Starting Experiment 03: ML Application Libraries")
        
        df = generate_data()
        pipeline = MLPipeline(df)
        
        # 1. EDA
        pipeline.exploratory_analysis()
        
        # 2. Modeling
        results = pipeline.train_model()
        
        print(f"\n {' MODEL PERFORMANCE SUMMARY ':=^50}")
        for k, v in results.items():
            print(f"{k:20}: {v:.4f}")
        print("=" * 50)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
