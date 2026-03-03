import sys
import os

# Add the project root to sys.path to allow imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_01_stats.core import StatsCalculator
from src.utils.data_loader import generate_sample_stats_data
from src.utils.plotting import set_style, save_plot
from src.utils.logger import setup_logger
import matplotlib.pyplot as plt
import seaborn as sns

logger = setup_logger("Exp_01_Main")

def run_experiment():
    """Execution entry point for Experiment 01."""
    try:
        # 1. Setup
        set_style()
        logger.info("Starting Experiment 01: Statistical Measures")
        
        # 2. Data Loading
        data = generate_sample_stats_data(size=100)
        
        # 3. Calculation
        results = StatsCalculator.calculate(data)
        
        # 4. Display Results
        print(f"\n{' Experiment 01: Statistical Measures ':=^50}")
        for measure, value in results.items():
            if isinstance(value, float):
                print(f"{measure:25}: {value:.4f}")
            else:
                print(f"{measure:25}: {value}")
        print("="*50)
        
        # 5. Visualization
        plt.figure(figsize=(10, 6))
        sns.histplot(data, kde=True, color='teal')
        
        # Add indicators for Mean and Median
        plt.axvline(results['Mean'], color='red', linestyle='--', label=f"Mean: {results['Mean']:.2f}")
        plt.axvline(results['Median'], color='gold', linestyle='-', label=f"Median: {results['Median']:.2f}")
        
        plt.title("Distribution of Sample Data with Statistical Markers")
        plt.xlabel("Value")
        plt.ylabel("Frequency")
        plt.legend()
        
        save_plot("exp_01_stats_distribution.png", folder="output/exp_01")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
