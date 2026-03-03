import math
import numpy as np
import statistics as std_lib
from scipy import stats as sp_stats

class DataAnalyzer:
    """
    A professional-grade analyzer that utilizes the Python scientific stack 
    to extract insights from numerical datasets.
    """
    def __init__(self, data):
        # Using NumPy for the internal data structure (Standard in ML)
        self.data = np.array(data, dtype=float)
        if self.data.size == 0:
            raise ValueError("Dataset cannot be empty.")

    def get_summary(self):
        """Generates a comprehensive report using multiple libraries."""
        
        # 1. Statistics (Best for quick, readable scalar results)
        mean_val = std_lib.mean(self.data)
        
        # 2. NumPy (Best for performance and vectorized operations)
        # We use ddof=1 for Sample Variance (the engineering standard)
        variance = np.var(self.data, ddof=1)
        
        # 3. Math (Best for low-level scalar math constants/functions)
        # Using math.sqrt on the numpy-calculated variance
        std_dev = math.sqrt(variance) 
        
        # 4. SciPy (Best for advanced scientific/statistical distributions)
        # SciPy handles mode better than base Python or NumPy for large arrays
        scipy_descr = sp_stats.describe(self.data, ddof=1)
        mode_res = sp_stats.mode(self.data, keepdims=True)

        return {
            "central_tendency": {
                "mean": mean_val,
                "median": np.median(self.data),
                "mode": float(mode_res.mode[0]),
                "mode_count": int(mode_res.count[0])
            },
            "dispersion": {
                "variance": variance,
                "std_dev": std_dev,
                "range": np.ptp(self.data), # 'Peak-to-peak' (Max - Min)
                "skewness": scipy_descr.skewness
            }
        }

    def display_report(self):
        report = self.get_summary()
        
        print(f" {'SCIENTIFIC DATA ANALYSIS REPORT ':=^45}")
        print(f"{'METRIC':<20} | {'VALUE':<15}")
        print("-" * 45)
        
        # Flattening the nested dict for display
        for category, measures in report.items():
            print(f"--- {category.replace('_', ' ').upper()} ---")
            for name, val in measures.items():
                print(f"{name.capitalize():<20} | {val:.4f}")
        print("=" * 45)

# --- Execution ---
if __name__ == "__main__":
    # Sample input representing, for example, sensor readings
    readings = [12.5, 14.2, 12.5, 18.9, 21.4, 15.6, 12.5]
    
    try:
        analyzer = DataAnalyzer(readings)
        analyzer.display_report()
    except Exception as e:
        print(f"Analysis failed: {e}")