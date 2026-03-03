import sys
import os

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_02_libraries.core import LibraryDemonstrator
from src.utils.logger import setup_logger

logger = setup_logger("Exp_02_Main")

def run_experiment():
    """Main execution entry point for Experiment 02."""
    try:
        logger.info("Starting Experiment 02: Python Basic Libraries Study")
        
        # Sample dataset (Scientific readings)
        readings = [12.5, 14.2, 12.5, 18.9, 21.4, 15.6, 12.5]
        
        demonstrator = LibraryDemonstrator(readings)
        report = demonstrator.get_analysis_report()
        
        print(f"\n {' SCIENTIFIC DATA ANALYSIS REPORT ':=^50}")
        print(f"{'METRIC':<25} | {'VALUE':<15}")
        print("-" * 50)
        
        for category, measures in report.items():
            print(f"--- {category.upper()} ---")
            for name, val in measures.items():
                print(f"{name:<25} | {val:.4f}")
        print("=" * 50)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
