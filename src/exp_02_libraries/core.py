import math
import numpy as np
import statistics as std_lib
from scipy import stats as sp_stats
from typing import Dict, Any, List, Union

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class LibraryDemonstrator:
    """
    Demonstrates the usage of standard Python libraries (math, statistics, numpy, scipy)
    for scientific data analysis.
    """
    
    def __init__(self, data: Union[List[float], np.ndarray]):
        self.data = np.array(data, dtype=float)
        if self.data.size == 0:
            logger.error("Initialization failed: dataset is empty.")
            raise ValueError("Dataset cannot be empty.")
        logger.info(f"LibraryDemonstrator initialized with {self.data.size} data points.")

    def get_analysis_report(self) -> Dict[str, Dict[str, Any]]:
        """
        Generates a structured report using different libraries for comparison.
        """
        logger.info("Generating scientific analysis report.")
        
        # 1. Standard Statistics (statistics lib)
        mean_val = std_lib.mean(self.data)
        
        # 2. Vectorized Operations (numpy)
        variance = np.var(self.data, ddof=1)
        
        # 3. Scalar Functions (math)
        std_dev = math.sqrt(variance)
        
        # 4. Advanced Stats (scipy)
        scipy_descr = sp_stats.describe(self.data, ddof=1)
        mode_res = sp_stats.mode(self.data, keepdims=True)

        report = {
            "Central Tendency": {
                "Mean (Stats)": mean_val,
                "Median (NumPy)": np.median(self.data),
                "Mode (SciPy)": float(mode_res.mode[0]),
                "Mode Count": int(mode_res.count[0])
            },
            "Dispersion": {
                "Variance (NumPy)": variance,
                "Std Deviation (Math)": std_dev,
                "Range (NumPy)": np.ptp(self.data),
                "Skewness (SciPy)": scipy_descr.skewness
            }
        }
        
        logger.info("Report generation complete.")
        return report
