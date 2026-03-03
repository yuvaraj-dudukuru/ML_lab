import numpy as np
from scipy import stats as sp_stats
from typing import Dict, Union, Any, List
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class StatsCalculator:
    """
    A professional-grade calculator for central tendency and dispersion measures.
    Supports basic numerical arrays and handles edge cases like empty data or no mode.
    """
    
    @staticmethod
    def calculate(data: Union[List[float], np.ndarray]) -> Dict[str, Any]:
        """
        Computes all statistical measures for a given dataset.
        
        Args:
            data: A list or numpy array of numerical values.
            
        Returns:
            Dict[str, Any]: A dictionary containing Mean, Median, Mode, Variance, and Std Dev.
            
        Raises:
            ValueError: If the dataset is empty.
        """
        arr = np.array(data, dtype=float)
        if arr.size == 0:
            logger.error("Empty dataset provided.")
            raise ValueError("Dataset cannot be empty.")
            
        logger.info(f"Calculating statistics for dataset of size {arr.size}")
        
        # Central Tendency
        mean_val = np.mean(arr)
        median_val = np.median(arr)
        
        mode_res = sp_stats.mode(arr, keepdims=True)
        mode_val = float(mode_res.mode[0]) if mode_res.count[0] > 1 else "No unique mode"
        
        # Dispersion (Sample statistics using ddof=1)
        variance_val = np.var(arr, ddof=1)
        std_dev_val = np.std(arr, ddof=1)
        
        results = {
            "Mean": mean_val,
            "Median": median_val,
            "Mode": mode_val,
            "Variance": variance_val,
            "Standard Deviation": std_dev_val
        }
        
        logger.info("Statistics calculation complete.")
        return results
