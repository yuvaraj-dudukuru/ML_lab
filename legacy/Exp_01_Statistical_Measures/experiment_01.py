import numpy as np
from scipy import stats as sp_stats

def compute_statistical_measures(data):
    """
    Computes central tendency and dispersion measures for a given dataset.
    Returns a dictionary of results for clean data handling.
    """
    # Convert input to a numpy array for optimized calculations
    arr = np.array(data)
    
    # --- Central Tendency ---
    # Mean: Sum of elements / count
    mean_val = np.mean(arr)
    
    # Median: Middle value of sorted data
    median_val = np.median(arr)
    
    # Mode: Most frequent value (Using scipy as numpy doesn't have a direct mode)
    mode_res = sp_stats.mode(arr, keepdims=True)
    mode_val = mode_res.mode[0] if mode_res.count[0] > 1 else "No unique mode"

    # --- Measures of Dispersion ---
    # Variance: Average of squared deviations from the mean
    # ddof=1 ensures we calculate 'Sample Variance' (standard in ML/Stats)
    variance_val = np.var(arr, ddof=1)
    
    # Standard Deviation: Square root of variance
    std_dev_val = np.std(arr, ddof=1)

    return {
        "Mean": mean_val,
        "Median": median_val,
        "Mode": mode_val,
        "Variance": variance_val,
        "Standard Deviation": std_dev_val
    }

if __name__ == "__main__":
    try:
        # Avoid using eval() in professional code as it is a security risk.
        # Use a list comprehension or json.loads for safer input parsing.
        user_input = input("Enter numerical values separated by spaces: ")
        raw_data = [float(x) for x in user_input.split()]

        if not raw_data:
            raise ValueError("Dataset cannot be empty.")

        results = compute_statistical_measures(raw_data)

        print(f"\n{' Component ':=^30}")
        for measure, value in results.items():
            if isinstance(value, float):
                print(f"{measure:20}: {value:.4f}")
            else:
                print(f"{measure:20}: {value}")
        print(f"{'':=^30}")

    except ValueError as e:
        print(f"Input Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")