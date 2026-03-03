import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

def set_style():
    """Sets a professional visual style for all plots."""
    sns.set_theme(style="whitegrid", context="talk", palette="viridis")
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "grid.alpha": 0.3
    })

def save_plot(filename: str, folder: Optional[str] = "plots"):
    """
    Saves the current plot to a specified folder.
    """
    import os
    if not os.path.exists(folder):
        os.makedirs(folder)
    path = os.path.join(folder, filename)
    plt.savefig(path, bbox_inches='tight', dpi=300)
    print(f"Plot saved to {path}")
