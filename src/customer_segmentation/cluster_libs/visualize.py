"""EDA visualizations for customer segmentation."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.customer_segmentation.constants import (
    BLUE as ACCENT_BLUE,
    CLUSTER_COLORS,
    SEQUENTIAL_CMAP as CMAP_SEQ,
)

class DataVisualizer:
    """Visualization methods for EDA in the customer segmentation pipeline."""

    def __init__(self) -> None:
        plt.style.use("seaborn-v0_8-whitegrid")
        sns.set_palette(CLUSTER_COLORS)
    
    
        
        