"""Data loading, quality assessment, and cleaning for Online Retail datasets.

Supports loading raw Excel/CSV/JSON files, optional conversion to CSV for faster
subsequent reads, data quality profiling, UK-focused cleaning, and basic time
feature extraction.

CLI Usage:
    # 1. First run: load raw Excel, export raw CSV cache, assess quality, and clean
    python src/customer_segmentation/cluster_libs/processor.py \
        --input "data/raw/Online Retail.xlsx" \
        --file-type excel \
        --out-csv "data/raw/online_retail.csv" \
        --output-dir "data/processed"

    # 2. Subsequent runs: read directly from cached CSV (skip quality report)
    python src/customer_segmentation/cluster_libs/processor.py \
        --input "data/raw/online_retail.csv" \
        --file-type csv \
        --output-dir "data/processed" \
        --skip-report

Python Usage:
    >>> from processor import CustomerDataProcess
    >>> processor = CustomerDataProcess()
    >>> processor.load_raw_data("data/raw/online_retail.csv", file_type="csv")
    >>> df_uk = processor.clean_data()
"""

import logging
import warnings
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Tạo thư mục logs/ trước để không lỗi FileNotFoundError
Path("logs").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/preprocessing.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


class CustomerDataProcess:
    """
    A class for loading, converting, cleaning, and saving retail transaction data.
    """

    def __init__(self, data_path: str | None = None) -> None:
        self.data_path = data_path
        self.raw_data: pd.DataFrame | None = None
        self.df_uk: pd.DataFrame | None = None
        self.data_quality_report: dict = {}

    def load_raw_data(self, file_path: str | None = None, file_type: str = "csv") -> pd.DataFrame:
        """Load raw customer transaction data (csv / excel / json)."""
        path = Path(file_path or self.data_path or "")
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        ft = file_type.lower()
        if ft == "csv":
            dtype = {
                "InvoiceNo": "object",
                "StockCode": "object",
                "Description": "object",
                "Quantity": "int64",
                "UnitPrice": "float64",
                "CustomerID": "float64",
                "Country": "object",
            }
            self.raw_data = pd.read_csv(
                path,
                encoding = "ISO-8859-1",
                parse_dates = ["InvoiceDate"],
                dtype = dtype,
            )
        elif ft in ("excel", "xlsx"):
            self.raw_data = pd.read_excel(path)
        elif ft == "json":
            self.raw_data = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported file_type: {file_type}")

        # Convert CustomerID: preserve NaN as NaN (not "nan" string)
        if "CustomerID" in self.raw_data.columns:
            self.raw_data["CustomerID"] = self.raw_data["CustomerID"].apply(
                lambda x: str(int(x)).zfill(6) if pd.notna(x) else np.nan
            )

        logger.info("Dataset loaded: shape=%s (%s records)", self.raw_data.shape, f"{len(self.raw_data):,}")
        return self.raw_data

    def convert_to_csv(self, output_path: str) -> str:
        """Export loaded raw_data to CSV."""
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_raw_data() first.")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.raw_data.to_csv(out, index=False)
        logger.info("Saved CSV to %s", out)
        return str(out)
    
    def perform_data_quality_assessment(self):
        """Assess data quality and identify issues"""
        if self.raw_data is None:
            logging.error("No data loaded for quality assessment")
            return None
        
        logging.info("Performing data quality assessment...")

        # Basic data info
        self.data_quality_report['total_records'] = len(self.raw_data)
        self.data_quality_report['total_columns'] = len(self.raw_data.columns)
        self.data_quality_report['memory_usage'] = self.raw_data.memory_usage(deep=True).sum()

        # Missing values analysis
        missing_analysis = {}
        for column in self.raw_data.columns:
            missing_count = self.raw_data[column].isnull().sum()
            missing_percentage = (missing_count / len(self.raw_data)) * 100
            missing_analysis[column] = {
                'missing_count': missing_count,
                'missing_percentage': round(missing_percentage, 2)
            }
        
        self.data_quality_report['missing_values'] = missing_analysis

        # Duplicate records
        duplicates = self.raw_data.duplicated().sum()
        self.data_quality_report['duplicate_records'] = duplicates
        self.data_quality_report['duplicate_percentage'] = round((duplicates / len(self.raw_data)) * 100, 2)
        
        # Data type analysis
        data_types = {}
        for column in self.raw_data.columns:
            data_types[column] = str(self.raw_data[column].dtype)
        
        self.data_quality_report['data_types'] = data_types
        
        # Outlier detection for numeric columns
        numeric_columns = self.raw_data.select_dtypes(include=[np.number]).columns
        outlier_analysis = {}
        
        for column in numeric_columns:
            Q1 = self.raw_data[column].quantile(0.25)
            Q3 = self.raw_data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.raw_data[(self.raw_data[column] < lower_bound) | 
                                   (self.raw_data[column] > upper_bound)]
            
            outlier_analysis[column] = {
                'outlier_count': len(outliers),
                'outlier_percentage': round((len(outliers) / len(self.raw_data)) * 100, 2),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
        
        self.data_quality_report['outliers'] = outlier_analysis
        logging.info("Data quality assessment completed")
        return self.data_quality_report
    
    def clean_data(self) -> pd.DataFrame:
        """
        Clean the dataset by removing invalid records and focusing on UK customers.
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_raw_data() first.")

        logger.info("Starting data cleaning process...")
        df = self.raw_data.copy()

        # Add TotalPrice column
        df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

        # Remove cancelled invoices (InvoiceNo starts with 'C')
        df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

        # Focus on UK customers only
        self.df_uk = df[df["Country"] == "United Kingdom"].copy()

        # Drop records with missing CustomerID
        self.df_uk = self.df_uk.dropna(subset=["CustomerID"])

        # Remove records with invalid quantity or price
        self.df_uk = self.df_uk[
            (self.df_uk["Quantity"] > 0) & (self.df_uk["UnitPrice"] > 0)
        ]

        logger.info("Cleaned UK data: shape=%s", self.df_uk.shape)
        return self.df_uk
    
    def create_time_features(self) -> None:
        """Create time-based features for analysis."""
        self.df_uk["DayOfWeek"] = self.df_uk["InvoiceDate"].dt.dayofweek
        self.df_uk["HourOfDay"] = self.df_uk["InvoiceDate"].dt.hour

    def save_cleaned_data(self, output_dir: str = "data/processed") -> str:
        """Save cleaned dataset to specified directory."""
        if self.df_uk is None:
            raise ValueError("No cleaned data available. Populate self.df_uk before saving.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "cleaned_uk_data.csv"
        self.df_uk.to_csv(out_file, index=False)
        logger.info("Cleaned data saved: %s", out_file)
        return str(out_file)
    
    def save_processed_data(self, output_path, file_format= "csv"):
        """Save processed data to file"""
        if self.processed_data is None:
            logging.error("No processed data to save")
            return False
        try:
            if file_format.lower() == "csv":
                self.processed_data.to_csv(output_path, index=False)
            elif file_format.lower() == "excel":
                self.processed_data.to_excel(output_path, index=False)
            elif file_format.lower() == "parquet":
                self.processed_data.to_parquet(output_path, index=False)
            
            logging.info(f"Processed data saved to {output_path}")
            return True  
        except Exception as e:
            logging.error(f"Error saving processed data: {str(e)}")
            return False

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load, assess quality, clean, and save Online Retail data."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/Online Retail.xlsx",
        help="Path to raw input file (.xlsx, .csv, or .json).",
    )
    parser.add_argument(
        "--file-type",
        type=str,
        default="excel",
        choices=["csv", "excel", "xlsx", "json"],
        help="Input file type.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Optional path to export raw data as CSV (e.g., data/raw/online_retail.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory to save cleaned_uk_data.csv.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip data quality assessment report.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    processor = CustomerDataProcess()
    data = processor.load_raw_data(args.input, file_type=args.file_type)
    logger.info("Columns: %s", list(data.columns))

    if args.out_csv:
        processor.convert_to_csv(args.out_csv)

    if not args.skip_report:
        report = processor.perform_data_quality_assessment()
        logger.info("Quality report: %s", report)

    processor.clean_data()
    processor.create_time_features()
    processor.save_cleaned_data(args.output_dir)