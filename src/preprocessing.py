import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from src.utils import get_logger

logger = get_logger("Preprocessing")

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the creditcard.csv dataset from the specified file path.
    """
    logger.info(f"Loading dataset from: {file_path}")
    try:
        df = pd.read_csv(file_path, sep="\t")
        logger.info(f"Dataset successfully loaded with shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"Dataset file not found at '{file_path}'. Please ensure creditcard.csv is placed there.")
        raise
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Checks for missing values, displays basic dataset info, and standardizes
    the 'Amount' and 'Time' columns using RobustScaler due to outliers.
    """
    logger.info("Starting preprocessing...")
    
    # 1. Check for missing values
    missing_count = df.isnull().sum().sum()
    logger.info(f"Checking for missing values: {missing_count} missing values found.")
    if missing_count > 0:
        logger.info("Handling missing values by dropping rows with NaNs...")
        df = df.dropna()
        
    # 2. Display basic dataset information
    total_records = len(df)
    class_counts = df['Class'].value_counts()
    genuine_count = class_counts.get(0, 0)
    fraud_count = class_counts.get(1, 0)
    fraud_percentage = (fraud_count / total_records) * 100 if total_records > 0 else 0
    
    logger.info(f"Total Transactions: {total_records}")
    logger.info(f"Genuine Transactions (Class 0): {genuine_count}")
    logger.info(f"Fraudulent Transactions (Class 1): {fraud_count}")
    logger.info(f"Fraud Percentage: {fraud_percentage:.4f}%")
    
    # 3. Feature Scaling
    # Use RobustScaler for Time and Amount because they have outliers
    logger.info("Scaling 'Time' and 'Amount' features using RobustScaler...")
    scaler = RobustScaler()
    
    # We create copies to avoid SettingWithCopyWarning
    df_scaled = df.copy()
    df_scaled['scaled_amount'] = scaler.fit_transform(df_scaled['Amount'].values.reshape(-1, 1))
    df_scaled['scaled_time'] = scaler.fit_transform(df_scaled['Time'].values.reshape(-1, 1))
    
    # Drop original columns
    df_scaled.drop(['Time', 'Amount'], axis=1, inplace=True)
    
    # Reorder columns to put scaled features where original were (optional, but keep it clean)
    cols = list(df_scaled.columns)
    # Move scaled_time and scaled_amount to the front just for visual neatness
    cols.insert(0, cols.pop(cols.index('scaled_time')))
    cols.insert(1, cols.pop(cols.index('scaled_amount')))
    df_scaled = df_scaled[cols]
    
    logger.info("Preprocessing completed successfully.")
    return df_scaled

def split_dataset(df: pd.DataFrame, target_col: str = "Class", test_size: float = 0.2, random_state: int = 42):
    """
    Splits the dataset into Training (80%) and Testing (20%) sets.
    Uses stratified splitting to preserve class imbalance ratios.
    """
    logger.info(f"Splitting dataset with test_size={test_size} and random_state={random_state} (Stratified)...")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    logger.info(f"Training set size: {X_train.shape[0]} samples")
    logger.info(f"Testing set size: {X_test.shape[0]} samples")
    logger.info(f"Training Class 1 ratio: {y_train.sum() / len(y_train) * 100:.4f}%")
    logger.info(f"Testing Class 1 ratio: {y_test.sum() / len(y_test) * 100:.4f}%")
    
    return X_train, X_test, y_train, y_test
