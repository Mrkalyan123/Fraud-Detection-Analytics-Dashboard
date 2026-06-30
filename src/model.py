import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from src.utils import get_logger

logger = get_logger("Model")

def train_model(X_train, y_train, random_state: int = 42) -> RandomForestClassifier:
    """
    Trains a Random Forest Classifier on the provided training set.
    Uses class_weight='balanced' to handle the highly imbalanced target.
    Utilizes n_jobs=-1 to parallelize training across all CPU cores.
    """
    logger.info("Initializing Random Forest Classifier...")
    # Using 100 estimators and max_depth=15 to balance training speed and model capacity.
    # class_weight='balanced' adjusts weights inversely proportional to class frequencies.
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight='balanced',
        random_state=random_state,
        n_jobs=-1,
        verbose=0
    )
    
    logger.info("Training model (this might take a few moments)...")
    rf.fit(X_train, y_train)
    logger.info("Model training completed successfully.")
    
    return rf

def save_model(model, file_path: str):
    """
    Saves the trained model to the specified path using joblib.
    """
    logger.info(f"Saving model to: {file_path}")
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump(model, file_path)
        logger.info("Model saved successfully.")
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")
        raise

def load_model(file_path: str) -> RandomForestClassifier:
    """
    Loads a saved model from the specified path using joblib.
    """
    logger.info(f"Loading model from: {file_path}")
    try:
        model = joblib.load(file_path)
        logger.info("Model loaded successfully.")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def predict_transactions(model, X) -> tuple:
    """
    Predicts transaction classes and calculates fraud probabilities.
    Returns:
        y_pred: Predicted classes (0 = Genuine, 1 = Fraud)
        y_prob: Predicted fraud probabilities (float between 0 and 1)
    """
    logger.info("Performing transaction predictions...")
    y_pred = model.predict(X)
    
    # Probability of class 1 (Fraudulent)
    y_prob = model.predict_proba(X)[:, 1]
    
    logger.info("Inference completed.")
    return y_pred, y_prob
