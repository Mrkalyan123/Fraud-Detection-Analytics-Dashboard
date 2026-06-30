from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
from src.utils import get_logger

logger = get_logger("Evaluation")

def evaluate_model(y_true, y_pred, y_prob) -> dict:
    """
    Evaluates the model predictions against true labels.
    Calculates Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and ROC-AUC.
    Returns:
        metrics_dict: Dictionary containing calculated metrics.
    """
    logger.info("Evaluating model predictions...")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    
    logger.info("========== Model Evaluation Metrics ==========")
    logger.info(f"Accuracy:  {accuracy:.6f}")
    logger.info(f"Precision: {precision:.6f}  (Out of all predicted fraud, how many were actual fraud)")
    logger.info(f"Recall:    {recall:.6f}     (Out of all actual fraud, how many were detected)")
    logger.info(f"F1 Score:  {f1:.6f}     (Harmonic mean of precision and recall)")
    logger.info(f"ROC-AUC:   {roc_auc:.6f}    (Receiver Operating Characteristic - Area Under Curve)")
    logger.info("Confusion Matrix:")
    logger.info(f"\n{cm}")
    logger.info("===============================================")
    
    # Extract confusion matrix details
    tn, fp, fn, tp = cm.ravel()
    
    metrics_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp
    }
    
    return metrics_dict
