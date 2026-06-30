import os
import pandas as pd
from src.utils import setup_directories, get_logger, get_project_root
from src.preprocessing import load_data, preprocess_data, split_dataset
from src.model import train_model, save_model, predict_transactions
from src.evaluation import evaluate_model
from src.visualization import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_amount_distribution,
    plot_time_distribution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance
)

logger = get_logger("Main")

def export_predictions(original_df: pd.DataFrame, df_scaled: pd.DataFrame, model, save_path: str):
    """
    Predicts values on the entire dataset and exports a predictions CSV file.
    Columns exported:
      - Original transaction columns (Time, V1-V28, Amount)
      - Actual_Class (the original ground truth 'Class')
      - Predicted_Class (model prediction)
      - Fraud_Probability (model probability estimate for fraud)
    """
    logger.info("Generating predictions for the entire dataset to export to Power BI...")
    
    # Prepare features for prediction
    X_all = df_scaled.drop(columns=['Class'])
    
    # Predict classes and probabilities
    y_pred_all, y_prob_all = predict_transactions(model, X_all)
    
    # Create the output dataframe based on original data
    export_df = original_df.copy()
    
    # Rename original 'Class' to 'Actual_Class' for clarity in Power BI
    export_df.rename(columns={'Class': 'Actual_Class'}, inplace=True)
    
    # Append prediction columns
    export_df['Predicted_Class'] = y_pred_all
    export_df['Fraud_Probability'] = y_prob_all
    
    logger.info(f"Saving predictions to: {save_path}")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    export_df.to_csv(save_path, index=False)
    logger.info(f"Predictions successfully exported. Total rows: {len(export_df)}")

def main():
    logger.info("=================================================================")
    logger.info("Starting Fraud Detection Analytics Dashboard Machine Learning Pipeline")
    logger.info("=================================================================")
    
    # 1. Setup Directories
    setup_directories()
    
    root = get_project_root()
    dataset_path = os.path.join(root, 'dataset', 'creditcard.csv')
    model_path = os.path.join(root, 'models', 'RandomForest.pkl')
    
    # Paths for output files
    predictions_path = os.path.join(root, 'output', 'predictions.csv')
    
    # Check if the dataset is present
    if not os.path.exists(dataset_path):
        logger.error(
            f"Dataset not found at {dataset_path}!\n"
            "Please manually download the Credit Card Fraud Detection dataset from Kaggle (creditcard.csv)\n"
            "and place it inside the 'dataset' directory, then restart the pipeline."
        )
        return

    # 2. Load the Dataset
    df = load_data(dataset_path)
    
    # 3. Exploratory Data Analysis (EDA) Visualizations
    logger.info("Generating Exploratory Data Analysis (EDA) visualizations...")
    plot_class_distribution(df, os.path.join(root, 'output', 'Class_Distribution.png'))
    plot_correlation_heatmap(df, os.path.join(root, 'output', 'Correlation_Heatmap.png'))
    plot_amount_distribution(df, os.path.join(root, 'output', 'Amount_Distribution.png'))
    plot_time_distribution(df, os.path.join(root, 'output', 'Transaction_Time_Distribution.png'))
    logger.info("EDA visualizations saved successfully.")
    
    # 4. Preprocess Data (scaling Time and Amount)
    df_scaled = preprocess_data(df)
    
    # 5. Split Dataset into Training (80%) and Testing (20%)
    X_train, X_test, y_train, y_test = split_dataset(df_scaled, target_col='Class', test_size=0.2, random_state=42)
    
    # 6. Train Random Forest Classifier
    model = train_model(X_train, y_train, random_state=42)
    
    # 7. Save Model
    save_model(model, model_path)
    
    # 8. Evaluate model on Test Set
    # Predict on test set
    y_pred_test, y_prob_test = predict_transactions(model, X_test)
    
    # Compute metrics
    metrics = evaluate_model(y_test, y_pred_test, y_prob_test)
    
    # 9. Generate Evaluation Visualizations
    logger.info("Generating Model Evaluation charts...")
    plot_confusion_matrix(y_test, y_pred_test, os.path.join(root, 'output', 'Confusion_Matrix.png'))
    plot_roc_curve(y_test, y_prob_test, os.path.join(root, 'output', 'ROC_Curve.png'))
    plot_feature_importance(model, X_train.columns.tolist(), os.path.join(root, 'output', 'Feature_Importance.png'))
    logger.info("Evaluation charts saved successfully.")
    
    # 10. Export predictions for Power BI Integration
    export_predictions(df, df_scaled, model, predictions_path)
    
    logger.info("=================================================================")
    logger.info("Machine Learning Pipeline completed successfully!")
    logger.info("All model outputs and charts are ready in the 'output/' and 'models/' directories.")
    logger.info("=================================================================")

if __name__ == "__main__":
    main()
