import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from src.utils import get_logger

logger = get_logger("Visualization")

# Set visualization style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 18
})

def plot_class_distribution(df: pd.DataFrame, save_path: str):
    """
    Plots the target class distribution (Genuine vs Fraudulent) on a log scale
    to visualize the heavy imbalance.
    """
    logger.info("Plotting Class Distribution...")
    plt.figure(figsize=(8, 6))
    
    # Class mapping for better readability
    df_temp = df.copy()
    df_temp['Transaction Class'] = df_temp['Class'].map({0: 'Genuine (Class 0)', 1: 'Fraudulent (Class 1)'})
    
    # Calculate counts and percentages
    counts = df_temp['Transaction Class'].value_counts()
    total = len(df_temp)
    
    # Create countplot
    ax = sns.countplot(data=df_temp, x='Transaction Class', palette=['#1f77b4', '#d62728'], order=['Genuine (Class 0)', 'Fraudulent (Class 1)'])
    
    # Annotate counts and percentages
    for p in ax.patches:
        height = p.get_height()
        percentage = (height / total) * 100
        ax.annotate(f'{int(height):,}\n({percentage:.4f}%)',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', fontsize=12, color='black', xytext=(0, 5),
                    textcoords='offset points')
    
    plt.title('Distribution of Transactions (Log Scale)', pad=15)
    plt.xlabel('Class')
    plt.ylabel('Count (Log Scale)')
    plt.yscale('log')  # Log scale to make the minor class visible
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Class Distribution plot saved to: {save_path}")

def plot_correlation_heatmap(df: pd.DataFrame, save_path: str):
    """
    Plots the correlation heatmap of the features.
    """
    logger.info("Plotting Correlation Heatmap...")
    plt.figure(figsize=(15, 12))
    
    # Calculate correlation matrix
    corr = df.corr()
    
    # Plot heatmap
    # Mask the upper triangle for cleaner look
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(
        corr, 
        mask=mask, 
        cmap='coolwarm', 
        vmax=0.8, 
        vmin=-0.8, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8}
    )
    
    plt.title('Feature Correlation Heatmap', pad=20, fontsize=18)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Correlation Heatmap saved to: {save_path}")

def plot_amount_distribution(df: pd.DataFrame, save_path: str):
    """
    Plots the transaction amount distribution for Genuine and Fraudulent transactions.
    Uses Log10 scale of transaction amount to make comparison visual.
    """
    logger.info("Plotting Amount Distribution...")
    plt.figure(figsize=(12, 6))
    
    # We take log10(Amount + 1) to handle 0 amounts
    df_temp = df.copy()
    df_temp['Log_Amount'] = np.log10(df_temp['Amount'] + 1)
    
    sns.kdeplot(
        data=df_temp, 
        x='Log_Amount', 
        hue='Class', 
        fill=True, 
        palette=['#1f77b4', '#d62728'], 
        common_norm=False, 
        alpha=0.5,
        linewidth=2
    )
    
    plt.title('Distribution of Transaction Amount (Log10 scale)', pad=15)
    plt.xlabel('Log10(Amount + 1)')
    plt.ylabel('Density')
    plt.legend(title='Class', labels=['Fraud (Class 1)', 'Genuine (Class 0)'])
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Amount Distribution plot saved to: {save_path}")

def plot_time_distribution(df: pd.DataFrame, save_path: str):
    """
    Plots the distribution of transaction time (converted to hour of the day)
    comparing Genuine vs Fraudulent transactions.
    """
    logger.info("Plotting Time Distribution...")
    plt.figure(figsize=(12, 6))
    
    df_temp = df.copy()
    # Convert seconds to hours of the day (24-hour cycle)
    df_temp['Hour'] = (df_temp['Time'] / 3600) % 24
    
    sns.histplot(
        data=df_temp, 
        x='Hour', 
        hue='Class', 
        bins=24, 
        kde=True,
        fill=True, 
        palette=['#1f77b4', '#d62728'], 
        common_norm=False, 
        stat='density', 
        alpha=0.4
    )
    
    plt.title('Transaction Distribution Over Hour of Day', pad=15)
    plt.xlabel('Hour of the Day (0-24)')
    plt.ylabel('Density')
    plt.legend(title='Class', labels=['Fraud (Class 1)', 'Genuine (Class 0)'])
    plt.xticks(range(0, 25, 2))
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Time Distribution plot saved to: {save_path}")

def plot_confusion_matrix(y_true, y_pred, save_path: str):
    """
    Plots the confusion matrix using a Seaborn heatmap.
    """
    logger.info("Plotting Confusion Matrix...")
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    
    # Label formatting
    group_names = ['True Negatives\n(Genuine predicted correctly)', 'False Positives\n(Genuine predicted as Fraud)', 
                   'False Negatives\n(Fraud predicted as Genuine)', 'True Positives\n(Fraud predicted correctly)']
    group_counts = ["{0:0d}".format(value) for value in cm.flatten()]
    group_percentages = ["{0:.3%}".format(value) for value in cm.flatten()/np.sum(cm)]
    
    labels = [f"{v1}\n\nCount: {v2}\nRatio: {v3}" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
    labels = np.asarray(labels).reshape(2,2)
    
    sns.heatmap(
        cm, 
        annot=labels, 
        fmt='', 
        cmap='Blues', 
        xticklabels=['Predicted Genuine (0)', 'Predicted Fraud (1)'],
        yticklabels=['Actual Genuine (0)', 'Actual Fraud (1)'],
        cbar=False,
        annot_kws={"size": 11}
    )
    
    plt.title('Model Confusion Matrix Heatmap', pad=20)
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Confusion Matrix heatmap saved to: {save_path}")

def plot_roc_curve(y_true, y_prob, save_path: str):
    """
    Plots the Receiver Operating Characteristic (ROC) curve.
    """
    logger.info("Plotting ROC Curve...")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Curve', pad=15)
    plt.legend(loc="lower right")
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"ROC Curve plot saved to: {save_path}")

def plot_feature_importance(model, feature_names: list, save_path: str):
    """
    Plots the top feature importances from the Random Forest model.
    """
    logger.info("Plotting Feature Importance...")
    # Get importance values
    importances = model.feature_importances_
    
    # Create DataFrame
    feat_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort and take top 15 features
    feat_imp = feat_imp.sort_values(by='Importance', ascending=False).head(15)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(
        data=feat_imp, 
        y='Feature', 
        x='Importance', 
        palette='viridis',
        hue='Feature',
        legend=False
    )
    
    plt.title('Top 15 Feature Importances (Random Forest)', pad=15)
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature Name')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Feature Importance plot saved to: {save_path}")
