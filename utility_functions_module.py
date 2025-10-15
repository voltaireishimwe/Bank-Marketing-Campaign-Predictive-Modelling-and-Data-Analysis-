import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import cross_val_score, learning_curve, validation_curve
import time

def evaluate_model(model, X_train, X_val, y_train, y_val, cv=5, model_name=""):
    """
    comprehensive model evaluation with cross-validation and multiple metrics
    """
    start_time = time.time()
    
    # here is a cross-validation scores
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    
    # train and predict
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    
    # probability predictions
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_val)[:, 1]
    else:
        y_pred_proba = model.decision_function(X_val)
    
    # calculate metrics
    metrics = {
        'CV_Mean_F1': cv_scores.mean(),
        'CV_Std_F1': cv_scores.std(),
        'Accuracy': accuracy_score(y_val, y_pred),
        'Precision': precision_score(y_val, y_pred),
        'Recall': recall_score(y_val, y_pred),
        'F1_Score': f1_score(y_val, y_pred),
        'AUC_ROC': roc_auc_score(y_val, y_pred_proba),
        'Training_Time': time.time() - start_time
    }
    
    return metrics, model, y_pred, y_pred_proba

def plot_feature_importance(model, feature_names, top_n=15, figsize=(12, 8)):
    """
    plot feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=figsize)
        sns.barplot(x='importance', y='feature', data=feature_imp)
        plt.title(f'Top {top_n} Feature Importances')
        plt.tight_layout()
        plt.show()
        
        return feature_imp
    else:
        print("model doesn't have feature_importances_ attribute")
        return None

def plot_model_comparison(results_df, metrics=['F1_Score', 'AUC_ROC', 'Precision', 'Recall'], figsize=(15, 10)):
    """
    create comparison plots for multiple models
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.ravel()
    
    for i, metric in enumerate(metrics):
        results_df[metric].plot(kind='bar', ax=axes[i], color='skyblue', alpha=0.7)
        axes[i].set_title(f'{metric} Comparison')
        axes[i].set_ylabel(metric)
        axes[i].tick_params(axis='x', rotation=45)
        
        # hre is to add value labels on bars
        for j, v in enumerate(results_df[metric]):
            axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_heatmap(y_true, y_pred, model_name="", figsize=(8, 6)):
    """
    plot confusion matrix as heatmap
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=['Predicted No', 'Predicted Yes'],
               yticklabels=['Actual No', 'Actual Yes'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    return cm

def plot_learning_validation_curves(model, X, y, param_name, param_range, figsize=(15, 6)):
    """
    plot learning curves and validation curves side by side
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # learning Curve
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring='f1', 
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
    )
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    ax1.grid()
    ax1.fill_between(train_sizes, train_scores_mean - train_scores_std,
                    train_scores_mean + train_scores_std, alpha=0.1, color="r")
    ax1.fill_between(train_sizes, test_scores_mean - test_scores_std,
                    test_scores_mean + test_scores_std, alpha=0.1, color="g")
    ax1.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    ax1.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    ax1.set_xlabel("Training examples")
    ax1.set_ylabel("F1-Score")
    ax1.set_title("Learning Curve")
    ax1.legend(loc="best")
    
    # validation Curve
    train_scores, test_scores = validation_curve(
        model, X, y, param_name=param_name, param_range=param_range,
        cv=5, scoring='f1', n_jobs=-1
    )
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    ax2.grid()
    ax2.fill_between(param_range, train_scores_mean - train_scores_std,
                    train_scores_mean + train_scores_std, alpha=0.1, color="r")
    ax2.fill_between(param_range, test_scores_mean - test_scores_std,
                    test_scores_mean + test_scores_std, alpha=0.1, color="g")
    ax2.plot(param_range, train_scores_mean, 'o-', color="r", label="Training score")
    ax2.plot(param_range, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    ax2.set_xlabel(param_name)
    ax2.set_ylabel("F1-Score")
    ax2.set_title("Validation Curve")
    ax2.legend(loc="best")
    
    plt.tight_layout()
    plt.show()

def save_results_to_csv(results_df, filename='model_results.csv'):
    """
    save model results to CSV file
    """
    results_df.to_csv(filename, index=True)
    print(f"results saved to {filename}")

def load_and_preprocess_data(filepath):
    """
    load and preprocess the bank marketing dataset
    """
    df = pd.read_csv(filepath, sep=';')
    
    df_processed = df.copy()
    
    # label encode target
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df_processed['y_encoded'] = le.fit_transform(df_processed['y'])
    
    return df_processed, le