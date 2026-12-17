"""
Model Utilities for Zero Waste Initiative AI
Class 11 AI Project - CBSE 417

Common utilities for model training, evaluation, export, and deployment.

Author: Class 11 AI Project Team
"""

import os
import json
import pickle
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Try to import TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    Model = object

# Try to import sklearn
try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report, roc_auc_score,
        mean_absolute_error, mean_squared_error, r2_score
    )
    from sklearn.model_selection import train_test_split, cross_val_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class ModelManager:
    """
    Unified interface for managing all AI models in the project.
    """
    
    def __init__(self, model_dir: str = 'assets/model_weights'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.metadata = {}
    
    def save_model(
        self,
        model: Any,
        name: str,
        metadata: Dict = None,
        framework: str = 'auto'
    ) -> str:
        """
        Save model with metadata.
        
        Args:
            model: Model object
            name: Model name
            metadata: Additional metadata
            framework: 'tensorflow', 'sklearn', 'pickle', or 'auto'
            
        Returns:
            Path to saved model
        """
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = self.model_dir / f"{name}_{timestamp}"
        
        # Determine framework
        if framework == 'auto':
            if TF_AVAILABLE and isinstance(model, Model):
                framework = 'tensorflow'
            elif SKLEARN_AVAILABLE and hasattr(model, 'predict'):
                framework = 'sklearn'
            else:
                framework = 'pickle'
        
        # Save model
        if framework == 'tensorflow' and TF_AVAILABLE:
            model_path = model_path.with_suffix('.keras')
            model.save(model_path)
        elif framework == 'sklearn' or framework == 'pickle':
            model_path = model_path.with_suffix('.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        else:
            raise ValueError(f"Unknown framework: {framework}")
        
        # Save metadata
        meta = {
            'name': name,
            'framework': framework,
            'saved_at': datetime.now().isoformat(),
            'model_path': str(model_path),
            **(metadata or {})
        }
        meta_path = model_path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"Model saved: {model_path}")
        print(f"Metadata saved: {meta_path}")
        
        return str(model_path)
    
    def load_model(self, name: str, version: str = 'latest') -> Tuple[Any, Dict]:
        """
        Load model and metadata.
        
        Args:
            name: Model name
            version: 'latest' or specific timestamp
            
        Returns:
            (model, metadata)
        """
        
        if version == 'latest':
            # Find latest model file
            model_files = list(self.model_dir.glob(f"{name}_*.keras")) + \
                         list(self.model_dir.glob(f"{name}_*.pkl"))
            if not model_files:
                raise FileNotFoundError(f"No model found for {name}")
            model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        else:
            model_path = self.model_dir / f"{name}_{version}"
            if not model_path.exists():
                # Try with extensions
                for ext in ['.keras', '.pkl']:
                    p = model_path.with_suffix(ext)
                    if p.exists():
                        model_path = p
                        break
        
        # Load metadata
        meta_path = model_path.with_suffix('.json')
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        # Load model
        framework = metadata.get('framework', 'pickle')
        
        if framework == 'tensorflow' and TF_AVAILABLE:
            model = keras.models.load_model(model_path)
        elif framework in ['sklearn', 'pickle']:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        else:
            raise ValueError(f"Cannot load framework: {framework}")
        
        print(f"Model loaded: {model_path}")
        return model, metadata
    
    def list_models(self) -> List[Dict]:
        """List all saved models."""
        models = []
        for meta_file in self.model_dir.glob('*.json'):
            with open(meta_file, 'r') as f:
                meta = json.load(f)
            models.append(meta)
        return sorted(models, key=lambda x: x.get('saved_at', ''), reverse=True)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
    class_names: List[str] = None
) -> Dict:
    """
    Comprehensive classification evaluation.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (optional)
        class_names: Class names (optional)
        
    Returns:
        Evaluation metrics dictionary
    """
    
    if not SKLEARN_AVAILABLE:
        return {'error': 'sklearn not available'}
    
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_weighted': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }
    
    # Per-class metrics
    if class_names:
        report = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        metrics['per_class'] = {
            name: {
                'precision': report[name]['precision'],
                'recall': report[name]['recall'],
                'f1': report[name]['f1-score'],
                'support': report[name]['support']
            }
            for name in class_names if name in report
        }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # ROC AUC (if probabilities provided)
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob[:, 1]))
        except:
            pass
    elif y_prob is not None:
        try:
            metrics['roc_auc_ovr'] = float(roc_auc_score(y_true, y_prob, multi_class='ovr'))
        except:
            pass
    
    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict:
    """
    Comprehensive regression evaluation.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Evaluation metrics dictionary
    """
    
    if not SKLEARN_AVAILABLE:
        return {'error': 'sklearn not available'}
    
    # Flatten if multi-dimensional
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Remove NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return {'error': 'No valid data points'}
    
    metrics = {
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'mse': float(mean_squared_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2': float(r2_score(y_true, y_pred)),
        'mape': float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100),
        'n_samples': len(y_true)
    }
    
    # Residual analysis
    residuals = y_true - y_pred
    metrics['residual_mean'] = float(np.mean(residuals))
    metrics['residual_std'] = float(np.std(residuals))
    
    return metrics


def plot_training_history(
    history: Dict,
    save_path: str = None,
    title: str = 'Training History'
):
    """Plot training history from Keras history object."""
    
    if not isinstance(history, dict):
        history = history.history
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.get('loss', []), label='Train', color='blue')
    axes[0].plot(history.get('val_loss', []), label='Validation', color='orange')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy/Metric
    metric_keys = [k for k in history.keys() if not k.startswith('val_') and k != 'loss']
    val_metric_keys = [k for k in history.keys() if k.startswith('val_') and k != 'val_loss']
    
    for key in metric_keys:
        axes[1].plot(history[key], label=f'Train {key}', linestyle='-')
    for key in val_metric_keys:
        axes[1].plot(history[key], label=f'Val {key.replace("val_", "")}', linestyle='--')
    
    axes[1].set_title('Metrics')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Value')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    title: str = 'Confusion Matrix',
    normalize: bool = False
):
    """Plot confusion matrix as heatmap."""
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        vmax = 1.0
    else:
        fmt = 'd'
        vmax = None
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Greens',
        xticklabels=class_names,
        yticklabels=class_names,
        vmax=vmax,
        cbar_kws={'label': 'Normalized' if normalize else 'Count'}
    )
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    
    plt.close()


def plot_regression_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = None,
    title: str = 'Regression Results'
):
    """Plot regression predictions vs actual."""
    
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.5, color='blue')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect')
    axes[0].set_xlabel('Actual')
    axes[0].set_ylabel('Predicted')
    axes[0].set_title('Predicted vs Actual')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residuals
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Residual')
    axes[1].set_title('Residual Plot')
    axes[1].grid(True, alpha=0.3)
    
    # Residual distribution
    axes[2].hist(residuals, bins=30, alpha=0.7, color='purple', edgecolor='black')
    axes[2].axvline(x=0, color='r', linestyle='--')
    axes[2].set_xlabel('Residual')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Residual Distribution')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    
    plt.close()


def plot_time_series_forecast(
    historical: pd.Series,
    forecast: np.ndarray,
    forecast_dates: pd.DatetimeIndex = None,
    confidence_intervals: Tuple[np.ndarray, np.ndarray] = None,
    save_path: str = None,
    title: str = 'Time Series Forecast'
):
    """Plot time series with forecast."""
    
    plt.figure(figsize=(12, 6))
    
    # Historical
    plt.plot(historical.index, historical.values, 'b-', label='Historical', linewidth=2)
    
    # Forecast
    if forecast_dates is None:
        forecast_dates = pd.date_range(
            start=historical.index[-1] + pd.Timedelta(days=1),
            periods=len(forecast),
            freq='D'
        )
    
    plt.plot(forecast_dates, forecast, 'r--', label='Forecast', linewidth=2, marker='o')
    
    # Confidence intervals
    if confidence_intervals is not None:
        lower, upper = confidence_intervals
        plt.fill_between(forecast_dates, lower, upper, alpha=0.2, color='red', label='95% CI')
    
    # Vertical line at forecast start
    plt.axvline(x=historical.index[-1], color='gray', linestyle=':', label='Forecast Start')
    
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    
    plt.close()


def export_model_for_web(
    model_path: str,
    export_dir: str,
    model_type: str = 'tensorflow',
    class_names: List[str] = None,
    input_shape: Tuple = None
):
    """
    Export model for web deployment (TensorFlow.js).
    
    Args:
        model_path: Path to saved model
        export_dir: Directory to export to
        model_type: 'tensorflow', 'sklearn'
        class_names: Class names for classification
        input_shape: Expected input shape
    """
    
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    if model_type == 'tensorflow' and TF_AVAILABLE:
        import tensorflowjs as tfjs
        
        model = keras.models.load_model(model_path)
        tfjs.converters.save_keras_model(model, str(export_path))
        
        # Save metadata
        metadata = {
            'model_type': 'tensorflow',
            'input_shape': input_shape or model.input_shape[1:],
            'output_shape': model.output_shape[1:],
            'class_names': class_names,
            'exported_at': datetime.now().isoformat()
        }
        
    elif model_type == 'sklearn':
        import joblib
        
        model = joblib.load(model_path)
        # For sklearn, we'd typically use onnx or a custom JS implementation
        # Save as joblib for Python backend
        joblib.dump(model, export_path / 'model.joblib')
        
        metadata = {
            'model_type': 'sklearn',
            'class_names': class_names,
            'exported_at': datetime.now().isoformat()
        }
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Save metadata
    with open(export_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model exported for web to: {export_path}")


def create_model_card(
    model_name: str,
    model_description: str,
    training_data: str,
    metrics: Dict,
    intended_use: str,
    limitations: List[str],
    ethical_considerations: List[str],
    save_path: str
):
    """
    Create a model card (documentation) following best practices.
    
    Args:
        model_name: Name of the model
        model_description: What the model does
        training_data: Description of training data
        metrics: Evaluation metrics
        intended_use: Intended use cases
        limitations: Known limitations
        ethical_considerations: Ethical considerations
        save_path: Path to save model card
    """
    
    card = f"""# Model Card: {model_name}

## Model Description
{model_description}

## Training Data
{training_data}

## Evaluation Metrics
```json
{json.dumps(metrics, indent=2)}
```

## Intended Use
{intended_use}

## Limitations
"""
    for lim in limitations:
        card += f"- {lim}\n"
    
    card += "\n## Ethical Considerations\n"
    for eth in ethical_considerations:
        card += f"- {eth}\n"
    
    card += f"""
## Model Version
- Created: {datetime.now().strftime('%Y-%m-%d')}
- Framework: TensorFlow/Keras / scikit-learn
- License: Educational (CBSE Class 11 AI Project)

## Contact
Class 11 AI Project Team
"""
    
    with open(save_path, 'w') as f:
        f.write(card)
    
    print(f"Model card saved: {save_path}")


def cross_validate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = 'accuracy'
) -> Dict:
    """
    Perform cross-validation.
    
    Args:
        model: Model to validate
        X: Features
        y: Labels
        cv: Number of folds
        scoring: Scoring metric
        
    Returns:
        Cross-validation results
    """
    
    if not SKLEARN_AVAILABLE:
        return {'error': 'sklearn not available'}
    
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    
    return {
        'mean': float(scores.mean()),
        'std': float(scores.std()),
        'scores': scores.tolist(),
        'cv': cv,
        'scoring': scoring
    }


def main():
    parser = argparse.ArgumentParser(description='Model Utilities')
    parser.add_argument('--list', action='store_true', help='List saved models')
    parser.add_argument('--model-dir', type=str, default='assets/model_weights', help='Model directory')
    
    args = parser.parse_args()
    
    manager = ModelManager(args.model_dir)
    
    if args.list:
        models = manager.list_models()
        print(f"\nFound {len(models)} models:")
        for m in models:
            print(f"  - {m['name']} ({m['framework']}) saved at {m['saved_at']}")
    else:
        print("Use --list to see saved models")


if __name__ == '__main__':
    main()