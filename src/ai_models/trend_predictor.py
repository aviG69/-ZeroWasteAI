"""
Trend Prediction Model for Zero Waste Initiative
Class 11 AI Project - CBSE 417

This module implements time series forecasting for waste generation trends
using LSTM neural networks and Prophet for seasonal decomposition.
Forecasts waste quantities by type (plastic, organic, metal, recycling)
for 7-day and 30-day horizons.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Try to import TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model, optimizers, callbacks
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. LSTM models will be disabled.")

# Try to import Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet not available. Prophet models will be disabled.")

# Configuration
SEQUENCE_LENGTH = 14  # Days of history to use for prediction
PREDICTION_HORIZONS = [7, 30]  # Days to forecast
WASTE_TYPES = ['plastic', 'organic', 'metal', 'plastic_recycled']
DEFAULT_EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


class WasteTrendPredictor:
    """
    Multi-horizon waste trend prediction using LSTM and Prophet.
    """
    
    def __init__(
        self,
        sequence_length: int = SEQUENCE_LENGTH,
        prediction_horizons: List[int] = PREDICTION_HORIZONS,
        waste_types: List[str] = WASTE_TYPES
    ):
        self.sequence_length = sequence_length
        self.prediction_horizons = prediction_horizons
        self.waste_types = waste_types
        self.scalers = {}
        self.models = {}
        self.prophet_models = {}
        self.is_trained = False
        
    def prepare_data_from_firebase(
        self,
        entries: List[Dict],
        deliveries: List[Dict] = None
    ) -> pd.DataFrame:
        """
        Convert Firebase entries to time series DataFrame.
        
        Args:
            entries: List of waste entry dictionaries from Firebase
            deliveries: List of delivery records (optional)
            
        Returns:
            DataFrame with daily waste totals by type
        """
        
        # Convert entries to DataFrame
        records = []
        for entry in entries:
            try:
                date = pd.to_datetime(entry.get('date', ''))
                if pd.isna(date):
                    continue
                    
                entry_type = entry.get('type', '')
                
                if entry_type == 'segregation':
                    records.append({
                        'date': date,
                        'waste_type': 'plastic',
                        'quantity': entry.get('plasticKg', 0)
                    })
                    records.append({
                        'date': date,
                        'waste_type': 'organic',
                        'quantity': entry.get('organicKg', 0)
                    })
                    records.append({
                        'date': date,
                        'waste_type': 'metal',
                        'quantity': entry.get('metalKg', 0)
                    })
                elif entry_type == 'organic':
                    records.append({
                        'date': date,
                        'waste_type': 'organic',
                        'quantity': entry.get('kg', 0)
                    })
                elif entry_type == 'recycling':
                    records.append({
                        'date': date,
                        'waste_type': 'plastic_recycled',
                        'quantity': entry.get('kg', 0)
                    })
            except Exception as e:
                print(f"Warning: Skipping entry due to error: {e}")
                continue
        
        # Add deliveries as negative plastic (plastic leaving the school)
        if deliveries:
            for delivery in deliveries:
                try:
                    date = pd.to_datetime(delivery.get('date', ''))
                    if pd.isna(date):
                        continue
                    records.append({
                        'date': date,
                        'waste_type': 'plastic_delivered',
                        'quantity': -delivery.get('kg', 0)  # Negative = leaving
                    })
                except Exception:
                    continue
        
        if not records:
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        
        # Aggregate by date and waste type
        df = df.groupby(['date', 'waste_type'])['quantity'].sum().reset_index()
        
        # Pivot to wide format
        df_pivot = df.pivot(index='date', columns='waste_type', values='quantity').fillna(0)
        
        # Ensure all waste types exist
        for wt in self.waste_types:
            if wt not in df_pivot.columns:
                df_pivot[wt] = 0
        
        # Resample to daily frequency, fill missing dates with 0
        df_pivot = df_pivot.asfreq('D', fill_value=0)
        
        # Sort by date
        df_pivot = df_pivot.sort_index()
        
        return df_pivot[self.waste_types]
    
    def create_sequences(
        self,
        data: np.ndarray,
        target_horizon: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input sequences and targets for LSTM training.
        
        Args:
            data: Scaled time series data (n_samples, n_features)
            target_horizon: Number of days ahead to predict
            
        Returns:
            X: Input sequences (n_samples, sequence_length, n_features)
            y: Targets (n_samples, target_horizon, n_features)
        """
        
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - target_horizon + 1):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length:i + self.sequence_length + target_horizon])
        
        return np.array(X), np.array(y)
    
    def build_lstm_model(
        self,
        n_features: int,
        target_horizon: int
    ) -> 'Model':
        """
        Build LSTM model for multi-step forecasting.
        
        Args:
            n_features: Number of input features (waste types)
            target_horizon: Prediction horizon in days
            
        Returns:
            Compiled Keras model
        """
        
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        
        inputs = keras.Input(shape=(self.sequence_length, n_features))
        
        # LSTM layers
        x = layers.LSTM(128, return_sequences=True, dropout=0.2)(inputs)
        x = layers.LSTM(64, return_sequences=False, dropout=0.2)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        # Output: target_horizon * n_features (flattened)
        outputs = layers.Dense(target_horizon * n_features)(x)
        outputs = layers.Reshape((target_horizon, n_features))(outputs)
        
        model = Model(inputs, outputs)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_lstm(
        self,
        df: pd.DataFrame,
        epochs: int = DEFAULT_EPOCHS,
        validation_split: float = 0.2,
        model_save_dir: str = 'assets/model_weights/trend_predictor'
    ) -> Dict:
        """
        Train LSTM models for each prediction horizon.
        
        Args:
            df: Time series DataFrame with waste types as columns
            epochs: Number of training epochs
            validation_split: Fraction for validation
            model_save_dir: Directory to save models
            
        Returns:
            Training history dictionary
        """
        
        if not TF_AVAILABLE:
            print("TensorFlow not available, skipping LSTM training")
            return {}
        
        os.makedirs(model_save_dir, exist_ok=True)
        
        # Scale data
        scaled_data = {}
        for col in df.columns:
            scaler = MinMaxScaler()
            scaled_data[col] = scaler.fit_transform(df[[col]]).flatten()
            self.scalers[col] = scaler
        
        # Combine scaled data
        data_matrix = np.column_stack([scaled_data[col] for col in df.columns])
        
        histories = {}
        
        for horizon in self.prediction_horizons:
            print(f"\nTraining LSTM for {horizon}-day horizon...")
            
            # Create sequences
            X, y = self.create_sequences(data_matrix, horizon)
            
            if len(X) == 0:
                print(f"  Not enough data for {horizon}-day horizon")
                continue
            
            # Split train/validation
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            print(f"  Train samples: {len(X_train)}, Val samples: {len(X_val)}")
            
            # Build model
            model = self.build_lstm_model(len(df.columns), horizon)
            
            # Callbacks
            model_path = os.path.join(model_save_dir, f'lstm_{horizon}d.keras')
            cb = [
                callbacks.ModelCheckpoint(
                    model_path, monitor='val_loss', save_best_only=True, verbose=0
                ),
                callbacks.EarlyStopping(
                    monitor='val_loss', patience=10, restore_best_weights=True, verbose=0
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0
                )
            ]
            
            # Train
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=BATCH_SIZE,
                callbacks=cb,
                verbose=1
            )
            
            self.models[horizon] = model
            histories[f'{horizon}d'] = history.history
            
            # Save scaler info
            scaler_info = {col: {'min': float(s.data_min_[0]), 'max': float(s.data_max_[0])} 
                          for col, s in self.scalers.items()}
            with open(os.path.join(model_save_dir, f'scalers_{horizon}d.json'), 'w') as f:
                json.dump(scaler_info, f)
        
        self.is_trained = True
        return histories
    
    def train_prophet(
        self,
        df: pd.DataFrame,
        model_save_dir: str = 'assets/model_weights/trend_predictor'
    ) -> Dict:
        """
        Train Prophet models for each waste type.
        
        Args:
            df: Time series DataFrame
            model_save_dir: Directory to save models
            
        Returns:
            Training metrics dictionary
        """
        
        if not PROPHET_AVAILABLE:
            print("Prophet not available, skipping Prophet training")
            return {}
        
        os.makedirs(model_save_dir, exist_ok=True)
        metrics = {}
        
        for waste_type in self.waste_types:
            if waste_type not in df.columns:
                continue
                
            print(f"\nTraining Prophet for {waste_type}...")
            
            # Prepare data for Prophet (requires 'ds' and 'y' columns)
            prophet_df = df[[waste_type]].reset_index()
            prophet_df.columns = ['ds', 'y']
            
            # Filter out zeros for better modeling (optional)
            # prophet_df = prophet_df[prophet_df['y'] > 0]
            
            if len(prophet_df) < 10:
                print(f"  Not enough data for {waste_type}")
                continue
            
            # Create and fit model
            model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=len(prophet_df) > 365,
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0
            )
            
            # Add school calendar holidays (Indian context)
            # model.add_country_holidays(country_name='IN')
            
            model.fit(prophet_df)
            
            # Save model
            model_path = os.path.join(model_save_dir, f'prophet_{waste_type}.json')
            with open(model_path, 'w') as f:
                json.dump({
                    'model': model.serialize(),
                    'waste_type': waste_type
                }, f)
            
            self.prophet_models[waste_type] = model
            
            # In-sample evaluation
            forecast = model.predict(prophet_df)
            mae = mean_absolute_error(prophet_df['y'], forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(prophet_df['y'], forecast['yhat']))
            r2 = r2_score(prophet_df['y'], forecast['yhat'])
            
            metrics[waste_type] = {'mae': mae, 'rmse': rmse, 'r2': r2}
            print(f"  MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
        
        return metrics
    
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int = 7,
        method: str = 'lstm'
    ) -> Dict[str, np.ndarray]:
        """
        Generate predictions for specified horizon.
        
        Args:
            df: Historical data DataFrame
            horizon: Prediction horizon in days
            method: 'lstm' or 'prophet'
            
        Returns:
            Dictionary with predictions per waste type
        """
        
        if method == 'lstm':
            return self._predict_lstm(df, horizon)
        elif method == 'prophet':
            return self._predict_prophet(df, horizon)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _predict_lstm(
        self,
        df: pd.DataFrame,
        horizon: int
    ) -> Dict[str, np.ndarray]:
        """Generate predictions using LSTM model."""
        
        if horizon not in self.models:
            raise ValueError(f"No LSTM model trained for {horizon}-day horizon")
        
        model = self.models[horizon]
        
        # Scale recent data
        recent_data = df.tail(self.sequence_length)
        scaled_recent = np.column_stack([
            self.scalers[col].transform(recent_data[[col]]) for col in df.columns
        ])
        
        # Reshape for prediction
        X = scaled_recent.reshape(1, self.sequence_length, len(df.columns))
        
        # Predict
        pred_scaled = model.predict(X, verbose=0)[0]  # Shape: (horizon, n_features)
        
        # Inverse transform
        predictions = {}
        for i, col in enumerate(df.columns):
            predictions[col] = self.scalers[col].inverse_transform(
                pred_scaled[:, i].reshape(-1, 1)
            ).flatten()
            # Ensure non-negative
            predictions[col] = np.maximum(predictions[col], 0)
        
        return predictions
    
    def _predict_prophet(
        self,
        df: pd.DataFrame,
        horizon: int
    ) -> Dict[str, np.ndarray]:
        """Generate predictions using Prophet models."""
        
        predictions = {}
        future_dates = pd.date_range(
            start=df.index[-1] + pd.Timedelta(days=1),
            periods=horizon,
            freq='D'
        )
        
        for waste_type in self.waste_types:
            if waste_type not in self.prophet_models:
                continue
                
            model = self.prophet_models[waste_type]
            
            # Create future dataframe
            future = pd.DataFrame({'ds': future_dates})
            forecast = model.predict(future)
            
            # Ensure non-negative
            pred = np.maximum(forecast['yhat'].values, 0)
            predictions[waste_type] = pred
        
        return predictions
    
    def evaluate(
        self,
        df: pd.DataFrame,
        test_days: int = 30
    ) -> Dict:
        """
        Evaluate models on held-out test data.
        
        Args:
            df: Full time series DataFrame
            test_days: Number of days to hold out for testing
            
        Returns:
            Evaluation metrics
        """
        
        if len(df) < test_days + self.sequence_length + max(self.prediction_horizons):
            print("Not enough data for evaluation")
            return {}
        
        # Split
        train_df = df.iloc[:-test_days]
        test_df = df.iloc[-test_days:]
        
        # Retrain on train data
        self.train_lstm(train_df, epochs=20)  # Quick retrain
        
        metrics = {}
        
        for horizon in self.prediction_horizons:
            if horizon not in self.models:
                continue
                
            # Predict on test period
            predictions = self._predict_lstm(train_df, horizon)
            
            # Compare with actual (first 'horizon' days of test)
            actual = test_df.iloc[:horizon]
            
            horizon_metrics = {}
            for waste_type in self.waste_types:
                if waste_type in predictions and waste_type in actual.columns:
                    pred = predictions[waste_type]
                    act = actual[waste_type].values
                    
                    if len(pred) == len(act):
                        mae = mean_absolute_error(act, pred)
                        rmse = np.sqrt(mean_squared_error(act, pred))
                        r2 = r2_score(act, pred) if np.var(act) > 0 else 0
                        
                        horizon_metrics[waste_type] = {
                            'mae': float(mae),
                            'rmse': float(rmse),
                            'r2': float(r2)
                        }
            
            metrics[f'{horizon}d'] = horizon_metrics
        
        return metrics
    
    def plot_predictions(
        self,
        df: pd.DataFrame,
        predictions: Dict[str, np.ndarray],
        horizon: int,
        waste_type: str,
        save_path: str = None
    ):
        """Plot historical data and predictions."""
        
        plt.figure(figsize=(12, 6))
        
        # Historical data (last 30 days)
        hist_days = min(30, len(df))
        hist_data = df[waste_type].tail(hist_days)
        hist_dates = hist_data.index
        
        plt.plot(hist_dates, hist_data.values, 'b-', label='Historical', linewidth=2)
        
        # Predictions
        pred_dates = pd.date_range(
            start=df.index[-1] + pd.Timedelta(days=1),
            periods=horizon,
            freq='D'
        )
        pred_values = predictions[waste_type]
        
        plt.plot(pred_dates, pred_values, 'r--', label=f'Predicted ({horizon}d)', linewidth=2, marker='o')
        
        plt.axvline(x=df.index[-1], color='gray', linestyle=':', label='Today')
        plt.xlabel('Date')
        plt.ylabel(f'{waste_type.replace("_", " ").title()} (kg)')
        plt.title(f'{waste_type.replace("_", " ").title()} - {horizon}-Day Forecast')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        plt.close()


def generate_synthetic_data(
    days: int = 180,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic waste data for testing and demonstration.
    
    Args:
        days: Number of days of data to generate
        seed: Random seed
        
    Returns:
        DataFrame with daily waste quantities
    """
    
    np.random.seed(seed)
    
    # Date range
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days-1)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    n = len(dates)
    
    # Base patterns
    # Plastic: weekly pattern (more on weekdays), seasonal trend
    week_of_year = dates.isocalendar().week.values
    day_of_week = dates.dayofweek.values
    is_weekend = (day_of_week >= 5).astype(float)
    
    # Plastic: higher on weekdays, some seasonality
    plastic_base = 10 + 5 * np.sin(2 * np.pi * week_of_year / 52)  # Seasonal
    plastic_weekly = 3 * (1 - is_weekend)  # Lower on weekends
    plastic_noise = np.random.normal(0, 2, n)
    plastic = np.maximum(plastic_base + plastic_weekly + plastic_noise, 0)
    
    # Organic: more consistent, slight weekly pattern
    organic_base = 8 + 2 * np.sin(2 * np.pi * week_of_year / 52)
    organic_weekly = 1 * (1 - is_weekend)
    organic_noise = np.random.normal(0, 1.5, n)
    organic = np.maximum(organic_base + organic_weekly + organic_noise, 0)
    
    # Metal: sporadic, lower volume
    metal = np.maximum(np.random.exponential(1.5, n) * (1 - is_weekend * 0.5), 0)
    
    # Plastic recycled: correlates with plastic collected, lagged
    plastic_recycled = np.maximum(plastic * 0.3 + np.random.normal(0, 1, n), 0)
    
    # Add some special events (exam weeks, holidays, campaigns)
    # Exam weeks (assume April-May, Oct-Nov) - less waste
    exam_weeks = ((dates.month >= 4) & (dates.month <= 5)) | \
                 ((dates.month >= 10) & (dates.month <= 11))
    plastic[exam_weeks] *= 0.6
    organic[exam_weeks] *= 0.7
    
    # Campaign weeks (random) - more waste logged
    campaign_mask = np.random.random(n) < 0.05
    plastic[campaign_mask] *= 1.5
    organic[campaign_mask] *= 1.3
    
    df = pd.DataFrame({
        'plastic': plastic,
        'organic': organic,
        'metal': metal,
        'plastic_recycled': plastic_recycled
    }, index=dates)
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Waste Trend Predictor')
    parser.add_argument('--train', action='store_true', help='Train models')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate models')
    parser.add_argument('--predict', type=int, default=7, help='Predict N days ahead')
    parser.add_argument('--method', type=str, default='lstm', choices=['lstm', 'prophet', 'both'],
                        help='Prediction method')
    parser.add_argument('--data-dir', type=str, help='Path to data directory (optional)')
    parser.add_argument('--model-dir', type=str, default='assets/model_weights/trend_predictor',
                        help='Model directory')
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic data')
    parser.add_argument('--days', type=int, default=180, help='Days of synthetic data')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS, help='Training epochs')
    
    args = parser.parse_args()
    
    # Load or generate data
    if args.synthetic or not args.data_dir:
        print("Generating synthetic data...")
        df = generate_synthetic_data(args.days)
    else:
        # TODO: Load from Firebase JSON export
        print("Loading data from Firebase export not yet implemented")
        df = generate_synthetic_data(args.days)
    
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Columns: {list(df.columns)}")
    print()
    
    # Initialize predictor
    predictor = WasteTrendPredictor()
    
    if args.train:
        print("=" * 60)
        print("TRAINING TREND PREDICTION MODELS")
        print("=" * 60)
        
        # Train LSTM
        if TF_AVAILABLE:
            lstm_histories = predictor.train_lstm(df, epochs=args.epochs, model_save_dir=args.model_dir)
            
            # Plot training curves
            for horizon, history in lstm_histories.items():
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.plot(history['loss'], label='Train')
                plt.plot(history['val_loss'], label='Val')
                plt.title(f'{horizon} - Loss')
                plt.legend()
                
                plt.subplot(1, 2, 2)
                plt.plot(history['mae'], label='Train')
                plt.plot(history['val_mae'], label='Val')
                plt.title(f'{horizon} - MAE')
                plt.legend()
                
                plt.tight_layout()
                plt.savefig(os.path.join(args.model_dir, f'training_{horizon}.png'), dpi=150)
                plt.close()
        
        # Train Prophet
        if PROPHET_AVAILABLE:
            prophet_metrics = predictor.train_prophet(df, model_save_dir=args.model_dir)
            print("\nProphet Metrics:")
            for wt, m in prophet_metrics.items():
                print(f"  {wt}: MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}, R²={m['r2']:.3f}")
        
        print("\nTraining completed!")
    
    if args.predict > 0:
        print(f"\nGenerating {args.predict}-day predictions using {args.method}...")
        
        # Need to train first if not trained
        if not predictor.is_trained:
            if args.method in ['lstm', 'both'] and TF_AVAILABLE:
                predictor.train_lstm(df, epochs=min(args.epochs, 20), model_save_dir=args.model_dir)
            if args.method in ['prophet', 'both'] and PROPHET_AVAILABLE:
                predictor.train_prophet(df, model_save_dir=args.model_dir)
        
        # Generate predictions
        if args.method in ['lstm', 'both'] and TF_AVAILABLE:
            lstm_preds = predictor.predict(df, args.predict, 'lstm')
            print("\nLSTM Predictions:")
            for wt, pred in lstm_preds.items():
                print(f"  {wt}: {pred}")
                predictor.plot_predictions(
                    df, lstm_preds, args.predict, wt,
                    os.path.join(args.model_dir, f'pred_lstm_{wt}_{args.predict}d.png')
                )
        
        if args.method in ['prophet', 'both'] and PROPHET_AVAILABLE:
            prophet_preds = predictor.predict(df, args.predict, 'prophet')
            print("\nProphet Predictions:")
            for wt, pred in prophet_preds.items():
                print(f"  {wt}: {pred}")
                predictor.plot_predictions(
                    df, prophet_preds, args.predict, wt,
                    os.path.join(args.model_dir, f'pred_prophet_{wt}_{args.predict}d.png')
                )
    
    if args.evaluate:
        print("\nEvaluating models...")
        metrics = predictor.evaluate(df)
        print(json.dumps(metrics, indent=2))
        
        # Save metrics
        with open(os.path.join(args.model_dir, 'evaluation_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)


if __name__ == '__main__':
    main()