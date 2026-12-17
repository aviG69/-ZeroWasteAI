"""
Data Preprocessing Module for Zero Waste Initiative
Class 11 AI Project - CBSE 417

Handles data cleaning, transformation, augmentation, and train/val/test splits
for all AI models in the project.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

# Try to import TensorFlow for image preprocessing
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class WasteDataPreprocessor:
    """
    Preprocesses waste management data for AI model training.
    Handles entries, deliveries, redemptions, and time series data.
    """
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_stats = {}
    
    def load_entries(self, filepath: str) -> pd.DataFrame:
        """Load entries from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    
    def load_deliveries(self, filepath: str) -> pd.DataFrame:
        """Load deliveries from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    
    def clean_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate waste entries.
        
        Args:
            df: Raw entries DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        
        df = df.copy()
        original_len = len(df)
        
        # Remove entries with missing required fields
        required = ['id', 'type', 'cls', 'sec', 'date', 'finalScore']
        df = df.dropna(subset=required)
        
        # Convert date
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        
        # Ensure numeric fields
        numeric_fields = ['finalScore', 'baseScore', 'bonusScore', 'trendAdj',
                         'plasticKg', 'organicKg', 'metalKg', 'kg']
        for field in numeric_fields:
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors='coerce').fillna(0)
        
        # Validate waste quantities (non-negative)
        for field in ['plasticKg', 'organicKg', 'metalKg', 'kg']:
            if field in df.columns:
                df[field] = df[field].clip(lower=0)
        
        # Validate points (non-negative)
        df['finalScore'] = df['finalScore'].clip(lower=0)
        
        # Add derived features
        df = self._add_derived_features(df)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['id'])
        
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        print(f"Cleaned entries: {original_len} -> {len(df)} (removed {original_len - len(df)})")
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features for modeling."""
        
        # Total waste per entry
        if all(c in df.columns for c in ['plasticKg', 'organicKg', 'metalKg']):
            df['total_waste_kg'] = df['plasticKg'].fillna(0) + df['organicKg'].fillna(0) + df['metalKg'].fillna(0)
        elif 'kg' in df.columns:
            df['total_waste_kg'] = df['kg'].fillna(0)
        else:
            df['total_waste_kg'] = 0
        
        # Points per kg
        df['pts_per_kg'] = np.where(
            df['total_waste_kg'] > 0,
            df['finalScore'] / df['total_waste_kg'],
            0
        )
        
        # Waste composition ratios
        for waste_type in ['plastic', 'organic', 'metal']:
            col = f'{waste_type}Kg'
            if col in df.columns:
                df[f'{waste_type}_ratio'] = np.where(
                    df['total_waste_kg'] > 0,
                    df[col].fillna(0) / df['total_waste_kg'],
                    0
                )
        
        # Class multiplier
        class_mult = {'VI': 1.30, 'VII': 1.25, 'VIII': 1.20,
                     'IX': 1.15, 'X': 1.10, 'XI': 1.05, 'XII': 1.00}
        df['class_multiplier'] = df['cls'].map(class_mult).fillna(1.0)
        
        # Time features
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['month'] = df['date'].dt.month
        df['week_of_year'] = df['date'].dt.isocalendar().week
        
        # Parse time if available
        if 'time' in df.columns:
            df['hour'] = pd.to_datetime(df['time'], format='%H:%M', errors='coerce').dt.hour
            df['hour'] = df['hour'].fillna(12).astype(int)
        else:
            df['hour'] = 12
        
        # Entry type encoding
        self.encoders['entry_type'] = LabelEncoder()
        df['entry_type_encoded'] = self.encoders['entry_type'].fit_transform(df['type'])
        
        # Class-section combined
        df['class_section'] = df['cls'] + '-' + df['sec']
        self.encoders['class_section'] = LabelEncoder()
        df['class_section_encoded'] = self.encoders['class_section'].fit_transform(df['class_section'])
        
        return df
    
    def prepare_classification_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'entry_type_encoded',
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Prepare data for waste type classification.
        
        Args:
            df: Cleaned entries DataFrame
            target_col: Target column name
            test_size: Test set fraction
            val_size: Validation set fraction (from remaining)
            random_state: Random seed
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        
        # Feature columns
        feature_cols = [
            'plasticKg', 'organicKg', 'metalKg', 'total_waste_kg',
            'pts_per_kg', 'plastic_ratio', 'organic_ratio', 'metal_ratio',
            'class_multiplier', 'day_of_week', 'is_weekend', 'hour',
            'cleaned'  # if available
        ]
        feature_cols = [c for c in feature_cols if c in df.columns]
        
        X = df[feature_cols].fillna(0)
        y = df[target_col]
        
        # Stratified split
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, stratify=y_temp, random_state=random_state
        )
        
        # Scale features
        self.scalers['classification'] = StandardScaler()
        X_train = pd.DataFrame(
            self.scalers['classification'].fit_transform(X_train),
            columns=feature_cols, index=X_train.index
        )
        X_val = pd.DataFrame(
            self.scalers['classification'].transform(X_val),
            columns=feature_cols, index=X_val.index
        )
        X_test = pd.DataFrame(
            self.scalers['classification'].transform(X_test),
            columns=feature_cols, index=X_test.index
        )
        
        # Compute class weights
        class_weights = compute_class_weight(
            'balanced', classes=np.unique(y_train), y=y_train
        )
        class_weight_dict = dict(zip(np.unique(y_train), class_weights))
        
        print(f"Classification data: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        print(f"Class weights: {class_weight_dict}")
        print(f"Features: {feature_cols}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def prepare_regression_data(
        self,
        df: pd.DataFrame,
        target_col: str = 'finalScore',
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Prepare data for points prediction regression.
        
        Args:
            df: Cleaned entries DataFrame
            target_col: Target column name
            test_size: Test set fraction
            val_size: Validation set fraction
            random_state: Random seed
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        
        feature_cols = [
            'plasticKg', 'organicKg', 'metalKg', 'total_waste_kg',
            'plastic_ratio', 'organic_ratio', 'metal_ratio',
            'class_multiplier', 'day_of_week', 'is_weekend', 'hour',
            'entry_type_encoded', 'cleaned'
        ]
        feature_cols = [c for c in feature_cols if c in df.columns]
        
        X = df[feature_cols].fillna(0)
        y = df[target_col]
        
        # Split
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
        )
        
        # Scale
        self.scalers['regression'] = StandardScaler()
        X_train = pd.DataFrame(
            self.scalers['regression'].fit_transform(X_train),
            columns=feature_cols, index=X_train.index
        )
        X_val = pd.DataFrame(
            self.scalers['regression'].transform(X_val),
            columns=feature_cols, index=X_val.index
        )
        X_test = pd.DataFrame(
            self.scalers['regression'].transform(X_test),
            columns=feature_cols, index=X_test.index
        )
        
        print(f"Regression data: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        print(f"Features: {feature_cols}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def prepare_time_series_data(
        self,
        df: pd.DataFrame,
        waste_types: List[str] = None,
        sequence_length: int = 14,
        prediction_horizons: List[int] = None,
        test_days: int = 30
    ) -> Dict:
        """
        Prepare time series data for trend prediction.
        
        Args:
            df: Cleaned entries DataFrame
            waste_types: Waste types to forecast
            sequence_length: Input sequence length (days)
            prediction_horizons: Prediction horizons (days)
            test_days: Days to hold out for testing
            
        Returns:
            Dictionary with train/val/test data for each horizon
        """
        
        if waste_types is None:
            waste_types = ['plastic', 'organic', 'metal', 'plastic_recycled']
        
        if prediction_horizons is None:
            prediction_horizons = [7, 30]
        
        # Aggregate daily waste by type
        daily_data = self._aggregate_daily_waste(df, waste_types)
        
        # Ensure continuous date range
        date_range = pd.date_range(
            start=daily_data.index.min(),
            end=daily_data.index.max(),
            freq='D'
        )
        daily_data = daily_data.reindex(date_range, fill_value=0)
        
        # Split by time (not random!)
        test_start = daily_data.index[-test_days]
        train_data = daily_data[daily_data.index < test_start]
        test_data = daily_data[daily_data.index >= test_start]
        
        # Scale
        self.scalers['timeseries'] = {}
        scaled_train = pd.DataFrame(index=train_data.index)
        scaled_test = pd.DataFrame(index=test_data.index)
        
        for col in daily_data.columns:
            scaler = MinMaxScaler()
            scaled_train[col] = scaler.fit_transform(train_data[[col]]).flatten()
            scaled_test[col] = scaler.transform(test_data[[col]]).flatten()
            self.scalers['timeseries'][col] = scaler
        
        # Create sequences for each horizon
        data_splits = {}
        
        for horizon in prediction_horizons:
            X_train, y_train = self._create_sequences(
                scaled_train.values, sequence_length, horizon
            )
            X_test, y_test = self._create_sequences(
                np.vstack([scaled_train.values[-(sequence_length):], scaled_test.values]),
                sequence_length, horizon
            )
            
            # Further split train into train/val
            val_size = int(len(X_train) * 0.1)
            X_val, y_val = X_train[-val_size:], y_train[-val_size:]
            X_train, y_train = X_train[:-val_size], y_train[:-val_size]
            
            data_splits[f'{horizon}d'] = {
                'X_train': X_train, 'y_train': y_train,
                'X_val': X_val, 'y_val': y_val,
                'X_test': X_test, 'y_test': y_test,
                'feature_names': list(daily_data.columns),
                'sequence_length': sequence_length,
                'horizon': horizon
            }
            
            print(f"Time series {horizon}d: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        return data_splits
    
    def _aggregate_daily_waste(self, df: pd.DataFrame, waste_types: List[str]) -> pd.DataFrame:
        """Aggregate waste entries to daily totals by type."""
        
        daily_records = []
        
        for _, row in df.iterrows():
            date = row['date']
            entry_type = row['type']
            
            if entry_type == 'segregation':
                if 'plastic' in waste_types:
                    daily_records.append({'date': date, 'waste_type': 'plastic', 'quantity': row.get('plasticKg', 0)})
                if 'organic' in waste_types:
                    daily_records.append({'date': date, 'waste_type': 'organic', 'quantity': row.get('organicKg', 0)})
                if 'metal' in waste_types:
                    daily_records.append({'date': date, 'waste_type': 'metal', 'quantity': row.get('metalKg', 0)})
            elif entry_type == 'organic' and 'organic' in waste_types:
                daily_records.append({'date': date, 'waste_type': 'organic', 'quantity': row.get('kg', 0)})
            elif entry_type == 'recycling' and 'plastic_recycled' in waste_types:
                daily_records.append({'date': date, 'waste_type': 'plastic_recycled', 'quantity': row.get('kg', 0)})
        
        if not daily_records:
            return pd.DataFrame()
        
        daily_df = pd.DataFrame(daily_records)
        daily_df = daily_df.groupby(['date', 'waste_type'])['quantity'].sum().reset_index()
        daily_pivot = daily_df.pivot(index='date', columns='waste_type', values='quantity').fillna(0)
        
        # Ensure all waste types exist
        for wt in waste_types:
            if wt not in daily_pivot.columns:
                daily_pivot[wt] = 0
        
        return daily_pivot[waste_types].sort_index()
    
    def _create_sequences(
        self,
        data: np.ndarray,
        sequence_length: int,
        horizon: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create input-output sequences for time series."""
        
        X, y = [], []
        
        for i in range(len(data) - sequence_length - horizon + 1):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length:i + sequence_length + horizon])
        
        return np.array(X), np.array(y)


class ImageDataPreprocessor:
    """
    Preprocesses waste images for classification model.
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        batch_size: int = 32
    ):
        self.target_size = target_size
        self.batch_size = batch_size
        self.train_datagen = None
        self.val_datagen = None
    
    def create_generators(
        self,
        data_dir: str,
        validation_split: float = 0.2,
        class_names: List[str] = None,
        augment: bool = True
    ) -> Tuple[Any, Any]:
        """
        Create train and validation data generators.
        
        Args:
            data_dir: Directory with class subdirectories
            validation_split: Validation fraction
            class_names: List of class names (for ordering)
            augment: Whether to apply augmentation
            
        Returns:
            train_generator, validation_generator
        """
        
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available for image preprocessing")
        
        # Training generator with augmentation
        if augment:
            self.train_datagen = ImageDataGenerator(
                rescale=1./255,
                validation_split=validation_split,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.15,
                zoom_range=0.2,
                horizontal_flip=True,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
        else:
            self.train_datagen = ImageDataGenerator(
                rescale=1./255,
                validation_split=validation_split
            )
        
        # Validation generator (no augmentation)
        self.val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split
        )
        
        train_gen = self.train_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            seed=42,
            shuffle=True,
            classes=class_names
        )
        
        val_gen = self.val_datagen.flow_from_directory(
            data_dir,
            target_size=self.target_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            seed=42,
            shuffle=False,
            classes=class_names
        )
        
        print(f"Image data: Train={train_gen.samples}, Val={val_gen.samples}")
        print(f"Classes: {list(train_gen.class_indices.keys())}")
        
        return train_gen, val_gen
    
    def preprocess_single_image(
        self,
        image_path: str
    ) -> np.ndarray:
        """Preprocess a single image for inference."""
        
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        
        img = tf.keras.utils.load_img(image_path, target_size=self.target_size)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        return img_array


def create_synthetic_waste_images(
    output_dir: str = 'assets/datasets/waste_classification',
    samples_per_class: int = 100,
    image_size: Tuple[int, int] = (224, 224)
):
    """
    Create synthetic waste images for testing (placeholder).
    In real project, replace with actual waste photos.
    
    Args:
        output_dir: Output directory
        samples_per_class: Number of images per class
        image_size: Target image size
    """
    
    if not TF_AVAILABLE:
        print("TensorFlow not available, skipping image generation")
        return
    
    class_names = [
        'PET_Bottles', 'HDPE_Containers_Cans', 'LDPE_Bags_Wrappers',
        'PP_Caps_Containers', 'PVC', 'Mixed_Plastic',
        'Multi_layer_Packaging', 'Organic_Waste', 'Metal_Waste', 'Other'
    ]
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # This is a placeholder - in real project, you would:
    # 1. Collect real waste photos
    # 2. Organize into class subdirectories
    # 3. Use this function only for testing pipeline
    
    print(f"Synthetic image creation placeholder for {output_dir}")
    print(f"Classes: {class_names}")
    print(f"Samples per class: {samples_per_class}")
    print("NOTE: Replace with real waste images for actual training!")


def main():
    parser = argparse.ArgumentParser(description='Data Preprocessing')
    parser.add_argument('--entries', type=str, help='Entries JSON file')
    parser.add_argument('--output', type=str, default='assets/datasets/processed', help='Output directory')
    parser.add_argument('--task', type=str, choices=['classification', 'regression', 'timeseries', 'all'],
                       default='all', help='Preprocessing task')
    
    args = parser.parse_args()
    
    if not args.entries:
        print("Please provide --entries filepath")
        return
    
    preprocessor = WasteDataPreprocessor()
    
    # Load and clean
    print("Loading entries...")
    df = preprocessor.load_entries(args.entries)
    print(f"Raw entries: {len(df)}")
    
    print("Cleaning entries...")
    df_clean = preprocessor.clean_entries(df)
    
    # Save cleaned data
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    cleaned_path = output_path / 'entries_cleaned.json'
    df_clean.to_json(cleaned_path, orient='records', date_format='iso')
    print(f"Cleaned data saved: {cleaned_path}")
    
    if args.task in ['classification', 'all']:
        print("\nPreparing classification data...")
        preprocessor.prepare_classification_data(df_clean)
    
    if args.task in ['regression', 'all']:
        print("\nPreparing regression data...")
        preprocessor.prepare_regression_data(df_clean)
    
    if args.task in ['timeseries', 'all']:
        print("\nPreparing time series data...")
        preprocessor.prepare_time_series_data(df_clean)
    
    print("\nPreprocessing complete!")


if __name__ == '__main__':
    main()