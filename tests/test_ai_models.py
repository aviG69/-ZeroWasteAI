"""
Test Suite for Zero Waste Initiative AI
Class 11 AI Project - CBSE 417

Comprehensive tests for all AI models and components.

Author: Class 11 AI Project Team
"""

import os
import sys
import json
import unittest
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import modules to test
try:
    from ai_models.waste_classifier import (
        CLASS_NAMES, CLASS_DESCRIPTIONS, create_data_generators,
        build_model, train_model, evaluate_model, predict_single_image
    )
    from ai_models.trend_predictor import (
        WasteTrendPredictor, generate_synthetic_data, SEQUENCE_LENGTH,
        PREDICTION_HORIZONS, WASTE_TYPES
    )
    from ai_models.recommendation_engine import (
        WasteRecommendationEngine, Recommendation, RecommendationType
    )
    from ai_models.anomaly_detector import (
        WasteAnomalyDetector, Anomaly, AnomalyType, Severity, generate_sample_entries
    )
    from ai_models.model_utils import (
        evaluate_classification, evaluate_regression, ModelManager,
        plot_training_history, plot_confusion_matrix
    )
    from data.data_collector import (
        LocalDataCollector, FirebaseDataCollector
    )
    from data.preprocessor import (
        WasteDataPreprocessor, ImageDataPreprocessor
    )
    from integration.firebase_sync import (
        FirebaseAISync, generate_ai_insights_from_data
    )
    MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Some modules not available for testing: {e}")
    MODULES_AVAILABLE = False


class TestWasteClassifier(unittest.TestCase):
    """Tests for waste classification model."""
    
    def test_class_names_defined(self):
        """Test that all required class names are defined."""
        self.assertEqual(len(CLASS_NAMES), 10)
        expected = [
            'PET_Bottles', 'HDPE_Containers_Cans', 'LDPE_Bags_Wrappers',
            'PP_Caps_Containers', 'PVC', 'Mixed_Plastic',
            'Multi_layer_Packaging', 'Organic_Waste', 'Metal_Waste', 'Other'
        ]
        self.assertEqual(CLASS_NAMES, expected)
    
    def test_class_descriptions_defined(self):
        """Test that all classes have descriptions."""
        self.assertEqual(len(CLASS_DESCRIPTIONS), 10)
        for class_name in CLASS_NAMES:
            self.assertIn(class_name, CLASS_DESCRIPTIONS)
            self.assertTrue(len(CLASS_DESCRIPTIONS[class_name]) > 0)
    
    def test_model_building(self):
        """Test model architecture building."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        model, base_model, fine_tune_at = build_model()
        self.assertIsNotNone(model)
        self.assertEqual(model.output_shape[-1], 10)  # 10 classes
        self.assertEqual(model.input_shape[1:], (224, 224, 3))
    
    @patch('ai_models.waste_classifier.ImageDataGenerator')
    def test_data_generators_creation(self, mock_datagen):
        """Test data generator creation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        # Mock the flow_from_directory
        mock_gen = Mock()
        mock_gen.samples = 100
        mock_gen.class_indices = {name: i for i, name in enumerate(CLASS_NAMES)}
        mock_datagen.return_value.flow_from_directory.return_value = mock_gen
        
        train_gen, val_gen = create_data_generators('/fake/path')
        self.assertIsNotNone(train_gen)
        self.assertIsNotNone(val_gen)


class TestTrendPredictor(unittest.TestCase):
    """Tests for trend prediction model."""
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        df = generate_synthetic_data(days=30)
        self.assertEqual(len(df), 30)
        self.assertEqual(list(df.columns), WASTE_TYPES)
        self.assertTrue(all(df[wt] >= 0 for wt in WASTE_TYPES))
    
    def test_predictor_initialization(self):
        """Test predictor initialization."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        predictor = WasteTrendPredictor()
        self.assertEqual(predictor.sequence_length, SEQUENCE_LENGTH)
        self.assertEqual(predictor.prediction_horizons, PREDICTION_HORIZONS)
        self.assertEqual(predictor.waste_types, WASTE_TYPES)
        self.assertFalse(predictor.is_trained)
    
    def test_data_preparation_from_firebase(self):
        """Test Firebase data conversion."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        predictor = WasteTrendPredictor()
        
        # Mock entries
        entries = [
            {'date': '2024-01-15', 'type': 'segregation', 'plasticKg': 5, 'organicKg': 3, 'metalKg': 1},
            {'date': '2024-01-16', 'type': 'organic', 'kg': 8},
            {'date': '2024-01-17', 'type': 'recycling', 'kg': 4},
        ]
        
        df = predictor.prepare_data_from_firebase(entries)
        self.assertEqual(len(df), 3)
        self.assertIn('plastic', df.columns)
        self.assertIn('organic', df.columns)
    
    def test_sequence_creation(self):
        """Test sequence creation for LSTM."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        predictor = WasteTrendPredictor(sequence_length=5)
        data = np.random.rand(20, 4)  # 20 days, 4 waste types
        
        X, y = predictor.create_sequences(data, horizon=3)
        self.assertEqual(X.shape[1], 5)  # sequence length
        self.assertEqual(y.shape[1], 3)  # horizon
        self.assertEqual(X.shape[2], 4)  # features
        self.assertEqual(y.shape[2], 4)  # features


class TestRecommendationEngine(unittest.TestCase):
    """Tests for recommendation engine."""
    
    def test_engine_initialization(self):
        """Test engine initialization."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        engine = WasteRecommendationEngine()
        self.assertEqual(engine.reward_threshold, 500)
        self.assertEqual(len(engine.class_multipliers), 7)
        self.assertEqual(len(engine.badge_requirements), 6)
    
    def test_class_profile_analysis(self):
        """Test class profile analysis."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        engine = WasteRecommendationEngine()
        
        class_stats = {
            'cls': 'VIII', 'sec': 'A',
            'points': 420, 'lifetimePoints': 1200,
            'plastic': 45.5, 'organic': 28.0, 'metal': 5.2,
            'plasticRecycled': 12.0, 'recycleCount': 3,
            'entryCount': 8
        }
        school_stats = {'plastic': 350, 'organic': 280, 'metal': 45, 'plasticRecycled': 95}
        all_classes = [
            {'cls': 'VI', 'sec': 'A', 'points': 850, 'entryCount': 15},
            {'cls': 'VIII', 'sec': 'A', 'points': 420, 'entryCount': 8},
        ]
        
        profile = engine.analyze_class_profile(class_stats, school_stats, all_classes)
        
        self.assertEqual(profile['class_id'], 'VIII-A')
        self.assertIn('waste_composition', profile)
        self.assertIn('badge_progress', profile)
        self.assertIn('strengths', profile)
        self.assertIn('gaps', profile)
    
    def test_recommendation_generation(self):
        """Test recommendation generation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        engine = WasteRecommendationEngine()
        
        class_stats = {
            'cls': 'VIII', 'sec': 'A',
            'points': 420, 'lifetimePoints': 1200,
            'plastic': 45.5, 'organic': 28.0, 'metal': 5.2,
            'plasticRecycled': 12.0, 'recycleCount': 3,
            'entryCount': 8
        }
        school_stats = {'plastic': 350, 'organic': 280, 'metal': 45, 'plasticRecycled': 95}
        all_classes = [
            {'cls': 'VI', 'sec': 'A', 'points': 850, 'entryCount': 15, 'plastic': 60, 'organic': 40, 'plasticRecycled': 25},
            {'cls': 'VIII', 'sec': 'A', 'points': 420, 'entryCount': 8, 'plastic': 45, 'organic': 28, 'plasticRecycled': 12},
        ]
        
        recs = engine.generate_recommendations(class_stats, school_stats, all_classes)
        
        self.assertIsInstance(recs, list)
        self.assertTrue(len(recs) > 0)
        for rec in recs:
            self.assertIsInstance(rec, Recommendation)
            self.assertIn('type', rec.to_dict())
            self.assertIn('title', rec.to_dict())
            self.assertIn('priority', rec.to_dict())
    
    def test_school_wide_insights(self):
        """Test school-wide insights generation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        engine = WasteRecommendationEngine()
        
        all_classes = [
            {'cls': 'VI', 'sec': 'A', 'points': 850, 'entryCount': 15},
            {'cls': 'VII', 'sec': 'A', 'points': 610, 'entryCount': 10},
        ]
        school_stats = {'plastic': 350, 'organic': 280, 'metal': 45, 'plasticRecycled': 95}
        
        insights = engine.generate_school_wide_insights(all_classes, school_stats)
        self.assertIsInstance(insights, list)


class TestAnomalyDetector(unittest.TestCase):
    """Tests for anomaly detector."""
    
    def test_detector_initialization(self):
        """Test detector initialization."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        detector = WasteAnomalyDetector()
        self.assertEqual(detector.contamination, 0.05)
        self.assertEqual(detector.z_threshold, 3.0)
        self.assertFalse(detector.is_trained)
    
    def test_sample_data_generation(self):
        """Test sample data generation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        entries = generate_sample_entries(n=50, anomaly_rate=0.2)
        self.assertEqual(len(entries), 50)
        self.assertTrue(all('id' in e for e in entries))
        self.assertTrue(all('type' in e for e in entries))
        self.assertTrue(all('finalScore' in e for e in entries))
    
    def test_feature_preparation(self):
        """Test feature preparation from entries."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        detector = WasteAnomalyDetector()
        entries = generate_sample_entries(n=30)
        
        df = detector.prepare_features(entries)
        self.assertEqual(len(df), 30)
        self.assertIn('entry_id', df.columns)
        self.assertIn('total_kg', df.columns)
        self.assertIn('pts_per_kg', df.columns)
    
    def test_rule_based_detection(self):
        """Test rule-based anomaly detection."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        detector = WasteAnomalyDetector()
        
        # Create entries with known anomalies
        entries = [
            {'id': 'e1', 'type': 'segregation', 'cls': 'VIII', 'sec': 'A',
             'date': '2024-01-15', 'time': '10:00',
             'plasticKg': 100, 'organicKg': 0, 'metalKg': 0,  # Huge spike
             'finalScore': 5000, 'baseScore': 5000, 'bonusScore': 0, 'trendAdj': 0},
            {'id': 'e2', 'type': 'segregation', 'cls': 'VIII', 'sec': 'A',
             'date': '2024-01-16', 'time': '10:00',
             'plasticKg': 5, 'organicKg': 4, 'metalKg': 1,
             'finalScore': 500, 'baseScore': 500, 'bonusScore': 0, 'trendAdj': 0},
        ]
        
        # Train on clean data first
        clean_entries = generate_sample_entries(n=100, anomaly_rate=0.0)
        detector.train(clean_entries)
        
        # Detect on anomalous data
        anomalies = detector.detect(entries)
        
        # Should detect the spike
        spike_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.SPIKE]
        self.assertTrue(len(spike_anomalies) > 0)
    
    def test_consistency_checks(self):
        """Test internal consistency checks."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        detector = WasteAnomalyDetector()
        
        # Entry with points mismatch
        entries = [{
            'id': 'e1', 'type': 'segregation', 'cls': 'VIII', 'sec': 'A',
            'date': '2024-01-15', 'time': '10:00',
            'plasticKg': 5, 'organicKg': 4, 'metalKg': 1,
            'finalScore': 1000,  # Wrong - should be ~500
            'baseScore': 500, 'bonusScore': 0, 'trendAdj': 0,
        }]
        
        detector.train(generate_sample_entries(n=50, anomaly_rate=0.0))
        anomalies = detector.detect(entries)
        
        inconsistent = [a for a in anomalies if a.anomaly_type == AnomalyType.INCONSISTENT]
        self.assertTrue(len(inconsistent) > 0)


class TestDataPreprocessor(unittest.TestCase):
    """Tests for data preprocessor."""
    
    def setUp(self):
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        self.preprocessor = WasteDataPreprocessor()
    
    def test_entry_cleaning(self):
        """Test entry cleaning."""
        # Create messy data
        df = pd.DataFrame([
            {'id': 'e1', 'type': 'segregation', 'cls': 'VIII', 'sec': 'A',
             'date': '2024-01-15', 'finalScore': 500,
             'plasticKg': 5, 'organicKg': 4, 'metalKg': 1},
            {'id': 'e2', 'type': 'organic', 'cls': 'VII', 'sec': 'B',
             'date': 'invalid', 'finalScore': 300,  # Invalid date
             'kg': 8},
            {'id': 'e3', 'type': 'segregation', 'cls': 'VIII', 'sec': 'A',
             'date': '2024-01-16', 'finalScore': -100,  # Negative points
             'plasticKg': -5, 'organicKg': 3, 'metalKg': 0},  # Negative waste
        ])
        
        cleaned = self.preprocessor.clean_entries(df)
        
        # Invalid date row removed
        self.assertEqual(len(cleaned), 2)
        # Negative values clipped
        self.assertTrue(all(cleaned['plasticKg'] >= 0))
        self.assertTrue(all(cleaned['finalScore'] >= 0))
        # Derived features added
        self.assertIn('total_waste_kg', cleaned.columns)
        self.assertIn('pts_per_kg', cleaned.columns)
    
    def test_classification_data_prep(self):
        """Test classification data preparation."""
        df = pd.DataFrame([
            {'id': f'e{i}', 'type': np.random.choice(['segregation', 'organic', 'recycling']),
             'cls': np.random.choice(['VI', 'VII', 'VIII']), 'sec': np.random.choice(['A', 'B']),
             'date': '2024-01-15', 'finalScore': 500,
             'plasticKg': 5, 'organicKg': 4, 'metalKg': 1,
             'cleaned': True}
            for i in range(50)
        ])
        
        df_clean = self.preprocessor.clean_entries(df)
        X_train, X_val, X_test, y_train, y_val, y_test = self.preprocessor.prepare_classification_data(df_clean)
        
        self.assertEqual(len(X_train) + len(X_val) + len(X_test), len(df_clean))
        self.assertTrue(all(c in X_train.columns for c in ['plasticKg', 'organicKg', 'metalKg']))


class TestModelUtils(unittest.TestCase):
    """Tests for model utilities."""
    
    def test_classification_evaluation(self):
        """Test classification metrics."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 0, 2, 1, 0, 1])
        y_prob = np.random.rand(8, 3)
        y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
        class_names = ['Class_A', 'Class_B', 'Class_C']
        
        metrics = evaluate_classification(y_true, y_pred, y_prob, class_names)
        
        self.assertIn('accuracy', metrics)
        self.assertIn('f1_macro', metrics)
        self.assertIn('per_class', metrics)
        self.assertIn('confusion_matrix', metrics)
        self.assertEqual(len(metrics['per_class']), 3)
    
    def test_regression_evaluation(self):
        """Test regression metrics."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        y_true = np.array([10, 20, 30, 40, 50])
        y_pred = np.array([11, 19, 32, 38, 52])
        
        metrics = evaluate_regression(y_true, y_pred)
        
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)
        self.assertIn('r2', metrics)
        self.assertIn('mape', metrics)
    
    def test_model_manager(self):
        """Test model manager save/load."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        manager = ModelManager('test_models')
        
        # Test with a simple sklearn-like object
        class MockModel:
            def predict(self, X): return np.zeros(len(X))
        
        model = MockModel()
        path = manager.save_model(model, 'test_model', {'accuracy': 0.95}, framework='pickle')
        
        loaded_model, metadata = manager.load_model('test_model')
        
        self.assertEqual(metadata['name'], 'test_model')
        self.assertEqual(metadata['framework'], 'pickle')
        self.assertIn('accuracy', metadata)
        
        # Cleanup
        import shutil
        shutil.rmtree('test_models', ignore_errors=True)


class TestDataCollector(unittest.TestCase):
    """Tests for data collector."""
    
    def test_local_collector_initialization(self):
        """Test local data collector."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        collector = LocalDataCollector('test_data')
        self.assertTrue(Path('test_data').exists())
        
        # Cleanup
        import shutil
        shutil.rmtree('test_data', ignore_errors=True)
    
    def test_sample_dataset_creation(self):
        """Test sample dataset creation."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        collector = LocalDataCollector('test_data')
        files = collector.create_sample_dataset(n_entries=100, n_schools=2)
        
        self.assertIn('entries', files)
        self.assertIn('deliveries', files)
        self.assertIn('vendors', files)
        self.assertTrue(len(files) > 0)
        
        # Verify data structure
        with open(files['entries'], 'r') as f:
            entries = json.load(f)
        self.assertEqual(len(entries), 100)
        
        # Cleanup
        import shutil
        shutil.rmtree('test_data', ignore_errors=True)


class TestFirebaseSync(unittest.TestCase):
    """Tests for Firebase sync."""
    
    def test_insights_generation(self):
        """Test AI insights generation from data."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        entries = [
            {'date': '2024-01-15', 'type': 'segregation', 'finalScore': 500,
             'class_section': 'VIII-A', 'plasticKg': 5, 'organicKg': 3, 'metalKg': 1},
            {'date': '2024-01-16', 'type': 'organic', 'finalScore': 400,
             'class_section': 'VII-B', 'plasticKg': 0, 'organicKg': 8, 'metalKg': 0},
        ]
        deliveries = [{'kg': 50, 'amount': 1000}]
        school_stats = {}
        
        insights = generate_ai_insights_from_data(entries, deliveries, school_stats)
        
        self.assertIn('summary', insights)
        self.assertIn('trends', insights)
        self.assertIn('alerts', insights)
        self.assertIn('achievements', insights)
        self.assertIn('opportunities', insights)
        self.assertEqual(insights['summary']['total_entries'], 2)


class TestIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""
    
    def test_full_pipeline_mock(self):
        """Test full pipeline with mocked components."""
        if not MODULES_AVAILABLE:
            self.skipTest("Modules not available")
        
        # 1. Generate data
        from data.data_collector import LocalDataCollector
        collector = LocalDataCollector('test_integration')
        files = collector.create_sample_dataset(n_entries=200, n_schools=1)
        
        # 2. Preprocess
        from data.preprocessor import WasteDataPreprocessor
        preprocessor = WasteDataPreprocessor()
        df = preprocessor.load_entries(files['entries'])
        df_clean = preprocessor.clean_entries(df)
        
        self.assertTrue(len(df_clean) > 0)
        
        # 3. Generate recommendations
        from ai_models.recommendation_engine import WasteRecommendationEngine
        engine = WasteRecommendationEngine()
        
        class_stats = {
            'cls': 'VIII', 'sec': 'A', 'points': 420, 'lifetimePoints': 1200,
            'plastic': 45, 'organic': 28, 'metal': 5, 'plasticRecycled': 12,
            'recycleCount': 3, 'entryCount': 8
        }
        school_stats = {'plastic': 350, 'organic': 280, 'metal': 45, 'plasticRecycled': 95}
        all_classes = [{'cls': 'VIII', 'sec': 'A', 'points': 420, 'entryCount': 8}]
        
        recs = engine.generate_recommendations(class_stats, school_stats, all_classes)
        self.assertTrue(len(recs) > 0)
        
        # 4. Detect anomalies
        from ai_models.anomaly_detector import WasteAnomalyDetector
        detector = WasteAnomalyDetector()
        detector.train(df_clean.to_dict('records')[:50])
        anomalies = detector.detect(df_clean.to_dict('records')[50:60])
        
        # Should not crash
        self.assertIsInstance(anomalies, list)
        
        # Cleanup
        import shutil
        shutil.rmtree('test_integration', ignore_errors=True)


def run_tests():
    """Run all tests and return results."""
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestWasteClassifier,
        TestTrendPredictor,
        TestRecommendationEngine,
        TestAnomalyDetector,
        TestDataPreprocessor,
        TestModelUtils,
        TestDataCollector,
        TestFirebaseSync,
        TestIntegration,
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    result = run_tests()
    
    # Exit with error code if tests failed
    sys.exit(0 if result.wasSuccessful() else 1)