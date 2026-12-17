# Technical Documentation
## Zero Waste Initiative - AI Enhanced System

---

## 1. System Architecture Overview

### 1.1 Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ZERO WASTE AI SYSTEM                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐             │
│  │   Web App    │    │  Firebase    │    │  AI Pipeline │             │
│  │  (Frontend)  │◀──▶│  Realtime DB │◀──▶│  (Backend)   │             │
│  └──────────────┘    └──────────────┘    └──────┬───────┘             │
│                                                  │                      │
│                    ┌─────────────────────────────┼─────────────────┐  │
│                    │         AI MODELS           │                 │  │
│                    │  ┌──────────────────────┐   │                 │  │
│                    │  │ Waste Classifier     │   │  TensorFlow.js  │  │
│                    │  │ (MobileNetV2 + Head) │──▶│  (Browser)      │  │
│                    │  └──────────────────────┘   │                 │  │
│                    │  ┌──────────────────────┐   │                 │  │
│                    │  │ Trend Predictor      │   │                 │  │
│                    │  │ (LSTM + Prophet)     │   │                 │  │
│                    │  └──────────────────────┘   │                 │  │
│                    │  ┌──────────────────────┐   │                 │  │
│                    │  │ Recommendation Engine│   │                 │  │
│                    │  │ (Rules + CF)         │   │                 │  │
│                    │  └──────────────────────┘   │                 │  │
│                    │  ┌──────────────────────┐   │                 │  │
│                    │  │ Anomaly Detector     │   │                 │  │
│                    │  │ (IF + LOF + Rules)   │   │                 │  │
│                    │  └──────────────────────┘   │                 │  │
│                    └─────────────────────────────┘                 │  │
│                                                  │                  │  │
│                    ┌─────────────────────────────┼─────────────────┘  │
│                    │      FASTAPI SERVER       │                     │
│                    │  ┌────────────────────┐  │                     │
│                    │  │ REST Endpoints     │  │                     │
│                    │  │ /classify-waste    │  │                     │
│                    │  │ /predict-trends    │  │                     │
│                    │  │ /recommendations   │  │                     │
│                    │  │ /detect-anomalies  │  │                     │
│                    │  └────────────────────┘  │                     │
│                    └──────────────────────────┘                     │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Data Flow

1. **Data Entry**: Teachers log waste activities in web app → Firebase
2. **Data Export**: AI pipeline fetches data from Firebase / local files
3. **Preprocessing**: Clean, engineer features, create sequences
4. **Training**: Models trained on historical data
5. **Inference**: Models predict/classify/detect on new data
6. **Sync**: Results pushed back to Firebase as AI insights
7. **Display**: Web app shows AI insights in new "AI Insights" tab

---

## 2. AI Models Technical Specifications

### 2.1 Waste Classifier (`src/ai_models/waste_classifier.py`)

#### Architecture
```
Input: 224×224×3 RGB Image
│
├─ MobileNetV2 (pre-trained on ImageNet, frozen initially)
│   └─ Output: 7×7×1280 feature map
│
├─ GlobalAveragePooling2D
├─ BatchNormalization
├─ Dropout(0.3)
├─ Dense(256, relu)
├─ BatchNormalization
├─ Dropout(0.15)
└─ Dense(10, softmax) → 10 waste classes
```

#### Classes (10)
| Index | Class | Description |
|-------|-------|-------------|
| 0 | PET_Bottles | PET — Bottles (water, soda, juice) |
| 1 | HDPE_Containers_Cans | HDPE — Containers/Cans (milk jugs, detergent) |
| 2 | LDPE_Bags_Wrappers | LDPE — Bags & Wrappers (plastic bags, cling film) |
| 3 | PP_Caps_Containers | PP — Caps & Containers (bottle caps, yogurt cups) |
| 4 | PVC | PVC (pipes, vinyl packaging) |
| 5 | Mixed_Plastic | Mixed Plastic (unidentifiable) |
| 6 | Multi_layer_Packaging | Multi-layer (chip packets, tetra packs) |
| 7 | Organic_Waste | Organic (food scraps, garden waste) |
| 8 | Metal_Waste | Metal (cans, foil, caps) |
| 9 | Other | Uncategorized waste |

#### Training Configuration
- **Phase 1 (Frozen)**: 10 epochs, LR=1e-3, Adam optimizer
- **Phase 2 (Fine-tune)**: 10 epochs, LR=1e-5, unfreeze top 50 layers
- **Augmentation**: Rotation(20°), Shift(0.2), Shear(0.15), Zoom(0.2), Flip, Brightness(0.8-1.2)
- **Callbacks**: ModelCheckpoint, EarlyStopping(patience=5), ReduceLROnPlateau(factor=0.5)
- **Loss**: Categorical Crossentropy
- **Metrics**: Accuracy, Top-3 Accuracy

#### Inference
- **Input**: Base64 encoded image or file upload
- **Output**: Top-3 predictions with confidence scores
- **TensorFlow.js**: Exported for browser inference (~12 MB)

---

### 2.2 Trend Predictor (`src/ai_models/trend_predictor.py`)

#### LSTM Model Architecture
```
Input: (batch, sequence_length=14, features=4)
│
├─ LSTM(128, return_sequences=True, dropout=0.2)
├─ LSTM(64, return_sequences=False, dropout=0.2)
├─ Dense(64, relu)
├─ Dropout(0.3)
├─ Dense(32, relu)
└─ Dense(horizon × features) → Reshape(horizon, features)
```

#### Prophet Model Configuration
```python
Prophet(
    daily_seasonality=True,
    weekly_seasonality=True,
    yearly_seasonality=(data > 365 days),
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0
)
```

#### Features (4 waste types)
1. **plastic** - Plastic waste collected (kg/day)
2. **organic** - Organic waste composted (kg/day)
3. **metal** - Metal waste segregated (kg/day)
4. **plastic_recycled** - Plastic sent for recycling (kg/day)

#### Horizons
- **7-day**: Short-term operational planning
- **30-day**: Monthly strategic planning

#### Sequence Creation
- Input: 14 days of history
- Output: Next 7 or 30 days
- Sliding window approach

---

### 2.3 Recommendation Engine (`src/ai_models/recommendation_engine.py`)

#### Recommendation Types
1. **Activity Suggestion** - Waste activities based on composition gaps
2. **Badge Strategy** - Next badge to target based on progress
3. **Reward Optimization** - When/how to redeem rewards
4. **Waste Reduction** - Source reduction strategies
5. **Peer Comparison** - Learn from better-performing classes

#### Priority Scoring
- **Priority 1 (High)**: Immediate action needed, high impact
- **Priority 2 (Medium)**: Important but not urgent
- **Priority 3 (Low)**: Nice to have, long-term

#### Confidence Calculation
- Based on data availability, historical patterns, rule certainty
- Range: 0.5 - 0.95

#### Class Multipliers (CBSE Aligned)
| Class | Multiplier | Bonus |
|-------|------------|-------|
| VI | 1.30 | +30% |
| VII | 1.25 | +25% |
| VIII | 1.20 | +20% |
| IX | 1.15 | +15% |
| X | 1.10 | +10% |
| XI | 1.05 | +5% |
| XII | 1.00 | Base |

#### Badge Requirements
| Badge | Metric | Target | Multiplier Bonus |
|-------|--------|--------|------------------|
| Eco Beginner | entryCount | 5 | +5% |
| Recycling Expert | plasticRecycled | 150 kg | +5% |
| Compost Champion | organic | 150 kg | +5% |
| Plastic Guardian | plastic | 300 kg | +5% |
| Eco Champion | lifetimePoints | 3,000 | +5% |
| Zero-Waste Leader | lifetimePoints | 6,000 | +5% |

---

### 2.4 Anomaly Detector (`src/ai_models/anomaly_detector.py`)

#### Detection Methods

| Method | Algorithm | Purpose |
|--------|-----------|---------|
| Statistical | Z-score (threshold=3.0) | Univariate outliers |
| Statistical | IQR (multiplier=1.5) | Robust outlier detection |
| Isolation Forest | Ensemble of random trees | Multivariate anomalies |
| Local Outlier Factor | Density-based | Local density anomalies |
| Rule-Based | Domain logic | Data consistency, temporal |

#### Anomaly Types
| Type | Description | Severity |
|------|-------------|----------|
| spike | Unusually high value | High/Medium |
| drop | Unusually low value | Medium |
| pattern_break | Multivariate pattern deviation | High/Medium |
| duplicate | Suspected duplicate entry | Medium |
| inconsistent | Internal calculation mismatch | High |
| out_of_hours | Logged outside school hours | Low |
| unusual_combo | Rare waste type combination | Low |

#### Severity Levels
- **Critical**: Immediate investigation required
- **High**: Review within 24 hours
- **Medium**: Review within week
- **Low**: Informational, periodic review

#### Training
- Minimum 20 clean samples required
- Contamination parameter: 0.05 (5% expected anomalies)
- Automatic baseline computation per class and entry type

---

## 3. Data Pipeline

### 3.1 Data Collection (`src/data/data_collector.py`)

#### Firebase Collector
```python
FirebaseDataCollector(
    database_url="https://zero-waste-initiative-default-rtdb.firebaseio.com",
    api_key="AIzaSyCByB3eoC_m8_jAfhtUmVQBmjfkM2193BU"
)

# Methods:
# - get_school_data(school_mobile)
# - get_all_schools()
# - export_school_data(school_mobile, output_dir)
```

#### Local Collector (Development)
```python
LocalDataCollector(data_dir)

# Methods:
# - create_sample_dataset(n_entries, n_schools, output_dir)
# Generates realistic synthetic data matching ZWI schema
```

### 3.2 Data Preprocessing (`src/data/preprocessor.py`)

#### WasteDataPreprocessor
```python
# Cleaning:
clean_entries(df) → Removes invalid dates, clips negative values, adds derived features

# Derived Features:
- total_waste_kg = plastic + organic + metal
- pts_per_kg = finalScore / total_waste_kg
- waste_type_ratios (plastic/organic/metal)
- class_multiplier (from CBSE table)
- time features (hour, day_of_week, is_weekend, month)
- entry_type_encoded, class_section_encoded

# Classification Prep:
prepare_classification_data(df) → X_train, X_val, X_test, y_train, y_val, y_test
- Stratified 70/15/15 split
- StandardScaler on features
- Class weights computed

# Regression Prep:
prepare_regression_data(df) → Points prediction

# Time Series Prep:
prepare_time_series_data(df) → Sequences for LSTM
- Daily aggregation by waste type
- Continuous date range (fill missing with 0)
- MinMaxScaler per waste type
- Sliding window sequences (seq_len=14, horizons=[7,30])
```

#### ImageDataPreprocessor
```python
create_generators(data_dir, validation_split=0.2)
- Training: Full augmentation
- Validation: Rescale only
- Flow from directory with class subdirectories
```

---

## 4. Integration Layer

### 4.1 Firebase Sync (`src/integration/firebase_sync.py`)

#### FirebaseAISync
```python
# Push methods:
push_ai_insights(school_mobile, insights)
push_waste_predictions(school_mobile, predictions, horizon, method)
push_anomalies(school_mobile, anomalies)
push_recommendations(school_mobile, class_recommendations)
push_school_insights(school_mobile, insights)
sync_all_ai_outputs(school_mobile, ai_outputs)

# Data structure in Firebase:
/shared/schools/{mobile}/
  ├── ai-insights/          # General insights
  ├── ai-predictions/       # Forecasts by horizon
  ├── ai-anomalies/         # Detected anomalies
  ├── ai-recommendations/   # Per-class recommendations
  └── ai-school-insights/   # School-wide strategy
```

### 4.2 API Server (`src/integration/api_server.py`)

#### Endpoints

| Endpoint | Method | Request | Response |
|----------|--------|---------|----------|
| `/health` | GET | - | Model status |
| `/api/v1/classify-waste` | POST | multipart/form-data (file) | Top-3 predictions |
| `/api/v1/classify-waste-base64` | POST | JSON (base64 image) | Top-3 predictions |
| `/api/v1/predict-trends` | POST | JSON (horizon, method) | Per-waste-type forecasts |
| `/api/v1/recommendations` | POST | JSON (class, school, all classes) | Prioritized recommendations |
| `/api/v1/detect-anomalies` | POST | JSON (entries) | Anomalies with severity |
| `/api/v1/model-info` | GET | - | Model specifications |
| `/api/v1/classes` | GET | - | Waste class definitions |

#### CORS Configuration
```python
allow_origins=["*"]  # Configure for production
allow_credentials=True
allow_methods=["*"]
allow_headers=["*"]
```

### 4.3 Web Integration (`src/integration/web_integration.js`)

#### ZeroWasteAI Module
```javascript
// Auto-initialization on DOM ready
ZeroWasteAI.init()

// Features:
- classifyWaste() - Camera/upload → API → Display results
- predictTrends() - Horizon/method selection → Charts
- getRecommendations() - Current class context → Action cards
- detectAnomalies() - Recent entries → Alert panel
- renderAIInsightsPage() - Full AI dashboard

// Integration points:
- Adds "🤖 AI Insights" to sidebar navigation
- Hooks into window.navigate for tab switching
- Uses window.state, window.schoolTotals, window.computeAllStats
- Shows toast notifications via window.showToast
```

---

## 5. Model Export & Deployment

### 5.1 TensorFlow.js Export
```python
# Waste Classifier
export_for_web(model_path, export_dir, model_type='tensorflow')
# Creates: model.json, group1-shard*.bin, metadata.json
```

### 5.2 Model Cards
```python
create_model_card(
    model_name, description, training_data, metrics,
    intended_use, limitations, ethical_considerations, save_path
)
# Generates: Markdown model card following Google Model Card Toolkit
```

### 5.3 Evaluation Utilities
```python
evaluate_classification(y_true, y_pred, y_prob, class_names)
evaluate_regression(y_true, y_pred)
plot_training_history(history, save_path)
plot_confusion_matrix(cm, class_names, save_path, normalize)
plot_regression_results(y_true, y_pred, save_path)
plot_time_series_forecast(historical, forecast, dates, ci, save_path)
```

---

## 6. Configuration

### 6.1 Environment Variables
```bash
# Firebase
FIREBASE_DATABASE_URL=https://zero-waste-initiative-default-rtdb.firebaseio.com
FIREBASE_API_KEY=AIzaSyCByB3eoC_m8_jAfhtUmVQBmjfkM2193BU

# API Server
API_HOST=0.0.0.0
API_PORT=8000

# Model Paths
WASTE_CLASSIFIER_PATH=assets/model_weights/waste_classifier.keras
TREND_MODEL_DIR=assets/model_weights/trend_predictor
ANOMALY_MODEL_DIR=assets/model_weights/anomaly_detector
```

### 6.2 Requirements
```txt
# Core ML
tensorflow>=2.15.0
torch>=2.2.0
scikit-learn>=1.3.0

# Time Series
prophet>=1.1.5

# Web
fastapi>=0.104.0
uvicorn>=0.24.0

# Data
pandas>=2.1.0
numpy>=1.24.0
requests>=2.31.0

# Export
tensorflowjs>=4.20.0

# Viz
matplotlib>=3.8.0
seaborn>=0.13.0
```

---

## 7. Testing

### 7.1 Test Suite (`tests/test_ai_models.py`)

#### Test Classes
- `TestWasteClassifier` - Class names, model building, data generators
- `TestTrendPredictor` - Synthetic data, predictor init, data prep, sequences
- `TestRecommendationEngine` - Profile analysis, rec generation, school insights
- `TestAnomalyDetector` - Init, sample data, features, rule-based, consistency
- `TestDataPreprocessor` - Entry cleaning, classification prep
- `TestModelUtils` - Classification/regression eval, model manager
- `TestDataCollector` - Local collector, sample dataset creation
- `TestFirebaseSync` - Insights generation
- `TestIntegration` - Full pipeline mock

#### Running Tests
```bash
python -m tests.test_ai_models
# Or with pytest:
pytest tests/ -v
```

---

## 8. CLI Interface (`src/main.py`)

### Commands
```bash
# Train all models
python main.py train

# Evaluate all models
python main.py evaluate

# Export for web
python main.py export

# Start API server
python main.py serve --host 0.0.0.0 --port 8000 --reload

# Run demo
python main.py demo

# Create submission package
python main.py package

# Individual model commands
python main.py model classifier train
python main.py model trend predict --horizon 7
python main.py model anomaly demo
```

---

## 9. Notebooks

### 9.1 Data Exploration (`notebooks/01_data_exploration.ipynb`)
- Load and visualize waste entry data
- Waste composition analysis
- Temporal patterns
- Class performance comparison
- Correlation analysis

### 9.2 Model Training (`notebooks/02_model_training.ipynb`)
- Waste classifier training with callbacks
- Trend predictor training (LSTM + Prophet)
- Hyperparameter tuning
- Training curve visualization

### 9.3 Evaluation (`notebooks/03_evaluation.ipynb`)
- Classification metrics and confusion matrices
- Forecasting accuracy by horizon
- Anomaly detection precision/recall
- Recommendation relevance scoring
- Model comparison

### 9.4 Deployment (`notebooks/04_deployment.ipynb`)
- TensorFlow.js export and testing
- API server startup and endpoint testing
- Web integration verification
- Performance benchmarking
- Submission package creation

---

## 10. File Structure Summary

```
AI_Project_Class11/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py
│   ├── ai_models/
│   │   ├── waste_classifier.py
│   │   ├── trend_predictor.py
│   │   ├── recommendation_engine.py
│   │   ├── anomaly_detector.py
│   │   └── model_utils.py
│   ├── data/
│   │   ├── data_collector.py
│   │   └── preprocessor.py
│   └── integration/
│       ├── firebase_sync.py
│       ├── api_server.py
│       └── web_integration.js
├── docs/
│   ├── PROJECT_REPORT.md
│   ├── TECHNICAL_DOCS.md
│   ├── USER_GUIDE.md
│   └── ETHICS_STATEMENT.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_deployment.ipynb
├── tests/
│   └── test_ai_models.py
└── assets/
    ├── datasets/
    │   ├── local/
    │   ├── processed/
    │   └── waste_classification/
    └── model_weights/
        ├── waste_classifier.keras
        ├── trend_predictor/
        ├── anomaly_detector/
        └── tfjs/
```

---

## 11. Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2025-12-16 | Initial release with all 4 AI models, API, web integration |

---

*Technical Documentation for Zero Waste Initiative AI Enhancement*
*Class 11 AI Project (CBSE 417) - Academic Year 2025-26*