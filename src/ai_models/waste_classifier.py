"""
Waste Classification Model for Zero Waste Initiative
Class 11 AI Project - CBSE 417

This module implements a CNN-based waste classifier using transfer learning
with MobileNetV2. It classifies waste into categories aligned with the
Zero Waste Initiative's plastic types and waste categories.

Categories:
- PET — Bottles
- HDPE — Containers/Cans
- LDPE — Bags & Wrappers
- PP — Caps & Containers
- PVC
- Mixed Plastic
- Multi-layer Packaging
- Organic Waste
- Metal Waste
- Other

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_INITIAL = 10
EPOCHS_FINE_TUNE = 10
LEARNING_RATE_INITIAL = 1e-3
LEARNING_RATE_FINE_TUNE = 1e-5
NUM_CLASSES = 10

# Class names matching Zero Waste Initiative
CLASS_NAMES = [
    'PET_Bottles',
    'HDPE_Containers_Cans',
    'LDPE_Bags_Wrappers',
    'PP_Caps_Containers',
    'PVC',
    'Mixed_Plastic',
    'Multi_layer_Packaging',
    'Organic_Waste',
    'Metal_Waste',
    'Other'
]

# Class descriptions for UI
CLASS_DESCRIPTIONS = {
    'PET_Bottles': 'PET — Bottles (water, soda, juice bottles)',
    'HDPE_Containers_Cans': 'HDPE — Containers/Cans (milk jugs, detergent bottles)',
    'LDPE_Bags_Wrappers': 'LDPE — Bags & Wrappers (plastic bags, cling film)',
    'PP_Caps_Containers': 'PP — Caps & Containers (bottle caps, yogurt cups)',
    'PVC': 'PVC (pipes, vinyl packaging)',
    'Mixed_Plastic': 'Mixed Plastic (unidentifiable mixed plastics)',
    'Multi_layer_Packaging': 'Multi-layer Packaging (chip packets, tetra packs)',
    'Organic_Waste': 'Organic Waste (food scraps, garden waste)',
    'Metal_Waste': 'Metal Waste (cans, foil, caps)',
    'Other': 'Other (uncategorized waste)'
}


def create_data_generators(
    data_dir: str,
    validation_split: float = 0.2,
    seed: int = 42
) -> Tuple[ImageDataGenerator, ImageDataGenerator]:
    """
    Create training and validation data generators with augmentation.
    
    Args:
        data_dir: Path to directory with class subdirectories
        validation_split: Fraction of data for validation
        seed: Random seed for reproducibility
        
    Returns:
        train_generator, validation_generator
    """
    
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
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
    
    # Validation data generator (no augmentation, only rescaling)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=seed,
        shuffle=True,
        classes=CLASS_NAMES
    )
    
    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=seed,
        shuffle=False,
        classes=CLASS_NAMES
    )
    
    return train_generator, val_generator


def build_model(
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
    fine_tune_at: int = 100
) -> Model:
    """
    Build waste classification model using MobileNetV2 transfer learning.
    
    Args:
        num_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
        fine_tune_at: Layer index to start fine-tuning from
        
    Returns:
        Compiled Keras model
    """
    
    # Load pre-trained MobileNetV2 without top layers
    base_model = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Build custom head
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    
    # Compile for initial training
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE_INITIAL),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_3_accuracy']
    )
    
    return model, base_model, fine_tune_at


def unfreeze_for_fine_tuning(model: Model, base_model: Model, fine_tune_at: int):
    """Unfreeze top layers of base model for fine-tuning."""
    base_model.trainable = True
    
    # Freeze all layers before fine_tune_at
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE_FINE_TUNE),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_3_accuracy']
    )


def get_callbacks(model_path: str, patience: int = 5) -> List[callbacks.Callback]:
    """Get training callbacks."""
    return [
        callbacks.ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.CSVLogger(
            model_path.replace('.keras', '_training_log.csv'),
            append=True
        )
    ]


def train_model(
    data_dir: str,
    model_save_path: str = 'assets/model_weights/waste_classifier.keras',
    epochs_initial: int = EPOCHS_INITIAL,
    epochs_fine_tune: int = EPOCHS_FINE_TUNE
) -> Dict:
    """
    Complete training pipeline: initial training + fine-tuning.
    
    Args:
        data_dir: Path to training data directory
        model_save_path: Path to save best model
        epochs_initial: Epochs for initial training (frozen base)
        epochs_fine_tune: Epochs for fine-tuning
        
    Returns:
        Training history dictionary
    """
    
    print("=" * 60)
    print("WASTE CLASSIFIER TRAINING PIPELINE")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print(f"Model save path: {model_save_path}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print()
    
    # Create data generators
    print("Creating data generators...")
    train_gen, val_gen = create_data_generators(data_dir)
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Classes found: {list(train_gen.class_indices.keys())}")
    print()
    
    # Build model
    print("Building model...")
    model, base_model, fine_tune_at = build_model()
    model.summary()
    print()
    
    # Ensure save directory exists
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Get callbacks
    callbacks_list = get_callbacks(model_save_path)
    
    # Phase 1: Train with frozen base
    print("=" * 60)
    print(f"PHASE 1: INITIAL TRAINING ({epochs_initial} epochs)")
    print("=" * 60)
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_initial,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Phase 2: Fine-tuning
    print("=" * 60)
    print(f"PHASE 2: FINE-TUNING ({epochs_fine_tune} epochs)")
    print("=" * 60)
    unfreeze_for_fine_tuning(model, base_model, fine_tune_at)
    
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_initial + epochs_fine_tune,
        initial_epoch=epochs_initial,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Combine histories
    combined_history = {}
    for key in history1.history.keys():
        combined_history[key] = history1.history[key] + history2.history[key]
    
    # Save final model
    final_model_path = model_save_path.replace('.keras', '_final.keras')
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Save class names for inference
    class_names_path = model_save_path.replace('.keras', '_classes.json')
    with open(class_names_path, 'w') as f:
        json.dump(CLASS_NAMES, f)
    
    return combined_history


def evaluate_model(
    model_path: str,
    data_dir: str
) -> Dict:
    """
    Evaluate trained model on validation set.
    
    Args:
        model_path: Path to saved model
        data_dir: Path to data directory
        
    Returns:
        Evaluation metrics dictionary
    """
    
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Load class names
    class_names_path = model_path.replace('.keras', '_classes.json')
    if os.path.exists(class_names_path):
        with open(class_names_path, 'r') as f:
            class_names = json.load(f)
    else:
        class_names = CLASS_NAMES
    
    # Create validation generator
    _, val_gen = create_data_generators(data_dir)
    
    # Evaluate
    print("Evaluating on validation set...")
    results = model.evaluate(val_gen, verbose=1)
    
    metrics = {
        'loss': results[0],
        'accuracy': results[1],
        'top_3_accuracy': results[2]
    }
    
    print(f"\nValidation Loss: {metrics['loss']:.4f}")
    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    print(f"Top-3 Accuracy: {metrics['top_3_accuracy']:.4f}")
    
    # Detailed predictions
    print("\nGenerating detailed predictions...")
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes
    
    # Classification report
    print("\nClassification Report:")
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True
    )
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Greens',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix - Waste Classification')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    cm_path = model_path.replace('.keras', '_confusion_matrix.png')
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to: {cm_path}")
    plt.close()
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for i, name in enumerate(class_names):
        class_acc = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
        print(f"  {name}: {class_acc:.4f} ({cm[i, i]}/{cm[i, :].sum()})")
    
    metrics['classification_report'] = report
    metrics['confusion_matrix'] = cm.tolist()
    metrics['per_class_accuracy'] = {
        name: cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
        for i, name in enumerate(class_names)
    }
    
    return metrics


def predict_single_image(
    model_path: str,
    image_path: str,
    top_k: int = 3
) -> List[Dict]:
    """
    Predict waste class for a single image.
    
    Args:
        model_path: Path to saved model
        image_path: Path to input image
        top_k: Number of top predictions to return
        
    Returns:
        List of predictions with class, confidence, description
    """
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Load class names
    class_names_path = model_path.replace('.keras', '_classes.json')
    if os.path.exists(class_names_path):
        with open(class_names_path, 'r') as f:
            class_names = json.load(f)
    else:
        class_names = CLASS_NAMES
    
    # Load and preprocess image
    img = keras.utils.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    # Predict
    predictions = model.predict(img_array, verbose=0)[0]
    
    # Get top-k
    top_indices = np.argsort(predictions)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            'class': class_names[idx],
            'confidence': float(predictions[idx]),
            'description': CLASS_DESCRIPTIONS.get(class_names[idx], '')
        })
    
    return results


def export_for_web(model_path: str, export_dir: str = 'assets/model_weights/tfjs'):
    """
    Export model to TensorFlow.js format for browser inference.
    
    Args:
        model_path: Path to saved Keras model
        export_dir: Directory to save TF.js model
    """
    import tensorflowjs as tfjs
    
    print(f"Exporting model to TensorFlow.js format...")
    model = keras.models.load_model(model_path)
    tfjs.converters.save_keras_model(model, export_dir)
    print(f"Model exported to: {export_dir}")
    
    # Also save class names for web
    class_names_path = model_path.replace('.keras', '_classes.json')
    if os.path.exists(class_names_path):
        import shutil
        shutil.copy(class_names_path, os.path.join(export_dir, 'classes.json'))


def main():
    parser = argparse.ArgumentParser(description='Waste Classifier Training & Inference')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate the model')
    parser.add_argument('--predict', type=str, help='Predict on single image')
    parser.add_argument('--export-tfjs', action='store_true', help='Export to TensorFlow.js')
    parser.add_argument('--data-dir', type=str, default='assets/datasets/waste_classification',
                        help='Path to training data directory')
    parser.add_argument('--model-path', type=str, default='assets/model_weights/waste_classifier.keras',
                        help='Path to model file')
    parser.add_argument('--epochs-initial', type=int, default=EPOCHS_INITIAL,
                        help='Initial training epochs')
    parser.add_argument('--epochs-fine-tune', type=int, default=EPOCHS_FINE_TUNE,
                        help='Fine-tuning epochs')
    
    args = parser.parse_args()
    
    if args.train:
        history = train_model(
            args.data_dir,
            args.model_path,
            args.epochs_initial,
            args.epochs_fine_tune
        )
        print("\nTraining completed!")
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history['accuracy'], label='Train')
        plt.plot(history['val_accuracy'], label='Val')
        plt.title('Accuracy')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history['loss'], label='Train')
        plt.plot(history['val_loss'], label='Val')
        plt.title('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(args.model_path.replace('.keras', '_training_curves.png'), dpi=150)
        print("Training curves saved.")
    
    if args.evaluate:
        metrics = evaluate_model(args.model_path, args.data_dir)
        print("\nEvaluation completed!")
    
    if args.predict:
        results = predict_single_image(args.model_path, args.predict)
        print(f"\nPredictions for {args.predict}:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['class']}: {r['confidence']:.2%} - {r['description']}")
    
    if args.export_tfjs:
        export_for_web(args.model_path)
        print("TF.js export completed!")
    
    if not any([args.train, args.evaluate, args.predict, args.export_tfjs]):
        parser.print_help()


if __name__ == '__main__':
    main()