"""
Main Entry Point for Zero Waste Initiative AI
Class 11 AI Project - CBSE 417

Unified CLI for training, evaluation, and deployment of all AI models.

Author: Class 11 AI Project Team
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def run_command(cmd: List[str], cwd: str = None) -> int:
    """Run a command and return exit code."""
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode


def train_all_models(args):
    """Train all AI models in sequence."""
    print("=" * 60)
    print("TRAINING ALL AI MODELS")
    print("=" * 60)
    
    # 1. Create sample data if needed
    data_dir = Path('assets/datasets/local')
    if not (data_dir / 'entries_cleaned.json').exists():
        print("\n1. Creating sample dataset...")
        from data.data_collector import LocalDataCollector
        collector = LocalDataCollector()
        collector.create_sample_dataset(n_entries=1000, n_schools=3)
    
    # 2. Preprocess data
    print("\n2. Preprocessing data...")
    from data.preprocessor import WasteDataPreprocessor
    preprocessor = WasteDataPreprocessor()
    
    # Find latest entries file
    entries_files = list(data_dir.glob('all_entries_*.json'))
    if entries_files:
        latest_entries = max(entries_files, key=lambda f: f.stat().st_mtime)
        df = preprocessor.load_entries(str(latest_entries))
        df_clean = preprocessor.clean_entries(df)
        
        # Save cleaned data
        output_dir = Path('assets/datasets/processed')
        output_dir.mkdir(parents=True, exist_ok=True)
        df_clean.to_json(output_dir / 'entries_cleaned.json', orient='records', date_format='iso')
        print(f"Cleaned data saved: {output_dir / 'entries_cleaned.json'}")
    
    # 3. Train waste classifier (if images available)
    print("\n3. Waste Classifier - checking for images...")
    image_dir = Path('assets/datasets/waste_classification')
    if image_dir.exists() and any(image_dir.iterdir()):
        print("Training waste classifier...")
        run_command([
            sys.executable, '-m', 'ai_models.waste_classifier',
            '--train', '--data-dir', str(image_dir),
            '--epochs-initial', '10', '--epochs-fine-tune', '10'
        ])
    else:
        print("No waste images found. Skipping classifier training.")
        print("Add images to assets/datasets/waste_classification/<class_name>/ to train.")
    
    # 4. Train trend predictor
    print("\n4. Training trend predictor...")
    run_command([
        sys.executable, '-m', 'ai_models.trend_predictor',
        '--train', '--synthetic', '--days', '365',
        '--epochs', '50'
    ])
    
    # 5. Train anomaly detector (uses same entries data)
    print("\n5. Training anomaly detector...")
    run_command([
        sys.executable, '-m', 'ai_models.anomaly_detector',
        '--demo'
    ])
    
    print("\n" + "=" * 60)
    print("ALL MODELS TRAINED SUCCESSFULLY!")
    print("=" * 60)


def evaluate_all_models(args):
    """Evaluate all trained models."""
    print("=" * 60)
    print("EVALUATING ALL MODELS")
    print("=" * 60)
    
    # Evaluate waste classifier
    model_path = 'assets/model_weights/waste_classifier.keras'
    if Path(model_path).exists():
        print("\n1. Evaluating waste classifier...")
        run_command([
            sys.executable, '-m', 'ai_models.waste_classifier',
            '--evaluate', '--data-dir', 'assets/datasets/waste_classification',
            '--model-path', model_path
        ])
    else:
        print("\n1. Waste classifier model not found, skipping evaluation.")
    
    # Evaluate trend predictor
    print("\n2. Evaluating trend predictor...")
    run_command([
        sys.executable, '-m', 'ai_models.trend_predictor',
        '--evaluate', '--synthetic', '--days', '365'
    ])
    
    # Evaluate anomaly detector
    print("\n3. Evaluating anomaly detector...")
    run_command([
        sys.executable, '-m', 'ai_models.anomaly_detector',
        '--demo'
    ])
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE!")
    print("=" * 60)


def export_models(args):
    """Export models for web deployment."""
    print("=" * 60)
    print("EXPORTING MODELS FOR WEB DEPLOYMENT")
    print("=" * 60)
    
    # Export waste classifier to TensorFlow.js
    model_path = 'assets/model_weights/waste_classifier.keras'
    if Path(model_path).exists():
        print("\nExporting waste classifier to TensorFlow.js...")
        run_command([
            sys.executable, '-m', 'ai_models.waste_classifier',
            '--export-tfjs', '--model-path', model_path
        ])
    else:
        print("Waste classifier not found, skipping TF.js export.")
    
    print("\n" + "=" * 60)
    print("EXPORT COMPLETE!")
    print("=" * 60)


def start_api_server(args):
    """Start the FastAPI server."""
    print("=" * 60)
    print("STARTING AI API SERVER")
    print("=" * 60)
    
    run_command([
        sys.executable, '-m', 'integration.api_server',
        '--host', args.host,
        '--port', str(args.port),
        '--reload' if args.reload else ''
    ])


def run_demo(args):
    """Run interactive demo of all AI features."""
    print("=" * 60)
    print("RUNNING AI DEMO")
    print("=" * 60)
    
    # Run each model's demo
    print("\n1. Recommendation Engine Demo:")
    run_command([sys.executable, '-m', 'ai_models.recommendation_engine', '--demo'])
    
    print("\n2. Anomaly Detector Demo:")
    run_command([sys.executable, '-m', 'ai_models.anomaly_detector', '--demo'])
    
    print("\n3. Trend Predictor Demo:")
    run_command([sys.executable, '-m', 'ai_models.trend_predictor', '--predict', '7', '--method', 'both', '--synthetic'])
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)


def create_submission_package(args):
    """Create submission package for Class 11 AI Project."""
    print("=" * 60)
    print("CREATING SUBMISSION PACKAGE")
    print("=" * 60)
    
    import zipfile
    from datetime import datetime
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    zip_name = f'ZeroWasteAI_Class11_Submission_{timestamp}.zip'
    
    # Files to include
    include_patterns = [
        'README.md',
        'requirements.txt',
        'src/**/*.py',
        'docs/**/*.md',
        'notebooks/**/*.ipynb',
        'assets/model_weights/**/*.keras',
        'assets/model_weights/**/*.pkl',
        'assets/model_weights/**/*.json',
        'assets/model_weights/tfjs/**/*',
    ]
    
    exclude_patterns = [
        '__pycache__',
        '*.pyc',
        '.git',
        '.venv',
        'venv',
        'env',
        '*.log',
        '.DS_Store',
    ]
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for pattern in include_patterns:
            for file_path in Path('.').rglob(pattern.replace('**/', '')):
                if file_path.is_file():
                    # Check excludes
                    excluded = False
                    for exc in exclude_patterns:
                        if exc in str(file_path):
                            excluded = True
                            break
                    if not excluded:
                        arcname = file_path.relative_to('.')
                        zipf.write(file_path, arcname)
                        print(f"  Added: {arcname}")
    
    print(f"\nSubmission package created: {zip_name}")
    print(f"Size: {Path(zip_name).stat().st_size / 1024 / 1024:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description='Zero Waste Initiative AI - Class 11 Project',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train              # Train all models
  python main.py evaluate           # Evaluate all models
  python main.py export             # Export for web deployment
  python main.py serve              # Start API server
  python main.py demo               # Run interactive demo
  python main.py package            # Create submission zip
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train all models')
    train_parser.add_argument('--skip-data', action='store_true', help='Skip data creation')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate all models')
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export models for web')
    
    # Serve command
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', default='0.0.0.0', help='Host')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port')
    serve_parser.add_argument('--reload', action='store_true', help='Auto-reload')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run interactive demo')
    
    # Package command
    package_parser = subparsers.add_parser('package', help='Create submission package')
    
    # Individual model commands
    model_parser = subparsers.add_parser('model', help='Individual model commands')
    model_parser.add_argument('model', choices=['classifier', 'trend', 'recommend', 'anomaly'], help='Model name')
    model_parser.add_argument('action', choices=['train', 'eval', 'predict', 'demo'], help='Action')
    model_parser.add_argument('--args', nargs=argparse.REMAINDER, help='Additional arguments')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Route to appropriate function
    if args.command == 'train':
        train_all_models(args)
    elif args.command == 'evaluate':
        evaluate_all_models(args)
    elif args.command == 'export':
        export_models(args)
    elif args.command == 'serve':
        start_api_server(args)
    elif args.command == 'demo':
        run_demo(args)
    elif args.command == 'package':
        create_submission_package(args)
    elif args.command == 'model':
        # Pass through to individual model module
        module_map = {
            'classifier': 'ai_models.waste_classifier',
            'trend': 'ai_models.trend_predictor',
            'recommend': 'ai_models.recommendation_engine',
            'anomaly': 'ai_models.anomaly_detector'
        }
        module = module_map[args.model]
        cmd = [sys.executable, '-m', module, args.action] + (args.args or [])
        run_command(cmd)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()