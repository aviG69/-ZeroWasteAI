"""
Anomaly Detection for Zero Waste Initiative
Class 11 AI Project - CBSE 417

This module implements anomaly detection to identify unusual patterns
in waste logging data - potential data entry errors, suspicious spikes,
or genuinely exceptional events that need attention.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from scipy import stats


class AnomalyType(Enum):
    SPIKE = "spike"                    # Unusually high value
    DROP = "drop"                      # Unusually low value
    PATTERN_BREAK = "pattern_break"    # Breaks established pattern
    DUPLICATE = "duplicate"            # Suspected duplicate entry
    INCONSISTENT = "inconsistent"      # Internally inconsistent
    OUT_OF_HOURS = "out_of_hours"      # Logged outside school hours
    UNUSUAL_COMBO = "unusual_combo"    # Unusual waste type combination


class Severity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Anomaly:
    """Detected anomaly with details."""
    entry_id: str
    anomaly_type: str
    severity: str
    title: str
    description: str
    affected_fields: List[str]
    expected_range: Tuple[float, float]
    actual_value: float
    confidence: float
    suggested_action: str
    timestamp: str
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['anomaly_type'] = self.anomaly_type.value if isinstance(self.anomaly_type, AnomalyType) else self.anomaly_type
        d['severity'] = self.severity.value if isinstance(self.severity, Severity) else self.severity
        return d


class WasteAnomalyDetector:
    """
    Multi-method anomaly detection for waste management entries.
    
    Uses:
    1. Statistical thresholds (z-score, IQR)
    2. Isolation Forest for multivariate anomalies
    3. Local Outlier Factor for density-based detection
    4. Rule-based checks for domain-specific anomalies
    5. Temporal pattern analysis
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        z_threshold: float = 3.0,
        iqr_multiplier: float = 1.5,
        school_hours: Tuple[int, int] = (7, 17)  # 7 AM to 5 PM
    ):
        self.contamination = contamination
        self.z_threshold = z_threshold
        self.iqr_multiplier = iqr_multiplier
        self.school_hours = school_hours
        
        # Models
        self.isolation_forest = None
        self.lof = None
        self.scaler = StandardScaler()
        
        # Learned baselines
        self.baselines = {}
        self.feature_stats = {}
        self.is_trained = False
    
    def prepare_features(self, entries: List[Dict]) -> pd.DataFrame:
        """
        Convert entries to feature DataFrame for ML models.
        
        Args:
            entries: List of waste entry dictionaries
            
        Returns:
            Feature DataFrame
        """
        
        records = []
        for entry in entries:
            try:
                # Parse date/time
                date_str = entry.get('date', '')
                time_str = entry.get('time', '')
                
                dt = None
                if date_str:
                    dt = pd.to_datetime(date_str)
                    if time_str:
                        try:
                            dt = dt.replace(
                                hour=int(time_str.split(':')[0]),
                                minute=int(time_str.split(':')[1])
                            )
                        except:
                            pass
                
                entry_type = entry.get('type', '')
                
                # Extract quantities based on type
                if entry_type == 'segregation':
                    plastic = entry.get('plasticKg', 0) or 0
                    organic = entry.get('organicKg', 0) or 0
                    metal = entry.get('metalKg', 0) or 0
                    total = plastic + organic + metal
                    cleaned = 1 if entry.get('cleaned') else 0
                elif entry_type == 'organic':
                    plastic = 0
                    organic = entry.get('kg', 0) or 0
                    metal = 0
                    total = organic
                    cleaned = 0
                elif entry_type == 'recycling':
                    plastic = entry.get('kg', 0) or 0
                    organic = 0
                    metal = 0
                    total = plastic
                    cleaned = 0
                else:
                    continue
                
                # Points
                points = entry.get('finalScore', 0) or 0
                base_points = entry.get('baseScore', 0) or 0
                bonus = entry.get('bonusScore', 0) or 0
                trend_adj = entry.get('trendAdj', 0) or 0
                
                # Class info
                cls = entry.get('cls', '')
                sec = entry.get('sec', '')
                
                # Time features
                hour = dt.hour if dt else 12
                day_of_week = dt.day_of_week if dt else 2
                is_weekend = 1 if day_of_week >= 5 else 0
                
                # Class multiplier
                class_mult = {
                    'VI': 1.30, 'VII': 1.25, 'VIII': 1.20,
                    'IX': 1.15, 'X': 1.10, 'XI': 1.05, 'XII': 1.00
                }.get(cls, 1.0)
                
                record = {
                    'entry_id': entry.get('id', ''),
                    'date': dt,
                    'entry_type': entry_type,
                    'cls': cls,
                    'sec': sec,
                    'student': entry.get('studentName', ''),
                    'teacher': entry.get('teacher', ''),
                    'plastic_kg': plastic,
                    'organic_kg': organic,
                    'metal_kg': metal,
                    'total_kg': total,
                    'cleaned': cleaned,
                    'points': points,
                    'base_points': base_points,
                    'bonus_points': bonus,
                    'trend_adj': trend_adj,
                    'class_multiplier': class_mult,
                    'hour': hour,
                    'day_of_week': day_of_week,
                    'is_weekend': is_weekend,
                    'pts_per_kg': points / max(total, 0.001),
                    'plastic_ratio': plastic / max(total, 0.001),
                    'organic_ratio': organic / max(total, 0.001),
                }
                records.append(record)
                
            except Exception as e:
                print(f"Warning: Failed to process entry {entry.get('id', 'unknown')}: {e}")
                continue
        
        return pd.DataFrame(records)
    
    def train(self, entries: List[Dict]) -> Dict:
        """
        Train anomaly detection models on historical data.
        
        Args:
            entries: Historical waste entries
            
        Returns:
            Training statistics
        """
        
        print("Training anomaly detection models...")
        
        df = self.prepare_features(entries)
        
        if len(df) < 20:
            print(f"Warning: Only {len(df)} entries - need at least 20 for reliable training")
            return {'status': 'insufficient_data', 'n_samples': len(df)}
        
        # Feature columns for ML models
        feature_cols = [
            'plastic_kg', 'organic_kg', 'metal_kg', 'total_kg',
            'points', 'base_points', 'bonus_points', 'trend_adj',
            'class_multiplier', 'pts_per_kg', 'plastic_ratio', 'organic_ratio',
            'hour', 'day_of_week', 'is_weekend', 'cleaned'
        ]
        
        # Filter to available columns
        feature_cols = [c for c in feature_cols if c in df.columns]
        X = df[feature_cols].fillna(0)
        
        # Compute statistics for rule-based detection
        self._compute_baselines(df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=200,
            max_samples='auto'
        )
        self.isolation_forest.fit(X_scaled)
        
        # Train LOF (for novelty detection)
        self.lof = LocalOutlierFactor(
            n_neighbors=min(20, len(X) - 1),
            contamination=self.contamination,
            novelty=True
        )
        self.lof.fit(X_scaled)
        
        self.is_trained = True
        
        # Get anomaly scores on training data
        if_scores = self.isolation_forest.decision_function(X_scaled)
        lof_scores = self.lof.decision_function(X_scaled)
        
        n_anomalies_if = (self.isolation_forest.predict(X_scaled) == -1).sum()
        n_anomalies_lof = (self.lof.predict(X_scaled) == -1).sum()
        
        stats = {
            'n_samples': len(df),
            'n_features': len(feature_cols),
            'isolation_forest_anomalies': int(n_anomalies_if),
            'lof_anomalies': int(n_anomalies_lof),
            'feature_columns': feature_cols
        }
        
        print(f"Training complete: {len(df)} samples, {len(feature_cols)} features")
        print(f"  Isolation Forest anomalies: {n_anomalies_if}")
        print(f"  LOF anomalies: {n_anomalies_lof}")
        
        return stats
    
    def _compute_baselines(self, df: pd.DataFrame):
        """Compute statistical baselines per class and entry type."""
        
        # Overall stats
        for col in ['plastic_kg', 'organic_kg', 'metal_kg', 'total_kg', 'points', 'pts_per_kg']:
            if col in df.columns:
                vals = df[col].dropna()
                if len(vals) > 0:
                    self.feature_stats[col] = {
                        'mean': float(vals.mean()),
                        'std': float(vals.std()),
                        'median': float(vals.median()),
                        'q25': float(vals.quantile(0.25)),
                        'q75': float(vals.quantile(0.75)),
                        'min': float(vals.min()),
                        'max': float(vals.max()),
                    }
        
        # Per-class baselines
        for cls in df['cls'].unique():
            if not cls:
                continue
            cls_df = df[df['cls'] == cls]
            self.baselines[cls] = {}
            for col in ['total_kg', 'points', 'pts_per_kg']:
                if col in cls_df.columns:
                    vals = cls_df[col].dropna()
                    if len(vals) > 3:
                        self.baselines[cls][col] = {
                            'mean': float(vals.mean()),
                            'std': float(vals.std()),
                            'median': float(vals.median()),
                        }
        
        # Per-entry-type baselines
        for etype in df['entry_type'].unique():
            if not etype:
                continue
            type_df = df[df['entry_type'] == etype]
            self.baselines[f'type_{etype}'] = {}
            for col in ['plastic_kg', 'organic_kg', 'metal_kg', 'total_kg', 'points']:
                if col in type_df.columns:
                    vals = type_df[col].dropna()
                    if len(vals) > 3:
                        self.baselines[f'type_{etype}'][col] = {
                            'mean': float(vals.mean()),
                            'std': float(vals.std()),
                        }
    
    def detect(self, entries: List[Dict]) -> List[Anomaly]:
        """
        Detect anomalies in new entries.
        
        Args:
            entries: New waste entries to check
            
        Returns:
            List of detected anomalies
        """
        
        if not self.is_trained:
            print("Warning: Models not trained, running rule-based detection only")
        
        df = self.prepare_features(entries)
        
        if len(df) == 0:
            return []
        
        anomalies = []
        
        # 1. Rule-based detection
        anomalies.extend(self._rule_based_detection(df))
        
        # 2. ML-based detection (if trained)
        if self.is_trained:
            anomalies.extend(self._ml_detection(df))
        
        # 3. Temporal pattern detection
        anomalies.extend(self._temporal_detection(df))
        
        # 4. Cross-entry consistency checks
        anomalies.extend(self._consistency_checks(df))
        
        # Deduplicate (same entry, same anomaly type)
        seen = set()
        unique_anomalies = []
        for a in anomalies:
            key = (a.entry_id, a.anomaly_type)
            if key not in seen:
                seen.add(key)
                unique_anomalies.append(a)
        
        # Sort by severity and confidence
        severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        unique_anomalies.sort(
            key=lambda x: (severity_order.get(x.severity, 4), -x.confidence)
        )
        
        return unique_anomalies
    
    def _rule_based_detection(self, df: pd.DataFrame) -> List[Anomaly]:
        """Statistical threshold-based anomaly detection."""
        anomalies = []
        
        for _, row in df.iterrows():
            entry_id = row['entry_id']
            
            # Check each numeric field against global stats
            for field in ['plastic_kg', 'organic_kg', 'metal_kg', 'total_kg', 'points', 'pts_per_kg']:
                if field not in row or field not in self.feature_stats:
                    continue
                
                val = row[field]
                stats = self.feature_stats[field]
                
                # Z-score check
                if stats['std'] > 0:
                    z = abs(val - stats['mean']) / stats['std']
                    if z > self.z_threshold:
                        severity = Severity.HIGH if z > 4 else Severity.MEDIUM
                        anomalies.append(Anomaly(
                            entry_id=entry_id,
                            anomaly_type=AnomalyType.SPIKE if val > stats['mean'] else AnomalyType.DROP,
                            severity=severity,
                            title=f"Unusual {field.replace('_', ' ')}",
                            description=f"{field} = {val:.2f} is {z:.1f}σ from mean ({stats['mean']:.2f})",
                            affected_fields=[field],
                            expected_range=(
                                stats['mean'] - self.z_threshold * stats['std'],
                                stats['mean'] + self.z_threshold * stats['std']
                            ),
                            actual_value=float(val),
                            confidence=min(0.9, z / 5),
                            suggested_action=f"Verify {field} measurement and re-enter if incorrect",
                            timestamp=datetime.now().isoformat()
                        ))
                
                # IQR check
                iqr = stats['q75'] - stats['q25']
                if iqr > 0:
                    lower = stats['q25'] - self.iqr_multiplier * iqr
                    upper = stats['q75'] + self.iqr_multiplier * iqr
                    if val < lower or val > upper:
                        anomalies.append(Anomaly(
                            entry_id=entry_id,
                            anomaly_type=AnomalyType.SPIKE if val > stats['median'] else AnomalyType.DROP,
                            severity=Severity.MEDIUM,
                            title=f"{field.replace('_', ' ').title()} outside typical range",
                            description=f"Value {val:.2f} outside IQR range [{lower:.2f}, {upper:.2f}]",
                            affected_fields=[field],
                            expected_range=(lower, upper),
                            actual_value=float(val),
                            confidence=0.7,
                            suggested_action="Confirm quantity with weighing scale",
                            timestamp=datetime.now().isoformat()
                        ))
            
            # Check points per kg ratio
            if 'pts_per_kg' in row and 'pts_per_kg' in self.feature_stats:
                ppg = row['pts_per_kg']
                stats = self.feature_stats['pts_per_kg']
                if stats['std'] > 0:
                    z = abs(ppg - stats['mean']) / stats['std']
                    if z > 2.5:  # Lower threshold for ratio
                        anomalies.append(Anomaly(
                            entry_id=entry_id,
                            anomaly_type=AnomalyType.INCONSISTENT,
                            severity=Severity.HIGH,
                            title="Suspicious points-to-weight ratio",
                            description=f"Points per kg = {ppg:.1f} (expected ~{stats['mean']:.1f})",
                            affected_fields=['points', 'total_kg'],
                            expected_range=(
                                stats['mean'] - 2.5 * stats['std'],
                                stats['mean'] + 2.5 * stats['std']
                            ),
                            actual_value=float(ppg),
                            confidence=0.85,
                            suggested_action="Recalculate points - check multiplier, cleaning bonus, trend adjustment",
                            timestamp=datetime.now().isoformat()
                        ))
        
        return anomalies
    
    def _ml_detection(self, df: pd.DataFrame) -> List[Anomaly]:
        """ML model-based anomaly detection."""
        anomalies = []
        
        feature_cols = [
            'plastic_kg', 'organic_kg', 'metal_kg', 'total_kg',
            'points', 'base_points', 'bonus_points', 'trend_adj',
            'class_multiplier', 'pts_per_kg', 'plastic_ratio', 'organic_ratio',
            'hour', 'day_of_week', 'is_weekend', 'cleaned'
        ]
        feature_cols = [c for c in feature_cols if c in df.columns]
        X = df[feature_cols].fillna(0)
        X_scaled = self.scaler.transform(X)
        
        # Isolation Forest predictions
        if_preds = self.isolation_forest.predict(X_scaled)
        if_scores = self.isolation_forest.decision_function(X_scaled)
        
        # LOF predictions
        lof_preds = self.lof.predict(X_scaled)
        lof_scores = self.lof.decision_function(X_scaled)
        
        for i, (_, row) in enumerate(df.iterrows()):
            entry_id = row['entry_id']
            
            # Both models agree
            if if_preds[i] == -1 and lof_preds[i] == -1:
                severity = Severity.HIGH
                confidence = 0.9
            elif if_preds[i] == -1 or lof_preds[i] == -1:
                severity = Severity.MEDIUM
                confidence = 0.7
            else:
                continue
            
            # Find which features contribute most
            # Simple approach: check deviation on each feature
            deviant_features = []
            for j, col in enumerate(feature_cols):
                if col in self.feature_stats:
                    val = row[col]
                    stats = self.feature_stats[col]
                    if stats['std'] > 0:
                        z = abs(val - stats['mean']) / stats['std']
                        if z > 2:
                            deviant_features.append(col)
            
            anomalies.append(Anomaly(
                entry_id=entry_id,
                anomaly_type=AnomalyType.PATTERN_BREAK,
                severity=severity,
                title="Multivariate pattern anomaly detected",
                description=f"Entry deviates from normal patterns (IF score: {if_scores[i]:.3f}, LOF score: {lof_scores[i]:.3f})",
                affected_fields=deviant_features[:5],
                expected_range=(0, 0),
                actual_value=0,
                confidence=confidence,
                suggested_action="Review all fields - this entry doesn't match typical patterns",
                timestamp=datetime.now().isoformat()
            ))
        
        return anomalies
    
    def _temporal_detection(self, df: pd.DataFrame) -> List[Anomaly]:
        """Detect temporal anomalies (out of hours, weekends, etc.)."""
        anomalies = []
        
        for _, row in df.iterrows():
            entry_id = row['entry_id']
            hour = row.get('hour', 12)
            day_of_week = row.get('day_of_week', 2)
            is_weekend = row.get('is_weekend', 0)
            
            # Out of school hours
            if hour < self.school_hours[0] or hour > self.school_hours[1]:
                anomalies.append(Anomaly(
                    entry_id=entry_id,
                    anomaly_type=AnomalyType.OUT_OF_HOURS,
                    severity=Severity.LOW,
                    title="Entry logged outside school hours",
                    description=f"Time: {hour}:00 (school hours: {self.school_hours[0]}:00-{self.school_hours[1]}:00)",
                    affected_fields=['time'],
                    expected_range=(float(self.school_hours[0]), float(self.school_hours[1])),
                    actual_value=float(hour),
                    confidence=0.6,
                    suggested_action="Verify time - may be after-school activity or data entry error",
                    timestamp=datetime.now().isoformat()
                ))
            
            # Weekend entry
            if is_weekend:
                anomalies.append(Anomaly(
                    entry_id=entry_id,
                    anomaly_type=AnomalyType.OUT_OF_HOURS,
                    severity=Severity.LOW,
                    title="Entry logged on weekend",
                    description=f"Day: {'Saturday' if day_of_week==5 else 'Sunday'} - unusual for school activities",
                    affected_fields=['date'],
                    expected_range=(0, 4),  # Mon-Fri
                    actual_value=float(day_of_week),
                    confidence=0.5,
                    suggested_action="Confirm if weekend activity (campaign, event) or wrong date",
                    timestamp=datetime.now().isoformat()
                ))
        
        return anomalies
    
    def _consistency_checks(self, df: pd.DataFrame) -> List[Anomaly]:
        """Check internal consistency of entries."""
        anomalies = []
        
        for _, row in df.iterrows():
            entry_id = row['entry_id']
            entry_type = row.get('entry_type', '')
            
            # Segregation: check plastic breakdown sums to plastic_kg
            # (would need original entry data - simplified here)
            
            # Points consistency: base + bonus + trend = final (approximately)
            base = row.get('base_points', 0)
            bonus = row.get('bonus_points', 0)
            trend = row.get('trend_adj', 0)
            final = row.get('points', 0)
            multiplier = row.get('class_multiplier', 1)
            
            expected_before_mult = base + bonus + trend
            expected_final = round(expected_before_mult * multiplier)
            
            if abs(final - expected_final) > 5:  # Allow small rounding
                anomalies.append(Anomaly(
                    entry_id=entry_id,
                    anomaly_type=AnomalyType.INCONSISTENT,
                    severity=Severity.HIGH,
                    title="Points calculation mismatch",
                    description=f"Final points ({final}) != (base {base} + bonus {bonus} + trend {trend}) × mult {multiplier} = {expected_final}",
                    affected_fields=['baseScore', 'bonusScore', 'trendAdj', 'finalScore'],
                    expected_range=(float(expected_final - 5), float(expected_final + 5)),
                    actual_value=float(final),
                    confidence=0.95,
                    suggested_action="Recalculate points - possible data corruption or calculation bug",
                    timestamp=datetime.now().isoformat()
                ))
            
            # Zero waste but points awarded
            total_kg = row.get('total_kg', 0)
            if total_kg == 0 and final > 0:
                anomalies.append(Anomaly(
                    entry_id=entry_id,
                    anomaly_type=AnomalyType.INCONSISTENT,
                    severity=Severity.MEDIUM,
                    title="Points awarded for zero waste",
                    description=f"Total waste = 0 kg but {final} points awarded",
                    affected_fields=['total_kg', 'points'],
                    expected_range=(0, 0),
                    actual_value=float(final),
                    confidence=0.8,
                    suggested_action="Check if waste quantities were entered correctly",
                    timestamp=datetime.now().isoformat()
                ))
            
            # Unusual waste type combinations
            plastic = row.get('plastic_kg', 0)
            organic = row.get('organic_kg', 0)
            metal = row.get('metal_kg', 0)
            
            if entry_type == 'segregation':
                # Only one type with large quantity, others zero
                types = [('plastic', plastic), ('organic', organic), ('metal', metal)]
                non_zero = [(n, v) for n, v in types if v > 0]
                if len(non_zero) == 1 and non_zero[0][1] > 20:
                    anomalies.append(Anomaly(
                        entry_id=entry_id,
                        anomaly_type=AnomalyType.UNUSUAL_COMBO,
                        severity=Severity.LOW,
                        title=f"Single waste type segregation: {non_zero[0][0]} only",
                        description=f"Only {non_zero[0][0]} ({non_zero[0][1]:.1f} kg) recorded - verify other categories",
                        affected_fields=['plasticKg', 'organicKg', 'metalKg'],
                        expected_range=(0, 0),
                        actual_value=0,
                        confidence=0.5,
                        suggested_action="Confirm if other waste categories were truly zero",
                        timestamp=datetime.now().isoformat()
                    ))
        
        return anomalies
    
    def get_anomaly_summary(self, anomalies: List[Anomaly]) -> Dict:
        """Generate summary statistics for anomalies."""
        
        if not anomalies:
            return {'total': 0, 'by_type': {}, 'by_severity': {}, 'affected_entries': 0}
        
        by_type = {}
        by_severity = {}
        affected_entries = set()
        
        for a in anomalies:
            affected_entries.add(a.entry_id)
            by_type[a.anomaly_type.value] = by_type.get(a.anomaly_type.value, 0) + 1
            by_severity[a.severity.value] = by_severity.get(a.severity.value, 0) + 1
        
        return {
            'total': len(anomalies),
            'by_type': by_type,
            'by_severity': by_severity,
            'affected_entries': len(affected_entries),
            'high_priority': sum(1 for a in anomalies if a.severity in [Severity.HIGH, Severity.CRITICAL])
        }
    
    def export_anomalies(self, anomalies: List[Anomaly], filepath: str):
        """Export anomalies to JSON file."""
        
        # Ensure directory exists
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'generated_at': datetime.now().isoformat(),
            'summary': self.get_anomaly_summary(anomalies),
            'anomalies': [a.to_dict() for a in anomalies]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Exported {len(anomalies)} anomalies to {filepath}")


def generate_sample_entries(n: int = 100, anomaly_rate: float = 0.1) -> List[Dict]:
    """Generate sample entries with some anomalies for testing."""
    
    np.random.seed(42)
    entries = []
    
    classes = ['VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
    sections = ['A', 'B', 'C']
    types = ['segregation', 'organic', 'recycling']
    students = [f'Student_{i}' for i in range(1, 50)]
    teachers = ['Ms. Sharma', 'Mr. Kumar', 'Mrs. Patel', 'Dr. Singh']
    
    base_date = datetime.now() - timedelta(days=60)
    
    for i in range(n):
        is_anomaly = np.random.random() < anomaly_rate
        cls = np.random.choice(classes)
        sec = np.random.choice(sections)
        entry_type = np.random.choice(types)
        dt = base_date + timedelta(days=np.random.randint(0, 60), 
                                   hours=np.random.randint(8, 15),
                                   minutes=np.random.randint(0, 60))
        
        if entry_type == 'segregation':
            if is_anomaly and np.random.random() < 0.5:
                # Anomalous: huge plastic, no organic
                plastic = np.random.uniform(50, 100)
                organic = 0
                metal = 0
            elif is_anomaly:
                # Anomalous: negative values (data error)
                plastic = -5
                organic = 10
                metal = 2
            else:
                plastic = np.random.exponential(5)
                organic = np.random.exponential(4)
                metal = np.random.exponential(1)
            
            cleaned = np.random.random() < 0.3
            base = (plastic + organic + metal) * 50
            bonus = plastic * 20 if cleaned else 0
            trend = np.random.normal(0, 5)
            
        elif entry_type == 'organic':
            kg = np.random.exponential(8) if not is_anomaly else np.random.uniform(50, 100)
            base = kg * 50
            bonus = 0
            trend = np.random.normal(0, 5)
            plastic = organic = metal = 0
            
        else:  # recycling
            kg = np.random.exponential(5) if not is_anomaly else np.random.uniform(40, 80)
            base = kg * 25
            bonus = kg * 10 if np.random.random() < 0.3 else 0
            trend = np.random.normal(0, 5)
            plastic = organic = metal = 0
        
        class_mult = {'VI': 1.30, 'VII': 1.25, 'VIII': 1.20,
                     'IX': 1.15, 'X': 1.10, 'XI': 1.05, 'XII': 1.00}[cls]
        
        final = round((base + bonus + trend) * class_mult)
        
        entry = {
            'id': f'e{i+1000}',
            'type': entry_type,
            'studentName': np.random.choice(students),
            'admissionNo': f'2026{np.random.randint(100,999)}',
            'cls': cls,
            'sec': sec,
            'house': np.random.choice(['Falcon', 'Eagle', 'Hawk', 'Kite']),
            'teacher': np.random.choice(teachers),
            'date': dt.strftime('%Y-%m-%d'),
            'time': dt.strftime('%H:%M'),
            'finalScore': final,
            'baseScore': round(base),
            'bonusScore': round(bonus),
            'trendAdj': round(trend),
        }
        
        if entry_type == 'segregation':
            entry.update({
                'plasticKg': round(max(plastic, 0), 1),
                'organicKg': round(max(organic, 0), 1),
                'metalKg': round(max(metal, 0), 1),
                'cleaned': cleaned
            })
        elif entry_type == 'organic':
            entry.update({'kg': round(max(kg, 0), 1), 'method': 'Compost Pit'})
        else:
            entry.update({'kg': round(max(kg, 0), 1), 'utilization': 'Plastic Brick'})
        
        entries.append(entry)
    
    return entries


def demo_anomaly_detection():
    """Run anomaly detection demo."""
    
    print("=" * 70)
    print("ANOMALY DETECTION DEMO")
    print("=" * 70)
    
    # Generate sample data
    print("\nGenerating sample data with anomalies...")
    train_entries = generate_sample_entries(200, anomaly_rate=0.02)  # Clean training data
    test_entries = generate_sample_entries(50, anomaly_rate=0.3)     # Test data with anomalies
    
    print(f"Training entries: {len(train_entries)}")
    print(f"Test entries: {len(test_entries)}")
    
    # Initialize detector
    detector = WasteAnomalyDetector(contamination=0.1, z_threshold=3.0)
    
    # Train
    print("\nTraining models...")
    train_stats = detector.train(train_entries)
    print(f"Training stats: {train_stats}")
    
    # Detect
    print("\nDetecting anomalies in test data...")
    anomalies = detector.detect(test_entries)
    
    # Summary
    summary = detector.get_anomaly_summary(anomalies)
    print(f"\n{'='*70}")
    print("ANOMALY DETECTION RESULTS")
    print(f"{'='*70}")
    print(f"Total anomalies: {summary['total']}")
    print(f"Affected entries: {summary['affected_entries']}")
    print(f"High priority: {summary['high_priority']}")
    print(f"By type: {summary['by_type']}")
    print(f"By severity: {summary['by_severity']}")
    
    # Show top anomalies
    print(f"\n--- TOP ANOMALIES ---")
    for i, a in enumerate(anomalies[:10], 1):
        print(f"\n{i}. [{a.severity.value.upper()}] {a.title}")
        print(f"   Entry: {a.entry_id} | Type: {a.anomaly_type}")
        print(f"   {a.description}")
        print(f"   Action: {a.suggested_action}")
        print(f"   Confidence: {a.confidence:.0%}")
    
    # Export
    detector.export_anomalies(anomalies, 'assets/model_weights/anomalies_demo.json')
    
    print(f"\nDemo complete!")


def main():
    parser = argparse.ArgumentParser(description='Anomaly Detection for Waste Data')
    parser.add_argument('--demo', action='store_true', help='Run demo')
    parser.add_argument('--train-data', type=str, help='Training data JSON')
    parser.add_argument('--test-data', type=str, help='Test data JSON')
    parser.add_argument('--output', type=str, help='Output anomalies JSON')
    parser.add_argument('--contamination', type=float, default=0.05, help='Expected anomaly rate')
    
    args = parser.parse_args()
    
    if args.demo:
        demo_anomaly_detection()
    else:
        print("Use --demo to run the anomaly detection demo")


if __name__ == '__main__':
    main()