"""
Firebase Sync Module for Zero Waste Initiative AI
Class 11 AI Project - CBSE 417

Synchronizes AI model predictions and insights with Firebase Realtime Database.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

import requests
import pandas as pd
import numpy as np


class FirebaseAISync:
    """
    Syncs AI-generated insights back to Firebase for the web app.
    """
    
    def __init__(
        self,
        database_url: str = "https://zero-waste-initiative-default-rtdb.firebaseio.com",
        api_key: str = "AIzaSyCByB3eoC_m8_jAfhtUmVQBmjfkM2193BU"
    ):
        self.database_url = database_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
    
    def _build_url(self, path: str) -> str:
        """Build Firebase REST API URL."""
        return f"{self.database_url}/{path}.json?auth={self.api_key}"
    
    def push_ai_insights(
        self,
        school_mobile: str,
        insights: Dict
    ) -> bool:
        """
        Push AI insights to school's Firebase data.
        
        Args:
            school_mobile: School's mobile number
            insights: Dictionary of AI insights
            
        Returns:
            Success status
        """
        
        # Add timestamp
        insights['generated_at'] = datetime.now().isoformat()
        insights['version'] = '1.0'
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-insights")
        response = self.session.put(url, json=insights)
        
        if response.status_code == 200:
            print(f"AI insights pushed to {school_mobile}")
            return True
        else:
            print(f"Error pushing insights: {response.status_code} - {response.text}")
            return False
    
    def push_waste_predictions(
        self,
        school_mobile: str,
        predictions: Dict[str, List[float]],
        horizon_days: int,
        method: str = 'lstm'
    ) -> bool:
        """
        Push waste trend predictions to Firebase.
        
        Args:
            school_mobile: School mobile
            predictions: Dict of waste_type -> predicted values
            horizon_days: Prediction horizon
            method: Model method used
            
        Returns:
            Success status
        """
        
        # Format predictions with dates
        start_date = datetime.now().date() + timedelta(days=1)
        dates = [(start_date + timedelta(days=i)).isoformat() for i in range(horizon_days)]
        
        formatted = {}
        for waste_type, values in predictions.items():
            formatted[waste_type] = [
                {'date': dates[i], 'predicted_kg': round(float(values[i]), 2)}
                for i in range(min(len(values), len(dates)))
            ]
        
        payload = {
            'horizon_days': horizon_days,
            'method': method,
            'generated_at': datetime.now().isoformat(),
            'predictions': formatted
        }
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-predictions")
        response = self.session.put(url, json=payload)
        
        if response.status_code == 200:
            print(f"Predictions pushed to {school_mobile}")
            return True
        else:
            print(f"Error pushing predictions: {response.status_code}")
            return False
    
    def push_anomalies(
        self,
        school_mobile: str,
        anomalies: List[Dict]
    ) -> bool:
        """
        Push detected anomalies to Firebase.
        
        Args:
            school_mobile: School mobile
            anomalies: List of anomaly dictionaries
            
        Returns:
            Success status
        """
        
        payload = {
            'generated_at': datetime.now().isoformat(),
            'count': len(anomalies),
            'anomalies': anomalies
        }
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-anomalies")
        response = self.session.put(url, json=payload)
        
        if response.status_code == 200:
            print(f"Anomalies pushed to {school_mobile}")
            return True
        else:
            print(f"Error pushing anomalies: {response.status_code}")
            return False
    
    def push_recommendations(
        self,
        school_mobile: str,
        class_recommendations: Dict[str, List[Dict]]
    ) -> bool:
        """
        Push class-specific recommendations to Firebase.
        
        Args:
            school_mobile: School mobile
            class_recommendations: Dict of class_section -> recommendations
            
        Returns:
            Success status
        """
        
        payload = {
            'generated_at': datetime.now().isoformat(),
            'recommendations': class_recommendations
        }
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-recommendations")
        response = self.session.put(url, json=payload)
        
        if response.status_code == 200:
            print(f"Recommendations pushed to {school_mobile}")
            return True
        else:
            print(f"Error pushing recommendations: {response.status_code}")
            return False
    
    def push_school_insights(
        self,
        school_mobile: str,
        insights: Dict
    ) -> bool:
        """
        Push school-wide strategic insights to Firebase.
        
        Args:
            school_mobile: School mobile
            insights: School-wide insights dictionary
            
        Returns:
            Success status
        """
        
        payload = {
            'generated_at': datetime.now().isoformat(),
            'insights': insights
        }
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-school-insights")
        response = self.session.put(url, json=payload)
        
        if response.status_code == 200:
            print(f"School insights pushed to {school_mobile}")
            return True
        else:
            print(f"Error pushing school insights: {response.status_code}")
            return False
    
    def get_latest_insights(self, school_mobile: str) -> Optional[Dict]:
        """Get latest AI insights from Firebase."""
        
        url = self._build_url(f"shared/schools/{school_mobile}/ai-insights")
        response = self.session.get(url)
        
        if response.status_code == 200:
            return response.json()
        return None
    
    def sync_all_ai_outputs(
        self,
        school_mobile: str,
        ai_outputs: Dict
    ) -> Dict[str, bool]:
        """
        Sync all AI outputs in one call.
        
        Args:
            school_mobile: School mobile
            ai_outputs: Dictionary with keys:
                - insights: general insights
                - predictions: waste predictions
                - anomalies: detected anomalies
                - recommendations: class recommendations
                - school_insights: school-wide insights
                
        Returns:
            Dictionary of sync results
        """
        
        results = {}
        
        if 'insights' in ai_outputs:
            results['insights'] = self.push_ai_insights(school_mobile, ai_outputs['insights'])
        
        if 'predictions' in ai_outputs:
            for horizon, preds in ai_outputs['predictions'].items():
                results[f'predictions_{horizon}'] = self.push_waste_predictions(
                    school_mobile, preds, int(horizon.replace('d', ''))
                )
        
        if 'anomalies' in ai_outputs:
            results['anomalies'] = self.push_anomalies(school_mobile, ai_outputs['anomalies'])
        
        if 'recommendations' in ai_outputs:
            results['recommendations'] = self.push_recommendations(
                school_mobile, ai_outputs['recommendations']
            )
        
        if 'school_insights' in ai_outputs:
            results['school_insights'] = self.push_school_insights(
                school_mobile, ai_outputs['school_insights']
            )
        
        return results


def generate_ai_insights_from_data(
    entries: List[Dict],
    deliveries: List[Dict],
    school_stats: Dict
) -> Dict:
    """
    Generate AI insights from school data (rule-based + statistical).
    
    Args:
        entries: Waste entries
        deliveries: Delivery records
        school_stats: Aggregated school statistics
        
    Returns:
        Insights dictionary
    """
    
    df = pd.DataFrame(entries) if entries else pd.DataFrame()
    deliveries_df = pd.DataFrame(deliveries) if deliveries else pd.DataFrame()
    
    insights = {
        'summary': {},
        'trends': {},
        'alerts': [],
        'achievements': [],
        'opportunities': []
    }
    
    if len(df) == 0:
        insights['summary']['status'] = 'No data available'
        return insights
    
    # Summary statistics
    insights['summary'] = {
        'total_entries': len(df),
        'total_points': int(df['finalScore'].sum()) if 'finalScore' in df.columns else 0,
        'active_classes': df['class_section'].nunique() if 'class_section' in df.columns else 0,
        'date_range': {
            'start': df['date'].min().isoformat() if 'date' in df.columns else None,
            'end': df['date'].max().isoformat() if 'date' in df.columns else None
        },
        'entry_types': df['type'].value_counts().to_dict() if 'type' in df.columns else {}
    }
    
    # Trends
    if 'date' in df.columns and 'finalScore' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        weekly = df.set_index('date').resample('W')['finalScore'].sum()
        insights['trends']['weekly_points'] = weekly.tail(4).to_dict()
        insights['trends']['points_trend'] = 'increasing' if weekly.iloc[-1] > weekly.iloc[-4] else 'decreasing'
    
    # Waste composition
    if all(c in df.columns for c in ['plasticKg', 'organicKg', 'metalKg']):
        total_plastic = df['plasticKg'].sum()
        total_organic = df['organicKg'].sum()
        total_metal = df['metalKg'].sum()
        total = total_plastic + total_organic + total_metal
        
        if total > 0:
            insights['summary']['waste_composition'] = {
                'plastic_pct': round(total_plastic / total * 100, 1),
                'organic_pct': round(total_organic / total * 100, 1),
                'metal_pct': round(total_metal / total * 100, 1)
            }
    
    # Recycling rate
    if 'plasticRecycled' in df.columns or 'kg' in df.columns:
        # Simplified - would need proper calculation
        insights['summary']['recycling_active'] = 'recycling' in df['type'].values if 'type' in df.columns else False
    
    # Alerts
    if len(df) < 10:
        insights['alerts'].append({
            'type': 'low_activity',
            'message': 'Less than 10 entries logged - encourage more participation',
            'severity': 'medium'
        })
    
    # Check for classes with no recent activity
    if 'date' in df.columns and 'class_section' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        recent_cutoff = df['date'].max() - timedelta(days=14)
        recent_classes = df[df['date'] >= recent_cutoff]['class_section'].unique()
        all_classes = df['class_section'].unique()
        inactive = set(all_classes) - set(recent_classes)
        
        if len(inactive) > 0:
            insights['alerts'].append({
                'type': 'inactive_classes',
                'message': f'{len(inactive)} classes inactive for 14+ days',
                'classes': list(inactive),
                'severity': 'low'
            })
    
    # Achievements
    total_points = insights['summary']['total_points']
    if total_points >= 5000:
        insights['achievements'].append('School crossed 5000 total points!')
    elif total_points >= 1000:
        insights['achievements'].append('School crossed 1000 total points!')
    
    if len(deliveries_df) > 0:
        total_delivered = deliveries_df['kg'].sum() if 'kg' in deliveries_df.columns else 0
        if total_delivered > 100:
            insights['achievements'].append(f'School delivered {total_delivered:.0f} kg plastic to recyclers!')
    
    # Opportunities
    if insights['summary'].get('waste_composition', {}).get('plastic_pct', 0) > 60:
        insights['opportunities'].append({
            'type': 'recycling_focus',
            'message': 'High plastic waste - focus on recycling activities for bonus points',
            'potential_impact': 'high'
        })
    
    if insights['summary'].get('waste_composition', {}).get('organic_pct', 0) < 20:
        insights['opportunities'].append({
            'type': 'composting',
            'message': 'Low organic waste composting - start composting program',
            'potential_impact': 'medium'
        })
    
    return insights


def main():
    parser = argparse.ArgumentParser(description='Firebase AI Sync')
    parser.add_argument('--school-mobile', type=str, help='School mobile number')
    parser.add_argument('--data-file', type=str, help='Path to school data JSON')
    parser.add_argument('--push-insights', action='store_true', help='Generate and push insights')
    
    args = parser.parse_args()
    
    if not args.school_mobile:
        print("Please provide --school-mobile")
        return
    
    if args.push_insights and args.data_file:
        with open(args.data_file, 'r') as f:
            data = json.load(f)
        
        entries = data.get('entries', [])
        deliveries = data.get('deliveries', [])
        school_stats = data.get('school_stats', {})
        
        insights = generate_ai_insights_from_data(entries, deliveries, school_stats)
        
        sync = FirebaseAISync()
        sync.push_ai_insights(args.school_mobile, insights)
        
        print("Insights generated and pushed!")
    else:
        print("Use --push-insights --data-file <file> to generate and push insights")


if __name__ == '__main__':
    main()