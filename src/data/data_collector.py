"""
Data Collection Module for Zero Waste Initiative
Class 11 AI Project - CBSE 417

Collects and exports data from Firebase Realtime Database for AI model training.

Author: Class 11 AI Project Team
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

import requests
import numpy as np
import pandas as pd


class FirebaseDataCollector:
    """
    Collects data from Firebase Realtime Database.
    Works with the Zero Waste Initiative's data structure.
    """
    
    def __init__(
        self,
        database_url: str = "https://zero-waste-initiative-default-rtdb.firebaseio.com",
        api_key: str = "AIzaSyCByB3eoC_m8_jAfhtUmVQBmjfkM2193BU"
    ):
        self.database_url = database_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
    
    def _build_url(self, path: str) -> str:
        """Build Firebase REST API URL."""
        return f"{self.database_url}/{path}.json?auth={self.api_key}"
    
    def get_school_data(self, school_mobile: str) -> Optional[Dict]:
        """
        Get all data for a specific school.
        
        Args:
            school_mobile: School's registered mobile number
            
        Returns:
            School data dictionary or None
        """
        
        url = self._build_url(f"shared/schools/{school_mobile}")
        response = self.session.get(url)
        
        if response.status_code == 200:
            data = response.json()
            return data
        else:
            print(f"Error fetching school data: {response.status_code} - {response.text}")
            return None
    
    def get_all_schools(self) -> Dict:
        """Get list of all registered schools."""
        
        url = self._build_url("shared/schools")
        response = self.session.get(url)
        
        if response.status_code == 200:
            return response.json() or {}
        else:
            print(f"Error fetching schools: {response.status_code}")
            return {}
    
    def export_school_data(
        self,
        school_mobile: str,
        output_dir: str = 'assets/datasets/firebase_export'
    ) -> Dict[str, str]:
        """
        Export all school data to JSON files.
        
        Args:
            school_mobile: School mobile number
            output_dir: Output directory
            
        Returns:
            Dictionary of exported file paths
        """
        
        data = self.get_school_data(school_mobile)
        
        if not data:
            print(f"No data found for school {school_mobile}")
            return {}
        
        output_path = Path(output_dir) / school_mobile
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        exported_files = {}
        
        # Export school account
        if 'school-account' in data:
            filepath = output_path / f'school_account_{timestamp}.json'
            with open(filepath, 'w') as f:
                json.dump(data['school-account'], f, indent=2)
            exported_files['school_account'] = str(filepath)
        
        # Export school data (entries, redemptions, etc.)
        if 'school-data' in data:
            school_data = data['school-data']
            
            # Entries
            if 'entries' in school_data:
                filepath = output_path / f'entries_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['entries'], f, indent=2)
                exported_files['entries'] = str(filepath)
            
            # Redemptions
            if 'redemptions' in school_data:
                filepath = output_path / f'redemptions_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['redemptions'], f, indent=2)
                exported_files['redemptions'] = str(filepath)
            
            # Badge redemptions
            if 'badgeRedemptions' in school_data:
                filepath = output_path / f'badge_redemptions_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['badgeRedemptions'], f, indent=2)
                exported_files['badge_redemptions'] = str(filepath)
            
            # Deliveries
            if 'deliveries' in school_data:
                filepath = output_path / f'deliveries_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['deliveries'], f, indent=2)
                exported_files['deliveries'] = str(filepath)
            
            # Vendors
            if 'vendors' in school_data:
                filepath = output_path / f'vendors_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['vendors'], f, indent=2)
                exported_files['vendors'] = str(filepath)
            
            # Orders
            if 'orders' in school_data:
                filepath = output_path / f'orders_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['orders'], f, indent=2)
                exported_files['orders'] = str(filepath)
            
            # Rank snapshots
            if 'rankSnapshots' in school_data:
                filepath = output_path / f'rank_snapshots_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['rankSnapshots'], f, indent=2)
                exported_files['rank_snapshots'] = str(filepath)
            
            # Canteen logs (if exists)
            if 'canteenLogs' in school_data:
                filepath = output_path / f'canteen_logs_{timestamp}.json'
                with open(filepath, 'w') as f:
                    json.dump(school_data['canteenLogs'], f, indent=2)
                exported_files['canteen_logs'] = str(filepath)
        
        # Export school logo
        if 'school-logo' in data:
            filepath = output_path / f'school_logo_{timestamp}.json'
            with open(filepath, 'w') as f:
                json.dump({'logo': data['school-logo']}, f, indent=2)
            exported_files['school_logo'] = str(filepath)
        
        # Export impact settings
        if 'impact-settings' in data:
            filepath = output_path / f'impact_settings_{timestamp}.json'
            with open(filepath, 'w') as f:
                json.dump(data['impact-settings'], f, indent=2)
            exported_files['impact_settings'] = str(filepath)
        
        # Create summary
        summary = {
            'school_mobile': school_mobile,
            'exported_at': datetime.now().isoformat(),
            'files': exported_files,
            'data_summary': self._create_summary(data)
        }
        
        summary_path = output_path / f'export_summary_{timestamp}.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        exported_files['summary'] = str(summary_path)
        
        print(f"Exported {len(exported_files)} files to {output_path}")
        return exported_files
    
    def _create_summary(self, data: Dict) -> Dict:
        """Create data summary for quick overview."""
        
        summary = {
            'has_account': 'school-account' in data,
            'has_data': 'school-data' in data,
        }
        
        if 'school-data' in data:
            sd = data['school-data']
            summary.update({
                'entries_count': len(sd.get('entries', [])),
                'redemptions_count': len(sd.get('redemptions', [])),
                'badge_redemptions_count': len(sd.get('badgeRedemptions', [])),
                'deliveries_count': len(sd.get('deliveries', [])),
                'vendors_count': len(sd.get('vendors', [])),
                'orders_count': len(sd.get('orders', [])),
                'rank_snapshots_months': len(sd.get('rankSnapshots', {})),
                'canteen_logs_count': len(sd.get('canteenLogs', [])),
            })
            
            # Analyze entries
            entries = sd.get('entries', [])
            if entries:
                types = {}
                classes = {}
                total_points = 0
                for e in entries:
                    etype = e.get('type', 'unknown')
                    types[etype] = types.get(etype, 0) + 1
                    cls = f"{e.get('cls', '?')}-{e.get('sec', '?')}"
                    classes[cls] = classes.get(cls, 0) + 1
                    total_points += e.get('finalScore', 0)
                
                summary['entry_types'] = types
                summary['classes_active'] = classes
                summary['total_points_logged'] = total_points
        
        return summary


class LocalDataCollector:
    """
    Collects data from local files (for offline development).
    Reads the Zero Waste Initiative's localStorage/IndexedDB data.
    """
    
    def __init__(self, data_dir: str = 'assets/datasets/local'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def create_sample_dataset(
        self,
        n_entries: int = 500,
        n_schools: int = 3,
        output_dir: str = None
    ) -> Dict[str, str]:
        """
        Create a realistic sample dataset for development/testing.
        
        Args:
            n_entries: Total number of entries to generate
            n_schools: Number of schools
            output_dir: Output directory (uses self.data_dir if None)
            
        Returns:
            Dictionary of created file paths
        """
        
        if output_dir is None:
            output_dir = self.data_dir
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        np.random.seed(42)
        
        # School configurations
        schools = []
        for i in range(n_schools):
            mobile = f"987654321{i}"
            schools.append({
                'mobile': mobile,
                'name': f'PM SHRI KV School {chr(65+i)}',
                'principal': f'Principal {chr(65+i)}',
                'address': f'Sector {i+1}, New Delhi',
                'password': f'school{i+1}',
                'editor_password': f'edit{i+1}'
            })
        
        # Class configurations
        classes = ['VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
        sections = ['A', 'B', 'C']
        
        # Students per class
        students = {}
        for cls in classes:
            for sec in sections:
                key = f"{cls}-{sec}"
                students[key] = [f'{key}_Student_{j}' for j in range(1, 31)]
        
        teachers = ['Ms. Sharma', 'Mr. Kumar', 'Mrs. Patel', 'Dr. Singh', 'Ms. Gupta', 'Mr. Verma']
        
        # Generate entries for each school
        all_entries = []
        all_deliveries = []
        all_redemptions = []
        all_badge_redemptions = []
        all_vendors = []
        
        base_date = datetime.now() - timedelta(days=180)
        
        for school in schools:
            school_mobile = school['mobile']
            
            # Generate entries
            n_school_entries = n_entries // n_schools
            
            for i in range(n_school_entries):
                cls = np.random.choice(classes)
                sec = np.random.choice(sections)
                class_key = f"{cls}-{sec}"
                student = np.random.choice(students[class_key])
                teacher = np.random.choice(teachers)
                entry_type = np.random.choice(['segregation', 'organic', 'recycling'], p=[0.5, 0.3, 0.2])
                
                dt = base_date + timedelta(
                    days=np.random.randint(0, 180),
                    hours=np.random.randint(8, 15),
                    minutes=np.random.randint(0, 60)
                )
                
                if entry_type == 'segregation':
                    plastic = round(np.random.exponential(5), 1)
                    organic = round(np.random.exponential(4), 1)
                    metal = round(np.random.exponential(1), 1)
                    cleaned = np.random.random() < 0.3
                    base = (plastic + organic + metal) * 50
                    bonus = plastic * 20 if cleaned else 0
                elif entry_type == 'organic':
                    kg = round(np.random.exponential(8), 1)
                    plastic = organic = metal = 0
                    cleaned = False
                    base = kg * 50
                    bonus = 0
                else:  # recycling
                    kg = round(np.random.exponential(6), 1)
                    plastic = organic = metal = 0
                    cleaned = False
                    base = kg * 25
                    bonus = kg * 10 if np.random.random() < 0.3 else 0
                
                trend = round(np.random.normal(0, 5))
                class_mult = {'VI': 1.30, 'VII': 1.25, 'VIII': 1.20,
                             'IX': 1.15, 'X': 1.10, 'XI': 1.05, 'XII': 1.00}[cls]
                final = round((base + bonus + trend) * class_mult)
                
                entry = {
                    'id': f'{school_mobile}_e{i+1000}',
                    'type': entry_type,
                    'studentName': student,
                    'admissionNo': f'2026{np.random.randint(100,999)}',
                    'cls': cls,
                    'sec': sec,
                    'house': np.random.choice(['Falcon', 'Eagle', 'Hawk', 'Kite']),
                    'teacher': teacher,
                    'date': dt.strftime('%Y-%m-%d'),
                    'time': dt.strftime('%H:%M'),
                    'finalScore': final,
                    'baseScore': round(base),
                    'bonusScore': round(bonus),
                    'trendAdj': trend,
                }
                
                if entry_type == 'segregation':
                    entry.update({
                        'plasticKg': max(plastic, 0),
                        'organicKg': max(organic, 0),
                        'metalKg': max(metal, 0),
                        'cleaned': cleaned
                    })
                elif entry_type == 'organic':
                    entry.update({'kg': max(kg, 0), 'method': np.random.choice(['Compost Pit', 'Composting Bin', 'Vermicomposting'])})
                else:
                    entry.update({'kg': max(kg, 0), 'utilization': np.random.choice(['Plastic Brick', 'Plastic Tile', 'Eco Bench', 'Sent to Authorized Recycler'])})
                
                all_entries.append(entry)
            
            # Generate deliveries
            for i in range(np.random.randint(5, 15)):
                dt = base_date + timedelta(days=np.random.randint(0, 180))
                kg = round(np.random.uniform(10, 100), 1)
                rate = round(np.random.uniform(15, 35), 2)
                all_deliveries.append({
                    'id': f'{school_mobile}_d{i+100}',
                    'date': dt.strftime('%Y-%m-%d'),
                    'company': np.random.choice(['Green Cycle Recyclers', 'Eco Waste Solutions', 'Green Earth Recycling', 'Clean Planet Ltd']),
                    'type': np.random.choice(['PET — Bottles', 'HDPE — Containers/Cans', 'LDPE — Bags & Wrappers', 'Mixed Plastic']),
                    'kg': kg,
                    'amount': round(kg * rate),
                    'challan': f'CH{np.random.randint(10000,99999)}',
                    'contact': f'Contact {i+1}',
                    'teacher': np.random.choice(teachers),
                    'paymode': np.random.choice(['Cash', 'Bank Transfer', 'UPI']),
                    'notes': ''
                })
            
            # Generate vendors
            for i in range(np.random.randint(2, 5)):
                all_vendors.append({
                    'id': f'{school_mobile}_v{i+10}',
                    'name': np.random.choice(['Green Cycle Recyclers', 'Eco Waste Solutions', 'Green Earth Recycling', 'Clean Planet Ltd']),
                    'email': f'vendor{i+1}@example.com',
                    'phone': f'999999999{i}',
                    'address': f'Industrial Area, City {i+1}',
                    'confirmed': True,
                    'confirmedAt': (datetime.now() - timedelta(days=np.random.randint(1, 30))).isoformat()
                })
        
        # Save all data
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_files = {}
        
        # Combine into school-data structure
        school_data = {
            'entries': all_entries,
            'redemptions': all_redemptions,
            'badgeRedemptions': all_badge_redemptions,
            'rankSnapshots': {},
            'deliveries': all_deliveries,
            'vendors': all_vendors,
            'orders': [],
            'canteenLogs': []
        }
        
        # Save entries
        entries_path = output_dir / f'all_entries_{timestamp}.json'
        with open(entries_path, 'w') as f:
            json.dump(all_entries, f, indent=2)
        output_files['entries'] = str(entries_path)
        
        # Save deliveries
        deliveries_path = output_dir / f'all_deliveries_{timestamp}.json'
        with open(deliveries_path, 'w') as f:
            json.dump(all_deliveries, f, indent=2)
        output_files['deliveries'] = str(deliveries_path)
        
        # Save vendors
        vendors_path = output_dir / f'all_vendors_{timestamp}.json'
        with open(vendors_path, 'w') as f:
            json.dump(all_vendors, f, indent=2)
        output_files['vendors'] = str(vendors_path)
        
        # Save full school data
        school_data_path = output_dir / f'school_data_{timestamp}.json'
        with open(school_data_path, 'w') as f:
            json.dump(school_data, f, indent=2)
        output_files['school_data'] = str(school_data_path)
        
        # Save school accounts
        for school in schools:
            acc_path = output_dir / f'school_account_{school["mobile"]}_{timestamp}.json'
            with open(acc_path, 'w') as f:
                json.dump({
                    'schoolName': school['name'],
                    'principalName': school['principal'],
                    'address': school['address'],
                    'mobile': school['mobile'],
                    'password': school['password'],
                    'editorPassword': school['editor_password']
                }, f, indent=2)
            output_files[f'account_{school["mobile"]}'] = str(acc_path)
        
        print(f"Created sample dataset with {len(all_entries)} entries across {n_schools} schools")
        print(f"Files saved to: {output_dir}")
        
        return output_files


def main():
    parser = argparse.ArgumentParser(description='Data Collection for Zero Waste Initiative')
    parser.add_argument('--sample', action='store_true', help='Create sample dataset')
    parser.add_argument('--entries', type=int, default=500, help='Number of entries')
    parser.add_argument('--schools', type=int, default=3, help='Number of schools')
    parser.add_argument('--output', type=str, default='assets/datasets/local', help='Output directory')
    parser.add_argument('--firebase', action='store_true', help='Fetch from Firebase (requires auth)')
    parser.add_argument('--school-mobile', type=str, help='School mobile for Firebase export')
    
    args = parser.parse_args()
    
    if args.sample:
        collector = LocalDataCollector(args.output)
        collector.create_sample_dataset(args.entries, args.schools, args.output)
    elif args.firebase and args.school_mobile:
        collector = FirebaseDataCollector()
        collector.export_school_data(args.school_mobile)
    else:
        print("Use --sample to create sample data")
        print("Use --firebase --school-mobile <mobile> to export from Firebase")


if __name__ == '__main__':
    main()