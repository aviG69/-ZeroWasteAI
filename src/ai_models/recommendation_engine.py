"""
Recommendation Engine for Zero Waste Initiative
Class 11 AI Project - CBSE 417

This module implements AI-driven smart recommendations for waste management
activities, personalized per class based on their performance, badges,
and waste composition patterns.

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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans


class RecommendationType(Enum):
    ACTIVITY_SUGGESTION = "activity_suggestion"
    REWARD_OPTIMIZATION = "reward_optimization"
    BADGE_STRATEGY = "badge_strategy"
    WASTE_REDUCTION = "waste_reduction"
    PEER_COMPARISON = "peer_comparison"


@dataclass
class Recommendation:
    """Structured recommendation output."""
    type: str
    title: str
    description: str
    priority: int  # 1=high, 2=medium, 3=low
    action_items: List[str]
    expected_impact: str
    confidence: float
    metadata: Dict = None
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d['type'] = self.type.value if isinstance(self.type, RecommendationType) else self.type
        return d


class WasteRecommendationEngine:
    """
    AI-powered recommendation engine for Zero Waste Initiative.
    
    Generates personalized recommendations based on:
    - Class waste composition and trends
    - Badge progress and requirements
    - Leaderboard position and peer comparison
    - Reward redemption optimization
    - Seasonal patterns and school calendar
    """
    
    def __init__(self):
        self.reward_threshold = 500
        self.class_multipliers = {
            'VI': 1.30, 'VII': 1.25, 'VIII': 1.20,
            'IX': 1.15, 'X': 1.10, 'XI': 1.05, 'XII': 1.00
        }
        self.badge_requirements = {
            'beginner': {'entryCount': 5, 'desc': 'Log 5 waste-management activities'},
            'recycler': {'plasticRecycled': 150, 'desc': 'Recycle 150 kg of plastic'},
            'compost': {'organic': 150, 'desc': 'Compost 150 kg of organic waste'},
            'guardian': {'plastic': 300, 'desc': 'Divert 300 kg of plastic from landfill'},
            'champion': {'lifetimePoints': 3000, 'desc': 'Earn 3,000 lifetime points'},
            'leader': {'lifetimePoints': 6000, 'desc': 'Earn 6,000 lifetime points'}
        }
        self.badge_multiplier_step = 0.05
        
        # Activity templates for suggestions
        self.activity_templates = {
            'segregation': {
                'name': 'Waste Segregation Drive',
                'description': 'Organize a class-wide waste segregation activity during lunch break',
                'typical_points': '50-200 pts/kg',
                'requirements': ['Gloves', 'Segregation bins', 'Weighing scale'],
                'best_for': ['High plastic waste', 'Low segregation entries']
            },
            'organic': {
                'name': 'Composting Workshop',
                'description': 'Convert canteen/kitchen waste to compost using pit or bin method',
                'typical_points': '50 pts/kg',
                'requirements': ['Compost pit/bin', 'Organic waste', 'Turning tool'],
                'best_for': ['High organic waste', 'Gardening club', 'Science projects']
            },
            'recycling': {
                'name': 'Eco-Brick Making',
                'description': 'Create eco-bricks from clean plastic waste for school projects',
                'typical_points': '25-35 pts/kg',
                'requirements': ['Clean plastic bottles', 'Non-recyclable plastic', 'Sticks for packing'],
                'best_for': ['High plastic waste', 'Art/tech classes', 'Creative projects']
            }
        }
    
    def analyze_class_profile(
        self,
        class_stats: Dict,
        school_stats: Dict,
        all_classes: List[Dict]
    ) -> Dict:
        """
        Analyze a class's waste profile to identify strengths and gaps.
        
        Args:
            class_stats: Statistics for the target class
            school_stats: School-wide aggregated statistics
            all_classes: List of all class statistics for comparison
            
        Returns:
            Profile analysis dictionary
        """
        
        profile = {
            'class_id': f"{class_stats.get('cls', '')}-{class_stats.get('sec', '')}",
            'total_points': class_stats.get('points', 0),
            'lifetime_points': class_stats.get('lifetimePoints', 0),
            'entry_count': class_stats.get('entryCount', 0),
            'waste_composition': {},
            'badge_progress': {},
            'rank': None,
            'percentile': None,
            'strengths': [],
            'gaps': [],
            'trends': {}
        }
        
        # Waste composition
        total_waste = (class_stats.get('plastic', 0) + 
                      class_stats.get('organic', 0) + 
                      class_stats.get('metal', 0))
        if total_waste > 0:
            profile['waste_composition'] = {
                'plastic_pct': round(class_stats.get('plastic', 0) / total_waste * 100, 1),
                'organic_pct': round(class_stats.get('organic', 0) / total_waste * 100, 1),
                'metal_pct': round(class_stats.get('metal', 0) / total_waste * 100, 1),
                'recycling_rate': round(
                    class_stats.get('plasticRecycled', 0) / max(class_stats.get('plastic', 1), 1) * 100, 1
                )
            }
        
        # Badge progress
        for badge_id, req in self.badge_requirements.items():
            for key, target in req.items():
                if key == 'desc':
                    continue
                current = class_stats.get(key, 0)
                profile['badge_progress'][badge_id] = {
                    'current': current,
                    'target': target,
                    'progress_pct': round(min(current / target * 100, 100), 1) if target > 0 else 0,
                    'achieved': current >= target,
                    'description': req['desc']
                }
        
        # Rank and percentile
        ranked = sorted([c for c in all_classes if c.get('entryCount', 0) > 0], 
                       key=lambda x: x.get('points', 0), reverse=True)
        for i, c in enumerate(ranked):
            if c.get('cls') == class_stats.get('cls') and c.get('sec') == class_stats.get('sec'):
                profile['rank'] = i + 1
                profile['percentile'] = round((1 - i / len(ranked)) * 100, 1) if ranked else 0
                break
        
        # Identify strengths and gaps
        if profile['waste_composition'].get('recycling_rate', 0) > 50:
            profile['strengths'].append('High plastic recycling rate')
        elif profile['waste_composition'].get('plastic_pct', 0) > 60:
            profile['gaps'].append('Low plastic recycling - focus on recycling activities')
        
        if class_stats.get('organic', 0) > class_stats.get('plastic', 0):
            profile['strengths'].append('Strong organic waste management')
        elif profile['waste_composition'].get('organic_pct', 0) < 20:
            profile['gaps'].append('Low organic waste composting')
        
        if class_stats.get('entryCount', 0) >= 10:
            profile['strengths'].append('Consistent activity logging')
        elif class_stats.get('entryCount', 0) < 5:
            profile['gaps'].append('Need more regular activity entries')
        
        # Points vs threshold
        if class_stats.get('points', 0) >= self.reward_threshold:
            profile['strengths'].append('Eligible for reward redemption')
        else:
            needed = self.reward_threshold - class_stats.get('points', 0)
            profile['gaps'].append(f'Need {needed} more points for reward')
        
        return profile
    
    def generate_recommendations(
        self,
        class_stats: Dict,
        school_stats: Dict,
        all_classes: List[Dict],
        max_recommendations: int = 5
    ) -> List[Recommendation]:
        """
        Generate prioritized recommendations for a class.
        
        Args:
            class_stats: Target class statistics
            school_stats: School-wide statistics
            all_classes: All classes for peer comparison
            max_recommendations: Maximum number of recommendations
            
        Returns:
            List of Recommendation objects sorted by priority
        """
        
        profile = self.analyze_class_profile(class_stats, school_stats, all_classes)
        recommendations = []
        
        # 1. Activity suggestions based on waste composition
        recommendations.extend(self._suggest_activities(profile, class_stats))
        
        # 2. Badge strategy recommendations
        recommendations.extend(self._suggest_badge_strategy(profile, class_stats))
        
        # 3. Reward optimization
        recommendations.extend(self._suggest_reward_optimization(profile, class_stats))
        
        # 4. Waste reduction strategies
        recommendations.extend(self._suggest_waste_reduction(profile, class_stats))
        
        # 5. Peer comparison insights
        recommendations.extend(self._suggest_peer_insights(profile, all_classes))
        
        # Sort by priority and confidence
        recommendations.sort(key=lambda r: (r.priority, -r.confidence))
        
        return recommendations[:max_recommendations]
    
    def _suggest_activities(self, profile: Dict, class_stats: Dict) -> List[Recommendation]:
        """Suggest waste management activities based on profile."""
        recs = []
        
        plastic_pct = profile['waste_composition'].get('plastic_pct', 0)
        organic_pct = profile['waste_composition'].get('organic_pct', 0)
        recycling_rate = profile['waste_composition'].get('recycling_rate', 0)
        
        # High plastic, low recycling -> suggest recycling
        if plastic_pct > 50 and recycling_rate < 40:
            template = self.activity_templates['recycling']
            recs.append(Recommendation(
                type=RecommendationType.ACTIVITY_SUGGESTION,
                title=template['name'],
                description=template['description'],
                priority=1,
                action_items=[
                    'Collect clean plastic bottles and wrappers',
                    'Organize eco-brick making session during activity period',
                    'Track plastic used and bricks produced',
                    'Submit recycling entry with cement/water details for bonus points'
                ],
                expected_impact=f'Increase recycling rate from {recycling_rate:.0f}% to 60%+',
                confidence=0.85,
                metadata={'activity_type': 'recycling', 'template': template}
            ))
        
        # High organic, no composting -> suggest organic
        if organic_pct > 30 and class_stats.get('organic', 0) < 50:
            template = self.activity_templates['organic']
            recs.append(Recommendation(
                type=RecommendationType.ACTIVITY_SUGGESTION,
                title=template['name'],
                description=template['description'],
                priority=1,
                action_items=[
                    'Set up compost bin/pit in school garden',
                    'Collect canteen/kitchen waste daily',
                    'Monitor temperature and moisture weekly',
                    'Submit organic entry with method used'
                ],
                expected_impact='Earn 50 pts/kg composted + Compost Champion badge progress',
                confidence=0.8,
                metadata={'activity_type': 'organic', 'template': template}
            ))
        
        # Low entries overall -> suggest segregation drive
        if class_stats.get('entryCount', 0) < 5:
            template = self.activity_templates['segregation']
            recs.append(Recommendation(
                type=RecommendationType.ACTIVITY_SUGGESTION,
                title=template['name'],
                description=template['description'],
                priority=2,
                action_items=[
                    'Assign student waste monitors per section',
                    'Conduct segregation during lunch for 1 week',
                    'Weigh and log each category separately',
                    'Clean plastic for +20 pts/kg bonus'
                ],
                expected_impact='Quick points + Eco Beginner badge (5 entries)',
                confidence=0.9,
                metadata={'activity_type': 'segregation', 'template': template}
            ))
        
        return recs
    
    def _suggest_badge_strategy(self, profile: Dict, class_stats: Dict) -> List[Recommendation]:
        """Suggest which badges to target next."""
        recs = []
        
        # Find closest unachieved badges
        unachieved = [
            (badge_id, info) for badge_id, info in profile['badge_progress'].items()
            if not info['achieved']
        ]
        
        # Sort by progress (closest first)
        unachieved.sort(key=lambda x: -x[1]['progress_pct'])
        
        for badge_id, info in unachieved[:2]:  # Top 2 closest
            needed = info['target'] - info['current']
            
            # Determine activity to focus on
            if badge_id == 'recycler':
                activity = 'recycling (eco-bricks, authorized recycler)'
                metric = 'plasticRecycled'
            elif badge_id == 'compost':
                activity = 'organic waste composting'
                metric = 'organic'
            elif badge_id == 'guardian':
                activity = 'plastic segregation + recycling'
                metric = 'plastic'
            elif badge_id == 'beginner':
                activity = 'any waste management activity'
                metric = 'entryCount'
            elif badge_id in ['champion', 'leader']:
                activity = 'consistent high-point activities'
                metric = 'lifetimePoints'
            else:
                activity = 'waste management activities'
                metric = 'points'
            
            recs.append(Recommendation(
                type=RecommendationType.BADGE_STRATEGY,
                title=f'Target: {badge_id.replace("_", " ").title()} Badge',
                description=f'{info["progress_pct"]:.0f}% complete - {info["description"]}',
                priority=1 if info['progress_pct'] > 50 else 2,
                action_items=[
                    f'Focus on {activity}',
                    f'Need {needed:.0f} more {metric.replace("_", " ")} to unlock',
                    'Each badge gives +5% points multiplier permanently',
                    'Badges can be redeemed for rewards (one-time use)'
                ],
                expected_impact=f'Permanent +{self.badge_multiplier_step*100:.0f}% points multiplier + reward unlock',
                confidence=0.75,
                metadata={'badge_id': badge_id, 'progress': info['progress_pct'], 'needed': needed}
            ))
        
        return recs
    
    def _suggest_reward_optimization(self, profile: Dict, class_stats: Dict) -> List[Recommendation]:
        """Suggest reward redemption strategy."""
        recs = []
        
        points = class_stats.get('points', 0)
        available_badges = [
            b for b, info in profile['badge_progress'].items() 
            if info['achieved'] and not info.get('redeemed', False)
        ]
        
        if points >= self.reward_threshold and available_badges:
            recs.append(Recommendation(
                type=RecommendationType.REWARD_OPTIMIZATION,
                title='Redeem Reward Now!',
                description=f'Class has {points:,} points and {len(available_badges)} unused badge(s)',
                priority=1,
                action_items=[
                    'Go to Rewards section in the app',
                    'Select a reward (Games Period, Tree Plantation, Eco-Art, etc.)',
                    'Use one badge to unlock the reward',
                    f'Spend {self.reward_threshold:,} points (points reset, badge consumed)'
                ],
                expected_impact='Class gets chosen reward + motivation boost',
                confidence=0.95,
                metadata={'points': points, 'available_badges': available_badges}
            ))
        elif points >= self.reward_threshold and not available_badges:
            recs.append(Recommendation(
                type=RecommendationType.REWARD_OPTIMIZATION,
                title='Earn a Badge to Unlock Rewards',
                description=f'Class has {points:,} points but no unused badges for redemption',
                priority=1,
                action_items=[
                    'Check Badge Guide on Leaderboard for achievable badges',
                    'Focus on nearest badge (Recycler, Compost, or Guardian)',
                    'Once badge earned, redeem reward immediately'
                ],
                expected_impact='Enable reward redemption capability',
                confidence=0.8,
                metadata={'points': points}
            ))
        else:
            needed = self.reward_threshold - points
            recs.append(Recommendation(
                type=RecommendationType.REWARD_OPTIMIZATION,
                title=f'Build Points for Reward ({needed:,} more needed)',
                description=f'Current: {points:,} pts | Target: {self.reward_threshold:,} pts',
                priority=2,
                action_items=[
                    'Log daily segregation activities (50 pts/kg)',
                    'Focus on cleaned plastic for +20 pts/kg bonus',
                    'Higher classes (VI-VIII) get 1.15x-1.30x multiplier',
                    'Earn badges for additional +5% multiplier each'
                ],
                expected_impact=f'Reach {self.reward_threshold:,} pts threshold for rewards',
                confidence=0.7,
                metadata={'points': points, 'needed': needed}
            ))
        
        return recs
    
    def _suggest_waste_reduction(self, profile: Dict, class_stats: Dict) -> List[Recommendation]:
        """Suggest waste reduction strategies."""
        recs = []
        
        plastic = class_stats.get('plastic', 0)
        organic = class_stats.get('organic', 0)
        total = plastic + organic + class_stats.get('metal', 0)
        
        if total > 200:  # High waste generation
            recs.append(Recommendation(
                type=RecommendationType.WASTE_REDUCTION,
                title='Reduce Waste at Source',
                description=f'Class generates {total:.0f} kg total waste - focus on reduction',
                priority=2,
                action_items=[
                    'Bring reusable water bottles instead of PET bottles',
                    'Use tiffin boxes instead of plastic wrappers',
                    'Segregate at source - clean plastic fetches higher points',
                    'Start "Zero Waste Lunch" challenge once a week'
                ],
                expected_impact='Reduce landfill waste + higher quality recyclables',
                confidence=0.7,
                metadata={'total_waste': total}
            ))
        
        # Specific suggestions based on composition
        if plastic > organic * 2:
            recs.append(Recommendation(
                type=RecommendationType.WASTE_REDUCTION,
                title='Plastic Reduction Campaign',
                description='Plastic dominates waste stream - target single-use plastics',
                priority=2,
                action_items=[
                    'Audit plastic types (bottles, wrappers, caps)',
                    'Replace disposable with reusable alternatives',
                    'Partner with canteen for plastic-free days',
                    'Track reduction in plastic kg over month'
                ],
                expected_impact='Lower plastic waste + higher recycling quality',
                confidence=0.75,
                metadata={'plastic_kg': plastic}
            ))
        
        return recs
    
    def _suggest_peer_insights(self, profile: Dict, all_classes: List[Dict]) -> List[Recommendation]:
        """Generate insights from peer comparison."""
        recs = []
        
        if profile['rank'] and profile['rank'] <= 3:
            recs.append(Recommendation(
                type=RecommendationType.PEER_COMPARISON,
                title=f'🏆 Rank #{profile["rank"]} - Keep Leading!',
                description=f'Class is in top 3 of {len([c for c in all_classes if c.get("entryCount",0)>0])} active classes',
                priority=3,
                action_items=[
                    'Maintain consistent logging to defend position',
                    'Mentor lower-ranked classes (peer learning)',
                    'Aim for Zero-Waste Leader badge (6000 lifetime pts)'
                ],
                expected_impact='Sustain leadership + inspire other classes',
                confidence=0.9,
                metadata={'rank': profile['rank'], 'percentile': profile['percentile']}
            ))
        elif profile['rank'] and profile['percentile'] < 50:
            # Find a similar but better-performing class
            better_classes = [
                c for c in all_classes 
                if c.get('points', 0) > profile['total_points'] 
                and c.get('cls') == profile['class_id'].split('-')[0]
            ]
            if better_classes:
                peer = better_classes[0]
                gap = peer.get('points', 0) - profile['total_points']
                recs.append(Recommendation(
                    type=RecommendationType.PEER_COMPARISON,
                    title=f'Learn from Class {peer.get("cls")}-{peer.get("sec")}',
                    description=f'Same grade, {gap:,} more points - analyze their activities',
                    priority=2,
                    action_items=[
                        'Compare waste composition with peer class',
                        'Adopt their successful activity types',
                        'Coordinate joint waste drives for bonus points'
                    ],
                    expected_impact=f'Close {gap:,} point gap within 2-3 weeks',
                    confidence=0.65,
                    metadata={'peer_class': f"{peer.get('cls')}-{peer.get('sec')}", 'gap': gap}
                ))
        
        return recs
    
    def generate_school_wide_insights(
        self,
        all_classes: List[Dict],
        school_stats: Dict
    ) -> List[Recommendation]:
        """Generate school-wide strategic recommendations."""
        recs = []
        
        active_classes = [c for c in all_classes if c.get('entryCount', 0) > 0]
        total_classes = len(all_classes)
        participation_rate = len(active_classes) / max(total_classes, 1) * 100
        
        if participation_rate < 50:
            recs.append(Recommendation(
                type=RecommendationType.ACTIVITY_SUGGESTION,
                title=f'Boost Participation ({participation_rate:.0f}% classes active)',
                description=f'Only {len(active_classes)} of {total_classes} classes are logging activities',
                priority=1,
                action_items=[
                    'Announce inter-class competition with prizes',
                    'Simplify entry process for new classes',
                    'Assign teacher champions per grade',
                    'Run "First Entry" bonus campaign'
                ],
                expected_impact='Increase active classes to 80%+',
                confidence=0.8,
                metadata={'active': len(active_classes), 'total': total_classes}
            ))
        
        # School-wide waste composition
        total_plastic = school_stats.get('plastic', 0)
        total_organic = school_stats.get('organic', 0)
        total_recycled = school_stats.get('plasticRecycled', 0)
        
        if total_plastic > 0 and total_recycled / total_plastic < 0.3:
            recs.append(Recommendation(
                type=RecommendationType.WASTE_REDUCTION,
                title='School-Wide Recycling Drive',
                description=f'Only {total_recycled/total_plastic*100:.0f}% of plastic is recycled',
                priority=1,
                action_items=[
                    'Place recycling bins in every corridor',
                    'Partner with local recycler for weekly pickup',
                    'Run "Plastic-Free Week" challenge',
                    'Track and display recycling rate on dashboard'
                ],
                expected_impact='Double recycling rate to 60%+',
                confidence=0.75,
                metadata={'recycling_rate': total_recycled/total_plastic*100}
            ))
        
        return recs


def demo_recommendations():
    """Demo with sample data."""
    
    # Sample class stats (matching Zero Waste Initiative structure)
    sample_class = {
        'cls': 'VIII',
        'sec': 'A',
        'points': 420,
        'lifetimePoints': 1200,
        'plastic': 45.5,
        'organic': 28.0,
        'metal': 5.2,
        'plasticRecycled': 12.0,
        'recycleCount': 3,
        'entryCount': 8,
        'students': 5
    }
    
    sample_school = {
        'plastic': 350,
        'organic': 280,
        'metal': 45,
        'plasticRecycled': 95,
        'points': 8500
    }
    
    sample_all_classes = [
        {'cls': 'VI', 'sec': 'A', 'points': 850, 'entryCount': 15, 'plastic': 60, 'organic': 40, 'plasticRecycled': 25},
        {'cls': 'VI', 'sec': 'B', 'points': 720, 'entryCount': 12, 'plastic': 50, 'organic': 35, 'plasticRecycled': 20},
        {'cls': 'VII', 'sec': 'A', 'points': 610, 'entryCount': 10, 'plastic': 45, 'organic': 30, 'plasticRecycled': 15},
        {'cls': 'VIII', 'sec': 'A', 'points': 420, 'entryCount': 8, 'plastic': 45, 'organic': 28, 'plasticRecycled': 12},
        {'cls': 'VIII', 'sec': 'B', 'points': 380, 'entryCount': 7, 'plastic': 40, 'organic': 25, 'plasticRecycled': 10},
        {'cls': 'IX', 'sec': 'A', 'points': 290, 'entryCount': 5, 'plastic': 30, 'organic': 20, 'plasticRecycled': 8},
        {'cls': 'X', 'sec': 'A', 'points': 150, 'entryCount': 3, 'plastic': 15, 'organic': 10, 'plasticRecycled': 3},
    ]
    
    engine = WasteRecommendationEngine()
    
    print("=" * 70)
    print("RECOMMENDATION ENGINE DEMO")
    print("=" * 70)
    print(f"\nTarget Class: {sample_class['cls']}-{sample_class['sec']}")
    print(f"Current Points: {sample_class['points']:,}")
    print(f"Lifetime Points: {sample_class['lifetimePoints']:,}")
    print(f"Entries: {sample_class['entryCount']}")
    print()
    
    # Generate recommendations
    recs = engine.generate_recommendations(
        sample_class, sample_school, sample_all_classes, max_recommendations=6
    )
    
    for i, rec in enumerate(recs, 1):
        print(f"\n--- Recommendation {i} [{rec.type.value}] ---")
        print(f"Title: {rec.title}")
        print(f"Priority: {rec.priority} | Confidence: {rec.confidence:.0%}")
        print(f"Description: {rec.description}")
        print(f"Expected Impact: {rec.expected_impact}")
        print("Action Items:")
        for item in rec.action_items:
            print(f"  • {item}")
    
    # School-wide insights
    print("\n" + "=" * 70)
    print("SCHOOL-WIDE INSIGHTS")
    print("=" * 70)
    
    school_recs = engine.generate_school_wide_insights(sample_all_classes, sample_school)
    for i, rec in enumerate(school_recs, 1):
        print(f"\n--- School Recommendation {i} ---")
        print(f"Title: {rec.title}")
        print(f"Description: {rec.description}")
        for item in rec.action_items:
            print(f"  • {item}")


def main():
    parser = argparse.ArgumentParser(description='Recommendation Engine Demo')
    parser.add_argument('--demo', action='store_true', help='Run demo with sample data')
    parser.add_argument('--class-data', type=str, help='Path to class stats JSON')
    parser.add_argument('--school-data', type=str, help='Path to school stats JSON')
    parser.add_argument('--all-classes', type=str, help='Path to all classes JSON')
    parser.add_argument('--output', type=str, help='Output JSON file for recommendations')
    
    args = parser.parse_args()
    
    if args.demo:
        demo_recommendations()
    else:
        print("Use --demo to see sample recommendations")
        print("Or provide --class-data, --school-data, --all-classes for custom data")


if __name__ == '__main__':
    main()