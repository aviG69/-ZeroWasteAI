# User Guide
## Zero Waste Initiative - AI Enhanced Features

---

## Overview

This guide explains how to use the new AI-powered features in the Zero Waste Initiative web application. The AI system provides four main capabilities:

1. **📸 Waste Classifier** - Identify waste type from photos
2. **📈 Trend Predictions** - Forecast waste generation
3. **💡 Smart Recommendations** - Personalized improvement suggestions
4. **⚠ Anomaly Detection** - Find data entry errors

---

## Getting Started

### Accessing AI Features

1. Open the Zero Waste Initiative web app
2. Log in as **Editor** (AI features require editor access)
3. Look for the **🤖 AI Insights** tab in the left sidebar
4. Click to open the AI dashboard

### Requirements
- Modern browser (Chrome, Firefox, Safari, Edge)
- Internet connection for API calls
- Editor password for full access

---

## 1. Waste Classifier

### What it does
Upload a photo of waste and the AI will identify which of the 10 categories it belongs to, with confidence scores.

### How to use
1. Go to **AI Insights** → **Waste Classifier**
2. Click **"Choose File"** or drag & drop an image
3. Supported formats: JPG, PNG, WebP (max 5MB)
4. Click **"🔍 Classify Waste"**
5. View top 3 predictions with confidence bars

### Waste Categories
| Category | Examples | Disposal Guidance |
|----------|----------|-------------------|
| ♻️ PET Bottles | Water bottles, soda bottles | Rinse → Recycle bin |
| 📦 HDPE Containers | Milk jugs, detergent bottles | Rinse → Recycle bin |
| 🛍️ LDPE Bags | Plastic bags, cling wrap | Clean → Recycle or eco-brick |
| 🥤 PP Caps | Bottle caps, yogurt cups | Collect for recycling |
| 🔧 PVC | Pipes, vinyl | Special recycling |
| 🗂️ Mixed Plastic | Unidentifiable mixed | Check local guidelines |
| 🍿 Multi-layer | Chip packets, tetra packs | Eco-brick or authorized recycler |
| 🌱 Organic Waste | Food scraps, garden waste | Compost pit/bin |
| 🔩 Metal Waste | Cans, foil, caps | Rinse → Metal recycling |
| ❓ Other | Uncategorized | Ask teacher |

### Tips for Better Results
- ✅ Use good lighting (natural light best)
- ✅ Place waste on plain background
- ✅ Include whole object in frame
- ✅ Clean waste before photographing
- ❌ Avoid blurry or dark photos
- ❌ Don't include multiple waste types in one photo

### Understanding Results
- **Confidence > 80%**: High confidence, trust the prediction
- **Confidence 50-80%**: Moderate, consider second choice
- **Confidence < 50%**: Low, retake photo or ask teacher

---

## 2. Trend Predictions

### What it does
Forecasts how much waste your school will generate in the next 7 or 30 days, broken down by waste type.

### How to use
1. Go to **AI Insights** → **Trend Predictions**
2. Select **Prediction Horizon**: 7 days or 30 days
3. Select **Method**: 
   - **LSTM Neural Network** - Better for short-term, captures recent patterns
   - **Prophet** - Better for seasonal trends, interpretable
4. Click **"📊 Generate Forecast"**
5. View summary cards and daily breakdown table

### Interpreting Forecasts
- **Total Predicted**: Sum over the forecast period
- **Daily Average**: Typical day amount
- **Trend Indicator**: 📈 Increasing, 📉 Decreasing, ➡️ Stable
- **Expand "View Daily Predictions"** for day-by-day table

### When to Use Each Method
| Situation | Recommended Method |
|-----------|-------------------|
| Next week planning | LSTM (7-day) |
| Monthly report | Prophet (30-day) |
| Exam weeks (seasonal) | Prophet |
| Sudden campaign changes | LSTM |

### Using Forecasts
- **Plan collection drives** on high-prediction days
- **Schedule recycler pickups** based on plastic forecast
- **Prepare compost capacity** for organic forecast
- **Set class targets** using predicted totals

---

## 3. Smart Recommendations

### What it does
Analyzes your class's performance and gives personalized, prioritized action items to improve waste management and earn more points/badges.

### How to use
1. Go to **AI Insights** → **Smart Recommendations**
2. Click **"🎯 Get Recommendations"**
3. System automatically uses your current class data
4. View recommendation cards with priority badges

### Recommendation Types

#### 🔴 High Priority (Do Now)
- Class eligible for reward redemption
- Close to earning a badge
- Major waste composition imbalance

#### 🟡 Medium Priority (This Week)
- New activity type to try
- Peer class outperforming you
- Recycling rate below 40%

#### 🟢 Low Priority (When Possible)
- Long-term waste reduction
- Advanced badge strategies
- School-wide initiatives

### Each Recommendation Shows
- **Title** - What to do
- **Description** - Why it matters
- **Expected Impact** - Points/badges/improvement
- **Action Items** - Step-by-step checklist
- **Confidence** - How sure the AI is (50-95%)

### Example Recommendations
> **🎯 Target: Recycling Expert Badge**
> *Progress: 65% (98/150 kg plastic recycled)*
> **Actions:**
> 1. Organize eco-brick making session
> 2. Partner with local recycler for pickup
> 3. Track plastic recycled weekly
> **Impact:** +5% points multiplier + badge unlock

> **🔴 Redeem Reward Now!**
> *Class has 520 points and 1 unused badge*
> **Actions:**
> 1. Go to Rewards tab
> 2. Select "Tree Plantation Session"
> 3. Confirm with teacher approval
> **Impact:** Class gets reward + motivation boost

---

## 4. Anomaly Detection

### What it does
Scans recent waste entries for unusual patterns that might indicate data entry errors, duplicate entries, or genuinely exceptional events.

### How to use
1. Go to **AI Insights** → **Anomaly Detection**
2. Click **"🔍 Scan for Anomalies"**
3. System analyzes last 100 entries
4. Review flagged anomalies by severity

### Anomaly Types

| Type | Icon | What it Means | Action |
|------|------|---------------|--------|
| **Spike** | 📈 | Unusually high waste/points | Verify weighing scale, re-enter if wrong |
| **Drop** | 📉 | Unusually low values | Check if activity was incomplete |
| **Pattern Break** | 🔄 | Doesn't match class history | Review all fields for errors |
| **Inconsistent** | ⚠️ | Points don't match calculation | Recalculate: (base + bonus + trend) × multiplier |
| **Out of Hours** | 🕐 | Logged outside 7AM-5PM | Confirm after-school activity or fix time |
| **Weekend Entry** | 📅 | Logged on Saturday/Sunday | Verify date or confirm weekend event |
| **Unusual Combo** | 🎯 | Rare waste mix (e.g., only plastic) | Confirm other categories were truly zero |

### Severity Levels
- 🔴 **Critical** - Calculation errors, must fix immediately
- 🟠 **High** - Large spikes/drops, review within 24h
- 🟡 **Medium** - Pattern breaks, review this week
- 🔵 **Low** - Informational (weekend, out of hours)

### Resolving Anomalies
1. Click on anomaly to see details
2. Check the original entry in the main app
3. If error: Delete and re-enter correctly
3. If correct: Mark as "verified" (future feature)
4. Re-scan to confirm resolution

---

## 5. Model Information

### Viewing Model Status
The **Model Information** panel at the bottom of AI Insights shows:
- ✅ **Available** - Model loaded and working
- ❌ **Not Loaded** - Model files missing or error

### Models Status
| Model | Purpose | Browser/Server |
|-------|---------|----------------|
| Waste Classifier | Image classification | Browser (TF.js) |
| Trend Predictor | Forecasting | Server (API) |
| Recommendations | Suggestions | Server (API) |
| Anomaly Detection | Error finding | Server (API) |

---

## 6. Troubleshooting

### Common Issues

#### "Model not loaded" error
- **Cause**: Model files not deployed
- **Fix**: Contact teacher/admin to run `python main.py export`

#### "API connection failed"
- **Cause**: API server not running
- **Fix**: Start server with `python main.py serve`

#### Low classification confidence
- **Cause**: Poor photo quality
- **Fix**: Retake with better lighting, plain background

#### No recommendations showing
- **Cause**: Insufficient class data (< 5 entries)
- **Fix**: Log more waste activities first

#### Anomalies not detecting
- **Cause**: Need training data (20+ clean entries)
- **Fix**: System auto-trains on first scan

### Getting Help
1. Check **Model Information** panel for status
2. Ask teacher to verify API server is running
3. Report bugs via school IT support
4. Check browser console (F12) for error details

---

## 7. Best Practices

### For Students
1. **Log activities daily** - More data = better AI
2. **Clean waste before logging** - Earns +20 pts/kg bonus
3. **Use waste classifier** - Learn proper segregation
4. **Check recommendations weekly** - Stay on track for badges
5. **Report anomalies** - Help improve data quality

### For Teachers
1. **Verify student entries** - Especially high-point ones
2. **Monitor anomaly alerts** - Fix data errors promptly
3. **Use trend forecasts** - Plan recycler pickups, compost capacity
4. **Encourage competition** - AI shows peer comparisons
5. **Review school insights** - Strategic planning

### For School Administrators
1. **Track school-wide metrics** - AI dashboard shows totals
2. **Set collection targets** - Based on forecasts
3. **Recognize top classes** - AI identifies leaders
4. **Plan infrastructure** - Bins, compost pits, recycling partnerships
5. **Report to authorities** - AI generates exportable reports

---

## 8. Privacy & Ethics

### Data Used by AI
- ✅ Waste quantities, types, timestamps
- ✅ Class/section, points, badges
- ✅ Aggregated school totals
- ❌ Student names (anonymized in analytics)
- ❌ Personal photos (classifier runs in browser)
- ❌ Teacher names (only for entry attribution)

### Your Rights
- Data stays within your school's Firebase
- No cross-school data sharing
- Teacher verification required for all actions
- You can request data deletion via teacher

### AI Transparency
- Confidence scores shown with every prediction
- Recommendation reasoning explained
- Anomaly detection logic documented
- Model cards available in documentation

---

## 9. Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Alt + A` | Open AI Insights tab |
| `Alt + C` | Focus waste classifier upload |
| `Alt + T` | Focus trend prediction |
| `Alt + R` | Get recommendations |
| `Alt + D` | Detect anomalies |
| `Esc` | Close modals/panels |

---

## 10. Version Information

**Current Version**: 1.0.0  
**Models**: MobileNetV2 (classifier), LSTM+Prophet (trends), Rules+CF (recommendations), IF+LOF (anomalies)  
**Last Updated**: December 2025  
**Compatibility**: Zero Waste Initiative v2.0+

---

## Quick Reference Card

```
🤖 AI INSIGHTS QUICK START

1. WASTE CLASSIFIER
   📸 Upload photo → 🔍 Classify → ✅ Top 3 results
   💡 Tip: Clean waste, good lighting, plain background

2. TREND PREDICTIONS
   📅 Select 7/30 days → 🧠 Choose LSTM/Prophet → 📊 Generate
   💡 Use: Plan pickups, set targets, prepare capacity

3. RECOMMENDATIONS
   🎯 Click "Get Recommendations" → 📋 Review cards
   💡 Priority: 🔴 High → 🟡 Medium → 🟢 Low

4. ANOMALY DETECTION
   🔍 Click "Scan for Anomalies" → ⚠️ Review by severity
   💡 Fix: 🔴 Critical first, then 🟠 High

NEED HELP? Ask your teacher or check Model Information panel
```

---

*Zero Waste Initiative AI User Guide v1.0*  
*For CBSE Class 11 AI Project (Subject Code 417)*  
*Questions? Contact your teacher or school IT support*