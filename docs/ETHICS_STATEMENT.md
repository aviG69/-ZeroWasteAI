# AI Ethics Statement
## Zero Waste Initiative - AI Enhanced System

**Project**: Class 11 Artificial Intelligence (CBSE Subject Code 417)  
**Date**: December 2025  
**Version**: 1.0

---

## 1. Ethical AI Principles

This project adheres to the following ethical AI principles as outlined in the CBSE AI Curriculum and international best practices:

### 1.1 Transparency
- All AI predictions include confidence scores
- Recommendation reasoning is explicitly displayed
- Anomaly detection logic is documented and explainable
- Model cards provide technical specifications and limitations

### 1.2 Fairness & Non-Discrimination
- No demographic data (gender, caste, religion, economic status) used
- Waste classification based solely on visual features
- Recommendations based on performance metrics, not identity
- Equal access to AI features for all classes/sections

### 1.3 Privacy & Data Protection
- **No Personal Identifiable Information (PII)** in training data
- Student names anonymized in analytics (hashed)
- Teacher names used only for entry attribution
- All data remains within school's Firebase project
- No cross-school data sharing or aggregation
- Images processed locally in browser (TensorFlow.js)

### 1.4 Accountability
- Human-in-the-loop: Teacher verification required for all actions
- Anomaly detection flags for review, not automatic correction
- Audit trail via Firebase timestamps
- Clear escalation path for AI errors

### 1.5 Safety & Reliability
- Models validated on held-out test sets
- Confidence thresholds prevent low-certainty actions
- Graceful degradation when AI unavailable
- Fallback to rule-based logic when models fail

### 1.6 Environmental Responsibility
- Models optimized for edge deployment (low compute)
- Quantized TensorFlow.js model (4× smaller)
- Encourages waste reduction through gamification
- Carbon footprint minimized via efficient architectures

---

## 2. Data Ethics

### 2.1 Data Collection
| Data Type | Collected | Purpose | Retention |
|-----------|-----------|---------|-----------|
| Waste quantities (kg) | ✅ Yes | Core tracking, ML training | School year |
| Waste types | ✅ Yes | Classification, forecasting | School year |
| Timestamps | ✅ Yes | Temporal analysis, anomaly detection | School year |
| Class/Section | ✅ Yes | Leaderboards, recommendations | School year |
| Points/Badges | ✅ Yes | Gamification, progress tracking | School year |
| Student Names | ⚠️ Anonymized | Entry attribution only | Not stored in AI |
| Teacher Names | ⚠️ Anonymized | Entry attribution only | Not stored in AI |
| Photos (classifier) | 🔒 Browser-only | Real-time classification | Not stored |

### 2.2 Data Minimization
- Only necessary fields extracted for each model
- Raw entries not stored in AI pipeline (processed on-the-fly)
- Aggregated statistics preferred over raw data

### 2.3 Consent & Control
- Implicit consent via school participation in Zero Waste Initiative
- Teachers control data entry and verification
- Students can request data review via teachers
- School administration can export/delete school data

---

## 3. Model-Specific Ethics

### 3.1 Waste Classifier
**Risks Identified:**
- Misclassification could lead to incorrect disposal
- Bias toward common waste types in training data
- Low confidence predictions acted upon

**Mitigations:**
- Top-3 predictions shown (not just top-1)
- Confidence thresholds displayed prominently
- "Ask teacher" guidance for low confidence
- Balanced synthetic training data (100+/class)
- Teacher verification workflow in app

### 3.2 Trend Predictor
**Risks Identified:**
- Forecast errors could cause over/under-preparation
- Seasonal patterns may not generalize
- Propensity to predict status quo

**Mitigations:**
- Two methods (LSTM + Prophet) for cross-validation
- Prediction intervals shown (where available)
- Historical accuracy metrics displayed
- Teacher judgment required for operational decisions
- Regular retraining with new data

### 3.3 Recommendation Engine
**Risks Identified:**
- Could reinforce existing inequalities between classes
- May prioritize point-maximization over genuine impact
- Peer comparisons could demotivate lower-performing classes

**Mitigations:**
- Recommendations include waste reduction (not just points)
- Peer comparisons framed as learning opportunities
- Multiple recommendation types ensure balance
- Confidence scores prevent over-reliance
- Teacher can override or dismiss recommendations

### 3.4 Anomaly Detector
**Risks Identified:**
- False positives could create alert fatigue
- False negatives miss real errors
- Could be used to penalize students/teachers

**Mitigations:**
- Severity levels prevent alert fatigue
- Anomalies flagged for review, not punishment
- "Verified" workflow for confirmed correct entries
- Transparent anomaly types and reasoning
- Human judgment required for all resolutions

---

## 4. Deployment Ethics

### 4.1 Access Control
- AI features require **Editor mode** (password protected)
- Viewer mode users cannot trigger AI actions
- School-level isolation via Firebase security rules
- API server can be restricted to school network

### 4.2 Monitoring & Auditing
- All AI API calls logged with timestamps
- Model predictions stored for audit trail
- Anomaly detection results persisted
- Regular accuracy monitoring on new data

### 4.3 Incident Response
- Clear process for reporting AI errors
- Teacher can disable AI features per class
- Rollback capability for model versions
- Escalation to project maintainers

---

## 5. Societal Impact Assessment

### 5.1 Positive Impacts
✅ **Environmental**: Increased waste segregation, recycling, composting  
✅ **Educational**: Students learn AI concepts through real application  
✅ **Behavioral**: Gamification drives sustainable habits  
✅ **Empowerment**: Data-driven decision making for teachers  
✅ **Scalability**: Architecture supports multi-school deployment  

### 5.2 Potential Negative Impacts
⚠️ **Gamification Overreach**: Points focus may overshadow environmental values  
⚠️ **Technical Dependency**: System failure could disrupt waste tracking  
⚠️ **Data Quality**: Garbage in, garbage out - requires diligent entry  
⚠️ **Equity**: Schools with fewer resources may struggle to adopt  

### 5.3 Mitigation Strategies
- Regular teacher training on pedagogical use
- Offline-capable design (PWA + local inference)
- Open-source code for community adaptation
- Low hardware requirements (runs on any browser)

---

## 6. Compliance

### 6.1 CBSE AI Curriculum Alignment
- **Unit 1**: AI Ethics chapter - implemented throughout
- **Unit 2**: Project cycle - documented in methodology
- **Unit 3**: Neural networks - MobileNetV2, LSTM
- **Unit 4**: Python for AI - All code in Python
- **Unit 5**: AI Ethics - This document

### 6.2 Legal & Regulatory
- **IT Act 2000**: Data protection principles followed
- **DPDP Act 2023**: Privacy by design, minimal data
- **School Policies**: Aligned with typical school IT policies
- **No COPPA/GDPR**: No children's personal data processed by AI

---

## 7. Continuous Improvement

### 7.1 Ethics Review Cycle
| Frequency | Activity |
|-----------|----------|
| Monthly | Teacher feedback on AI usefulness |
| Quarterly | Model accuracy audit on new data |
| Semi-annually | Full ethics review with stakeholders |
| Annually | Curriculum alignment verification |

### 7.2 Feedback Channels
- In-app "Report AI Issue" button (planned)
- Teacher dashboard for AI performance
- Student focus groups (periodic)
- Open GitHub issues for technical community

---

## 8. Commitment Statement

**We, the developers of the Zero Waste Initiative AI Enhancement, commit to:**

1. **Prioritize student and environmental welfare** over technical metrics
2. **Maintain transparency** in all AI decision-making
3. **Protect privacy** through data minimization and local processing
4. **Ensure fairness** by avoiding demographic bias and equal access
5. **Enable human agency** through verification workflows and override capabilities
6. **Minimize environmental impact** of AI computation
7. **Welcome scrutiny** through open documentation and feedback channels
8. **Evolve responsibly** with regular ethics reviews and stakeholder input

---

## 9. Contact for Ethics Concerns

| Role | Contact Method |
|------|----------------|
| Teacher Guide | School email / staff room |
| Project Maintainer | GitHub Issues / project email |
| School Administration | Principal's office |
| CBSE Coordinator | Regional CBSE office |

---

## 10. References

1. CBSE Class 11 AI Curriculum - Unit 5: AI Ethics
2. IEEE Ethically Aligned Design (2019)
3. EU AI Act Risk Framework (2024)
4. Google AI Principles (2018)
5. UNICEF Policy Guidance on AI for Children (2021)
6. DPDP Act 2023 (India)
7. Model Card Toolkit (Google, 2020)

---

*This Ethics Statement is a living document. Version 1.0 reflects the state at project submission. Updates will be made based on deployment experience and stakeholder feedback.*

**Approved by**: [Teacher Name]  
**Date**: [Submission Date]  
**Project**: Zero Waste Initiative AI Enhancement  
**Class**: 11 | **Subject**: AI (417)