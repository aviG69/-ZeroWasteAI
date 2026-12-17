/**
 * Web Integration for Zero Waste Initiative AI
 * Class 11 AI Project - CBSE 417
 * 
 * Client-side JavaScript to integrate AI features with the web application.
 * Provides waste classification, trend predictions, recommendations, and anomaly alerts.
 * 
 * Author: Class 11 AI Project Team
 */

// Configuration
const AI_API_BASE = '/api/v1'; // Change to your API server URL in production
const AI_ENABLED = true;

// AI Integration Module
const ZeroWasteAI = {
    
    // State
    state: {
        modelLoaded: false,
        currentImage: null,
        predictions: null,
        recommendations: null,
        anomalies: null
    },
    
    // Initialize AI features
    async init() {
        console.log('Initializing Zero Waste AI...');
        
        // Check API health
        try {
            const health = await this.checkHealth();
            console.log('AI API Health:', health);
            this.state.modelLoaded = health.models_loaded.waste_classifier;
        } catch (error) {
            console.warn('AI API not available, using fallback mode:', error);
            this.state.modelLoaded = false;
        }
        
        // Add AI tab to navigation if in editor mode
        this.addAITabToNavigation();
        
        // Set up event listeners
        this.setupEventListeners();
        
        console.log('Zero Waste AI initialized');
    },
    
    // Check API health
    async checkHealth() {
        const response = await fetch(`${AI_API_BASE}/health`);
        return response.json();
    },
    
    // Add AI Insights tab to navigation
    addAITabToNavigation() {
        const sidebar = document.getElementById('sidebar');
        if (!sidebar) return;
        
        // Check if AI tab already exists
        if (document.querySelector('[onclick*="ai-insights"]')) return;
        
        const aiNavItem = document.createElement('div');
        aiNavItem.className = 'nav-item';
        aiNavItem.onclick = () => this.navigateToAIInsights();
        aiNavItem.innerHTML = `
            <span class="nav-icon">🤖</span>
            <span>AI Insights</span>
        `;
        
        // Insert before Settings
        const settingsItem = Array.from(sidebar.children).find(
            el => el.textContent.includes('Settings')
        );
        if (settingsItem) {
            sidebar.insertBefore(aiNavItem, settingsItem);
        } else {
            sidebar.appendChild(aiNavItem);
        }
    },
    
    // Navigate to AI Insights page
    navigateToAIInsights() {
        if (window.navigate) {
            window.navigate('ai-insights');
        } else {
            // Fallback: render AI insights in main area
            this.renderAIInsightsPage();
        }
    },
    
    // Render AI Insights page
    renderAIInsightsPage() {
        const main = document.getElementById('main');
        if (!main) return;
        
        main.innerHTML = `
            <h1 class="page-title">🤖 AI Insights</h1>
            <p class="page-sub">AI-powered waste classification, predictions, and smart recommendations</p>
            
            <div class="section-row">
                <div class="card">
                    <h3>📸 Waste Classifier</h3>
                    <p style="font-size:12px;color:var(--text-dim);margin-top:-8px;">
                        Upload a photo of waste to identify its type and get disposal guidance
                    </p>
                    <div style="margin-top:16px;">
                        <input type="file" id="ai-waste-image" accept="image/*" style="margin-bottom:12px;">
                        <button class="btn" onclick="ZeroWasteAI.classifyWaste()" ${!this.state.modelLoaded ? 'disabled' : ''}>
                            ${this.state.modelLoaded ? '🔍 Classify Waste' : '⚠ Model not loaded'}
                        </button>
                    </div>
                    <div id="ai-classification-result" style="margin-top:16px;"></div>
                </div>
                
                <div class="card">
                    <h3>📈 Trend Predictions</h3>
                    <p style="font-size:12px;color:var(--text-dim);margin-top:-8px;">
                        Forecast waste generation for the next 7 or 30 days
                    </p>
                    <div style="margin-top:16px;">
                        <label>Prediction Horizon</label>
                        <select id="ai-prediction-horizon" style="margin-bottom:12px;">
                            <option value="7">7 Days</option>
                            <option value="30">30 Days</option>
                        </select>
                        <label>Method</label>
                        <select id="ai-prediction-method" style="margin-bottom:12px;">
                            <option value="lstm">LSTM Neural Network</option>
                            <option value="prophet">Prophet (Seasonal)</option>
                        </select>
                        <button class="btn" onclick="ZeroWasteAI.predictTrends()">📊 Generate Forecast</button>
                    </div>
                    <div id="ai-trend-result" style="margin-top:16px;"></div>
                </div>
            </div>
            
            <div class="section-row">
                <div class="card">
                    <h3>💡 Smart Recommendations</h3>
                    <p style="font-size:12px;color:var(--text-dim);margin-top:-8px;">
                        Personalized activity suggestions based on class performance
                    </p>
                    <div style="margin-top:16px;">
                        <button class="btn" onclick="ZeroWasteAI.getRecommendations()">🎯 Get Recommendations</button>
                    </div>
                    <div id="ai-recommendations-result" style="margin-top:16px;"></div>
                </div>
                
                <div class="card">
                    <h3>⚠ Anomaly Detection</h3>
                    <p style="font-size:12px;color:var(--text-dim);margin-top:-8px;">
                        Detect unusual patterns in waste logging data
                    </p>
                    <div style="margin-top:16px;">
                        <button class="btn" onclick="ZeroWasteAI.detectAnomalies()">🔍 Scan for Anomalies</button>
                    </div>
                    <div id="ai-anomalies-result" style="margin-top:16px;"></div>
                </div>
            </div>
            
            <div class="card" style="margin-top:20px;">
                <h3>📋 Model Information</h3>
                <div id="ai-model-info" style="font-size:12px;color:var(--text-dim);">
                    Loading...
                </div>
            </div>
        `;
        
        // Load model info
        this.loadModelInfo();
        
        // Update sidebar active state
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.toggle('active', item.textContent.includes('AI Insights'));
        });
    },
    
    // Load model information
    async loadModelInfo() {
        try {
            const response = await fetch(`${AI_API_BASE}/model-info`);
            const info = await response.json();
            
            const container = document.getElementById('ai-model-info');
            if (container) {
                container.innerHTML = `
                    <strong>Waste Classifier:</strong> ${info.models.waste_classifier.type} - 
                    ${info.models.waste_classifier.available ? '✅ Available' : '❌ Not loaded'}<br>
                    <strong>Trend Predictor:</strong> ${info.models.trend_predictor.type} - 
                    ${info.models.trend_predictor.available ? '✅ Available' : '❌ Not loaded'}<br>
                    <strong>Recommendation Engine:</strong> ${info.models.recommendation_engine.type} - 
                    ${info.models.recommendation_engine.available ? '✅ Available' : '❌ Not loaded'}<br>
                    <strong>Anomaly Detector:</strong> ${info.models.anomaly_detector.type} - 
                    ${info.models.anomaly_detector.available ? '✅ Available' : '❌ Not loaded'}
                `;
            }
        } catch (error) {
            console.error('Failed to load model info:', error);
        }
    },
    
    // Classify waste from uploaded image
    async classifyWaste() {
        const fileInput = document.getElementById('ai-waste-image');
        const resultDiv = document.getElementById('ai-classification-result');
        
        if (!fileInput.files.length) {
            this.showToast('Please select an image first');
            return;
        }
        
        const file = fileInput.files[0];
        resultDiv.innerHTML = '<div style="text-align:center;color:var(--text-dim);">🔄 Classifying...</div>';
        
        try {
            const formData = new FormData();
            formData.append('file', file);
            
            const response = await fetch(`${AI_API_BASE}/classify-waste`, {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            
            if (result.predictions) {
                this.displayClassificationResult(result.predictions, resultDiv);
            } else {
                resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${result.detail || 'Classification failed'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${error.message}</div>`;
        }
    },
    
    // Display classification results
    displayClassificationResult(predictions, container) {
        container.innerHTML = `
            <h4 style="margin-top:0;color:var(--green);">🔍 Classification Results</h4>
            ${predictions.map((pred, i) => `
                <div style="background:var(--bg-panel-2);border-radius:10px;padding:12px;margin-bottom:8px;border-left:4px solid ${i===0?'var(--green)':'var(--border)'};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong>#${i+1} ${pred.class.replace(/_/g, ' ')}</strong>
                        <span style="color:var(--green);font-weight:bold;font-family:var(--font-mono);">${(pred.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div style="font-size:12px;color:var(--text-dim);margin-top:4px;">${pred.description}</div>
                    <div style="margin-top:8px;height:6px;background:#e2f1e7;border-radius:3px;overflow:hidden;">
                        <div style="width:${pred.confidence * 100}%;height:100%;background:linear-gradient(90deg,var(--green-dim),var(--green));"></div>
                    </div>
                </div>
            `).join('')}
            <div style="margin-top:12px;padding:10px;background:rgba(30,161,90,0.1);border-radius:8px;font-size:12px;">
                💡 <strong>Tip:</strong> Clean plastic waste before logging to earn +20 pts/kg bonus!
            </div>
        `;
    },
    
    // Predict trends
    async predictTrends() {
        const horizon = document.getElementById('ai-prediction-horizon').value;
        const method = document.getElementById('ai-prediction-method').value;
        const resultDiv = document.getElementById('ai-trend-result');
        
        resultDiv.innerHTML = '<div style="text-align:center;color:var(--text-dim);">🔄 Generating forecast...</div>';
        
        try {
            const response = await fetch(`${AI_API_BASE}/predict-trends`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    school_mobile: 'demo',
                    horizon_days: parseInt(horizon),
                    method: method
                })
            });
            
            const result = await response.json();
            
            if (result.predictions) {
                this.displayTrendResult(result, resultDiv);
            } else {
                resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${result.detail || 'Prediction failed'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${error.message}</div>`;
        }
    },
    
    // Display trend prediction results
    displayTrendResult(result, container) {
        const wasteTypes = Object.keys(result.predictions);
        
        container.innerHTML = `
            <h4 style="margin-top:0;color:var(--green);">📈 ${result.horizon_days}-Day Forecast (${result.method.toUpperCase()})</h4>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:12px;">
                ${wasteTypes.map(wt => {
                    const preds = result.predictions[wt];
                    const total = preds.reduce((sum, p) => sum + p.predicted_kg, 0);
                    const avg = total / preds.length;
                    const trend = preds.length > 1 ? (preds[preds.length-1].predicted_kg > preds[0].predicted_kg ? '📈' : '📉') : '➡️';
                    
                    return `
                        <div style="background:var(--bg-panel-2);border-radius:10px;padding:16px;text-align:center;">
                            <div style="font-size:24px;margin-bottom:8px;">${this.getWasteIcon(wt)}</div>
                            <div style="font-weight:bold;color:var(--text);">${wt.replace('_', ' ').toUpperCase()}</div>
                            <div style="font-size:20px;color:var(--green);font-family:var(--font-mono);margin:8px 0;">${total.toFixed(1)} kg</div>
                            <div style="font-size:12px;color:var(--text-dim);">
                                Avg: ${avg.toFixed(1)} kg/day ${trend}
                            </div>
                        </div>
                    `;
                }).join('')}
            </div>
            <details style="margin-top:16px;">
                <summary style="cursor:pointer;color:var(--gold);">View Daily Predictions</summary>
                <div style="overflow-x:auto;margin-top:12px;">
                    <table style="width:100%;font-size:12px;">
                        <thead>
                            <tr><th>Date</th>${wasteTypes.map(wt => `<th>${wt.replace('_', ' ')}</th>`).join('')}</tr>
                        </thead>
                        <tbody>
                            ${result.predictions[wasteTypes[0]].map((_, i) => `
                                <tr>
                                    <td>${result.predictions[wasteTypes[0]][i].date}</td>
                                    ${wasteTypes.map(wt => `<td>${result.predictions[wt][i]?.predicted_kg.toFixed(1) || '—'} kg</td>`).join('')}
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            </details>
        `;
    },
    
    // Get waste icon
    getWasteIcon(type) {
        const icons = {
            'plastic': '♻️',
            'organic': '🌱',
            'metal': '🔩',
            'plastic_recycled': '🔄'
        };
        return icons[type] || '📦';
    },
    
    // Get recommendations
    async getRecommendations() {
        const resultDiv = document.getElementById('ai-recommendations-result');
        
        // Get current class/school stats from the app
        const classStats = this.getCurrentClassStats();
        const schoolStats = this.getSchoolStats();
        const allClasses = this.getAllClassesStats();
        
        if (!classStats) {
            resultDiv.innerHTML = '<div style="color:var(--danger);">No class data available. Please log some activities first.</div>';
            return;
        }
        
        resultDiv.innerHTML = '<div style="text-align:center;color:var(--text-dim);">🔄 Generating recommendations...</div>';
        
        try {
            const response = await fetch(`${AI_API_BASE}/recommendations`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ classStats, schoolStats, allClasses })
            });
            
            const result = await response.json();
            
            if (result.recommendations) {
                this.displayRecommendations(result.recommendations, resultDiv);
            } else {
                resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${result.detail || 'Failed to get recommendations'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${error.message}</div>`;
        }
    },
    
    // Display recommendations
    displayRecommendations(recommendations, container) {
        if (!recommendations.length) {
            container.innerHTML = '<div style="color:var(--text-dim);text-align:center;">No recommendations at this time. Keep logging activities!</div>';
            return;
        }
        
        const priorityColors = { 1: 'var(--danger)', 2: 'var(--gold)', 3: 'var(--green)' };
        const priorityLabels = { 1: '🔴 High', 2: '🟡 Medium', 3: '🟢 Low' };
        
        container.innerHTML = `
            <h4 style="margin-top:0;color:var(--green);">💡 Smart Recommendations</h4>
            ${recommendations.map((rec, i) => `
                <div style="background:var(--bg-panel-2);border-radius:10px;padding:16px;margin-bottom:12px;border-left:4px solid ${priorityColors[rec.priority] || 'var(--border)'};">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px;">
                        <strong style="font-size:14px;">${rec.title}</strong>
                        <span style="font-size:11px;padding:2px 8px;border-radius:10px;background:${priorityColors[rec.priority] || 'var(--border)'};color:white;">
                            ${priorityLabels[rec.priority] || `Priority ${rec.priority}`}
                        </span>
                    </div>
                    <div style="font-size:13px;color:var(--text-dim);margin-bottom:8px;">${rec.description}</div>
                    <div style="font-size:12px;color:var(--green);margin-bottom:8px;">🎯 ${rec.expected_impact}</div>
                    <div style="font-size:11.5px;">
                        <strong>Actions:</strong>
                        <ul style="margin:4px 0;padding-left:20px;font-size:11.5px;color:var(--text);">
                            ${rec.action_items.map(item => `<li>${item}</li>`).join('')}
                        </ul>
                    </div>
                    <div style="font-size:11px;color:var(--text-faint);margin-top:8px;">
                        Confidence: ${(rec.confidence * 100).toFixed(0)}% | Type: ${rec.type}
                    </div>
                </div>
            `).join('')}
        `;
    },
    
    // Detect anomalies
    async detectAnomalies() {
        const resultDiv = document.getElementById('ai-anomalies-result');
        const entries = this.getRecentEntries(100);
        
        if (!entries.length) {
            resultDiv.innerHTML = '<div style="color:var(--text-dim);text-align:center;">No entries to analyze. Log some activities first!</div>';
            return;
        }
        
        resultDiv.innerHTML = '<div style="text-align:center;color:var(--text-dim);">🔄 Scanning for anomalies...</div>';
        
        try {
            const response = await fetch(`${AI_API_BASE}/detect-anomalies`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ entries })
            });
            
            const result = await response.json();
            
            if (result.anomalies !== undefined) {
                this.displayAnomalies(result, resultDiv);
            } else {
                resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${result.detail || 'Anomaly detection failed'}</div>`;
            }
        } catch (error) {
            resultDiv.innerHTML = `<div style="color:var(--danger);">Error: ${error.message}</div>`;
        }
    },
    
    // Display anomalies
    displayAnomalies(result, container) {
        const { anomalies, summary } = result;
        
        if (!anomalies.length) {
            container.innerHTML = `
                <div style="text-align:center;padding:20px;color:var(--green);">
                    <div style="font-size:48px;">✅</div>
                    <strong>No anomalies detected!</strong>
                    <p style="color:var(--text-dim);margin-top:8px;">All ${summary.affected_entries || 0} recent entries look normal.</p>
                </div>
            `;
            return;
        }
        
        const severityColors = {
            'critical': 'var(--danger)',
            'high': 'var(--danger)',
            'medium': 'var(--gold)',
            'low': 'var(--text-dim)'
        };
        
        const severityIcons = {
            'critical': '🔴',
            'high': '🟠',
            'medium': '🟡',
            'low': '🔵'
        };
        
        container.innerHTML = `
            <h4 style="margin-top:0;color:var(--danger);">⚠ ${anomalies.length} Anomalies Detected</h4>
            <div style="display:flex;gap:16px;margin-bottom:16px;font-size:12px;color:var(--text-dim);">
                <span>Total: <strong>${summary.total}</strong></span>
                <span>Affected Entries: <strong>${summary.affected_entries}</strong></span>
                <span>High Priority: <strong style="color:var(--danger);">${summary.high_priority}</strong></span>
            </div>
            ${anomalies.slice(0, 10).map((anomaly, i) => `
                <div style="background:var(--bg-panel-2);border-radius:10px;padding:12px;margin-bottom:8px;border-left:4px solid ${severityColors[anomaly.severity] || 'var(--border)'};">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                        <strong>${severityIcons[anomaly.severity] || '⚠'} ${anomaly.title}</strong>
                        <span style="font-size:11px;padding:2px 6px;border-radius:8px;background:${severityColors[anomaly.severity] || 'var(--border)'};color:white;">
                            ${anomaly.severity.toUpperCase()}
                        </span>
                    </div>
                    <div style="font-size:12.5px;color:var(--text);margin-bottom:4px;">${anomaly.description}</div>
                    <div style="font-size:11px;color:var(--green);margin-bottom:4px;">💡 ${anomaly.suggested_action}</div>
                    <div style="font-size:10.5px;color:var(--text-faint);">
                        Entry: ${anomaly.entry_id} | Type: ${anomaly.anomaly_type} | Confidence: ${(anomaly.confidence * 100).toFixed(0)}%
                    </div>
                </div>
            `).join('')}
            ${anomalies.length > 10 ? `<div style="text-align:center;color:var(--text-dim);margin-top:8px;">... and ${anomalies.length - 10} more anomalies</div>` : ''}
        `;
    },
    
    // Helper: Get current class stats from app state
    getCurrentClassStats() {
        // This would integrate with the main app's state
        // For now, return mock data based on visible entries
        if (window.state && window.state.entries) {
            // Aggregate from actual app state
            const entries = window.state.entries;
            // ... compute stats
        }
        return null; // Will use fallback in recommendation engine
    },
    
    // Helper: Get school stats
    getSchoolStats() {
        if (window.schoolTotals) {
            return window.schoolTotals();
        }
        return {};
    },
    
    // Helper: Get all classes stats
    getAllClassesStats() {
        if (window.computeAllStats) {
            const map = window.computeAllStats();
            return Object.values(map).map(m => ({
                cls: m.cls,
                sec: m.sec,
                points: m.points,
                entryCount: m.entryCount,
                plastic: m.plastic,
                organic: m.organic,
                plasticRecycled: m.plasticRecycled
            }));
        }
        return [];
    },
    
    // Helper: Get recent entries
    getRecentEntries(limit = 100) {
        if (window.state && window.state.entries) {
            return window.state.entries.slice(-limit);
        }
        return [];
    },
    
    // Setup event listeners
    setupEventListeners() {
        // Listen for navigation changes
        const originalNavigate = window.navigate;
        if (originalNavigate) {
            window.navigate = (view) => {
                originalNavigate(view);
                if (view === 'ai-insights') {
                    this.renderAIInsightsPage();
                }
            };
        }
    },
    
    // Show toast notification
    showToast(message) {
        if (window.showToast) {
            window.showToast(message);
        } else {
            console.log('Toast:', message);
            alert(message);
        }
    }
};

// Auto-initialize when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    // Wait for main app to load
    const checkApp = setInterval(() => {
        if (document.getElementById('app') && document.getElementById('app').classList.contains('show')) {
            clearInterval(checkApp);
            ZeroWasteAI.init();
        }
    }, 500);
});

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
    module.exports = ZeroWasteAI;
}