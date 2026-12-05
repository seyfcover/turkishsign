/**
 * UI Manager - Handles all UI updates and interactions
 */
class UI {
    constructor() {
        this.els = {
            topLabel: document.getElementById('topLabel'),
            topConf: document.getElementById('topConf'),
            topResultContainer: document.getElementById('topResultContainer'),
            resultsList: document.getElementById('resultsList'),
            progressBar: document.getElementById('progressBar'),
            progressText: document.getElementById('progressText'),
            loadingOverlay: document.getElementById('loading'),
            loading: document.getElementById('loading'),
            recordingOverlay: document.getElementById('recordingOverlay'),
            frameCounter: document.getElementById('frameCounter'),
            frameCount: document.getElementById('frameCount'),
            flipCameraBtn: document.getElementById('flipCameraBtn'),
            timerOverlay: document.getElementById('timerOverlay'),
            countdown: document.getElementById('countdownDisplay'),
            countdownDisplay: document.getElementById('countdownDisplay'),
            countdownSelect: document.getElementById('countdownSelect'),
            recordBtn: document.getElementById('recordBtn'),
            btnIcon: document.getElementById('btnIcon'),
            btnText: document.getElementById('btnText'),
            statusBadge: document.getElementById('statusBadge'),
            stopBtn: document.getElementById('stopBtn'),
            infTime: document.getElementById('infTime'),
            signSelector: document.getElementById('signSelector'),
            searchInput: document.getElementById('searchInput'),
            signLearnToggle: document.getElementById('signLearnToggle'),
            signLearnChevron: document.getElementById('signLearnChevron'),
            signLearnContent: document.getElementById('signLearnContent'),
            sampleVideo: document.getElementById('sampleVideo'),
            videoPlaceholder: document.getElementById('videoPlaceholder'),
            video: document.getElementById('input_video'),
            canvas: document.getElementById('output_canvas')
        };

        this.currentPredictionId = null;
        this.modelFeedbacks = {};
        this.sharedCorrectLabel = null;

        window.ui = this;
        
        // Canvas context for drawing
        this.canvasCtx = this.els.canvas.getContext('2d');
    }

    showLoading() {
        this.els.loadingOverlay.classList.remove('hidden');
    }

    hideLoading() {
        this.els.loadingOverlay.classList.add('hidden');
    }

    showError(message) {
        this.els.progressBar.classList.add('error');
        this.els.topLabel.textContent = 'Hata';
        this.els.topLabel.className = 'text-5xl font-black text-red-400/80 tracking-tight mb-3 transition-all duration-300';
        this.els.topConf.textContent = message || 'Bilinmeyen hata';
        this.els.topConf.className = 'tag bg-red-500/10 text-red-400 border border-red-500/20 font-mono text-[11px]';
        setTimeout(() => this.els.progressBar.classList.remove('error'), 300);
    }

    resetResults() {
        this.els.topLabel.style.display = 'block';
        this.els.topConf.style.display = 'block';
        this.els.topLabel.textContent = '--';
        this.els.topLabel.className = 'text-5xl font-black text-white/20 tracking-tight mb-3 transition-all duration-300';
        this.els.topConf.textContent = 'Giriş bekleniyor...';
        this.els.topConf.className = 'tag bg-surface-800 text-gray-500 border border-surface-700 font-mono text-[11px]';
        this.els.resultsList.innerHTML = `
            <div class="flex flex-col items-center justify-center h-full min-h-[120px] text-gray-600">
                <span class="text-xs animate-pulse">Veri toplanıyor...</span>
            </div>
        `;
    }

    displayResults(data) {
        if (!data || !data.models) return;

        this.currentPredictionId = data.prediction_id || null;
        this.modelFeedbacks = {};
        this.sharedCorrectLabel = null;

        this.els.topLabel.style.display = 'none';
        this.els.topConf.style.display = 'none';

        let html = '<div class="text-[11px] font-bold text-brand-400 uppercase tracking-wider mb-3 font-mono">Model Tahminleri</div>';
        
        // Ensemble prediction card
        if (data.top1) {
            const ensembleTop1 = data.top1;
            const ensembleConf = Math.round(ensembleTop1.prob * 100);
            const ensembleSign = signLabels.find(s => s.id === parseInt(ensembleTop1.label));
            const ensembleLabel = ensembleSign ? `${ensembleSign.tr} (${ensembleSign.en})` : `İşaret ${ensembleTop1.label}`;
            
            html += '<div class="bg-purple-500/10 rounded-lg p-3 border border-purple-500/30 mb-4">';
            html += '<div class="flex items-center justify-between mb-2 pb-2 border-b border-purple-500/20">';
            html += '<span class="text-purple-400 font-mono text-[10px] font-bold">ENSEMBLE (4 Model)</span>';
            html += `<span class="font-mono text-purple-300 text-xs">${ensembleConf}%</span>`;
            html += '</div>';
            
            // Top-5 for ensemble
            html += '<div class="space-y-2">';
            data.top5.forEach((item, idx) => {
                const w = Math.round(item.prob * 100);
                const isFirst = idx === 0;
                const itemSign = signLabels.find(s => s.id === parseInt(item.label));
                const labelText = itemSign ? itemSign.tr : `İşaret ${item.label}`;

                if (isFirst) {
                    html += '<div class="flex items-center gap-2 py-1.5 px-2.5 rounded-lg bg-purple-500/20 border border-purple-500/40">';
                    html += '<span class="text-[9px] font-mono text-purple-400 w-4">1</span>';
                    html += '<div class="flex-1 min-w-0">';
                    html += '<div class="flex justify-between items-baseline gap-1">';
                    html += `<span class="truncate" style="font-size:1.05rem;font-weight:900;color:#c084fc;text-shadow:0 0 10px rgba(168,85,247,0.45)">${labelText}</span>`;
                    html += `<span class="flex-shrink-0 font-mono" style="font-size:1rem;font-weight:900;color:#a855f7">${w}%</span>`;
                    html += '</div>';
                    html += '<div class="h-1.5 w-full bg-surface-700/50 rounded-full overflow-hidden mt-1">';
                    html += `<div class="h-full rounded-full bg-gradient-to-r from-purple-500 to-purple-400" style="width:${w}%"></div>`;
                    html += '</div>';
                    html += '</div></div>';
                } else {
                    html += '<div class="flex items-center gap-2">';
                    html += `<span class="text-[9px] font-mono text-gray-700 w-4">${idx + 1}</span>`;
                    html += '<div class="flex-1 min-w-0">';
                    html += '<div class="flex justify-between items-baseline gap-1">';
                    html += `<span class="text-xs text-gray-400 truncate">${labelText}</span>`;
                    html += `<span class="text-[10px] font-mono text-gray-600 flex-shrink-0">${w}%</span>`;
                    html += '</div>';
                    html += '<div class="h-px w-full bg-surface-700/50 rounded-full overflow-hidden mt-0.5">';
                    html += `<div class="h-full bg-surface-500 rounded-full" style="width:${w}%"></div>`;
                    html += '</div>';
                    html += '</div></div>';
                }
            });
            html += '</div>';
            html += '</div>';
        }
        
        html += '<div id="modelsGrid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 mb-4">';
        
        Object.entries(data.models).forEach(([modelName, modelData]) => {
            if (modelData.error) {
                html += `<div class="text-[10px] text-red-400/60 font-mono p-2 bg-surface-800/50 rounded-lg">${modelName}: Hata</div>`;
                return;
            }
            
            const modelTop1 = modelData.top1;
            const modelConf = Math.round(modelTop1.prob * 100);
            const modelSign = signLabels.find(s => s.id === parseInt(modelTop1.label));
            const modelLabel = modelSign ? `${modelSign.tr} (${modelSign.en})` : `İşaret ${modelTop1.label}`;
            
            html += `<div class="bg-surface-800/50 rounded-lg p-3 border border-white/5 model-card" data-model="${modelName}" data-predicted="${modelTop1.label}" data-predicted-text="${modelLabel}" data-prob="${modelTop1.prob}">`;
            html += `<div class="flex items-center justify-between mb-2 pb-2 border-b border-white/5">`;
            html += `<span class="text-gray-500 font-mono text-[10px]">${modelName}</span>`;
            html += '</div>';
            
            // Top-5 predictions list
            html += `<div class="space-y-2 mb-3">`;
            modelData.top5.forEach((item, idx) => {
                const w = Math.round(item.prob * 100);
                const isFirst = idx === 0;
                const itemSign = signLabels.find(s => s.id === parseInt(item.label));
                const labelText = itemSign ? itemSign.tr : `İşaret ${item.label}`;

                if (isFirst) {
                    html += `<div class="flex items-center gap-2 py-1.5 px-2.5 rounded-lg bg-emerald-500/10 border border-emerald-500/30">`;
                    html += `<span class="text-[9px] font-mono text-emerald-500 w-4">1</span>`;
                    html += `<div class="flex-1 min-w-0">`;
                    html += `<div class="flex justify-between items-baseline gap-1">`;
                    html += `<span class="truncate" style="font-size:1.05rem;font-weight:900;color:#6ee7b7;text-shadow:0 0 10px rgba(52,211,153,0.45)">${labelText}</span>`;
                    html += `<span class="flex-shrink-0 font-mono" style="font-size:1rem;font-weight:900;color:#34d399">${w}%</span>`;
                    html += '</div>';
                    html += `<div class="h-1.5 w-full bg-surface-700/50 rounded-full overflow-hidden mt-1">`;
                    html += `<div class="h-full rounded-full bg-gradient-to-r from-emerald-500 to-emerald-400" style="width:${w}%"></div>`;
                    html += '</div>';
                    html += '</div></div>';
                } else {
                    html += `<div class="flex items-center gap-2">`;
                    html += `<span class="text-[9px] font-mono text-gray-700 w-4">${idx + 1}</span>`;
                    html += `<div class="flex-1 min-w-0">`;
                    html += `<div class="flex justify-between items-baseline gap-1">`;
                    html += `<span class="text-xs text-gray-400 truncate">${labelText}</span>`;
                    html += `<span class="text-[10px] font-mono text-gray-600 flex-shrink-0">${w}%</span>`;
                    html += '</div>';
                    html += `<div class="h-px w-full bg-surface-700/50 rounded-full overflow-hidden mt-0.5">`;
                    html += `<div class="h-full bg-surface-500 rounded-full" style="width:${w}%"></div>`;
                    html += '</div>';
                    html += '</div></div>';
                }
            });
            html += '</div>';
            
            // Feedback buttons
            html += `<div class="flex gap-1">`;
            html += `<button onclick="ui.setModelFeedback('${modelName}', true)" id="btn-${modelName}-correct" class="flex-1 py-1.5 px-2 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 rounded text-[10px] font-medium transition-all">Doğru</button>`;
            html += `<button onclick="ui.setModelFeedback('${modelName}', false)" id="btn-${modelName}-wrong" class="flex-1 py-1.5 px-2 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/30 rounded text-[10px] font-medium transition-all">Yanlış</button>`;
            html += '</div>';
            html += `<div id="indicator-${modelName}" class="hidden mt-2 text-[9px] text-center"></div>`;
            html += '</div>';
        });
        
        html += '</div>';
        
        html += '<div id="correctLabelSection" class="hidden mb-4 p-3 bg-surface-800/50 rounded-lg border border-red-500/20">';
        html += '<div class="text-[10px] font-bold text-red-400 uppercase tracking-wider mb-2 font-mono">Yapmak istediğiniz işaret hangisiydi?</div>';
        html += '<select id="correctLabelSelect" class="w-full bg-surface-900 border border-surface-700 text-gray-300 text-xs rounded-lg px-3 py-2 outline-none focus:border-brand-500">';
        html += '<option value="">Doğru işareti seçin...</option>';
        signLabels.forEach(sign => {
            html += `<option value="${sign.id}">${sign.tr} (${sign.en})</option>`;
        });
        html += '</select></div>';
        
        html += '<div class="flex gap-2">';
        html += '<button id="submitAllFeedback" class="flex-1 py-2.5 px-4 bg-brand-500/20 hover:bg-brand-500/30 text-brand-400 border border-brand-500/30 rounded-lg text-sm font-medium transition-all">Gönder</button>';
        html += '<button id="skipFeedback" class="px-4 py-2.5 bg-surface-700 hover:bg-surface-600 text-gray-400 rounded-lg text-sm font-medium transition-all">Atla</button>';
        html += '</div>';
        
        this.els.resultsList.innerHTML = html;
        
        document.getElementById('submitAllFeedback').addEventListener('click', () => this.submitAllFeedback(data.models));
        document.getElementById('skipFeedback').addEventListener('click', () => this.resetResults());
        document.getElementById('correctLabelSelect').addEventListener('change', (e) => {
            this.sharedCorrectLabel = e.target.value ? parseInt(e.target.value) : null;
        });
    }
    
    setModelFeedback(modelName, isCorrect) {
        const card = document.querySelector(`[data-model="${modelName}"]`);
        if (!card) return;
        
        const predictedLabel = parseInt(card.dataset.predicted);
        const predictedLabelText = card.dataset.predictedText;
        const predictedProb = parseFloat(card.dataset.prob);
        
        const correctBtn = document.getElementById(`btn-${modelName}-correct`);
        const wrongBtn = document.getElementById(`btn-${modelName}-wrong`);
        const indicator = document.getElementById(`indicator-${modelName}`);
        
        if (isCorrect) {
            correctBtn.classList.add('bg-emerald-500/40', 'border-emerald-500/60');
            correctBtn.classList.remove('bg-emerald-500/10');
            wrongBtn.classList.remove('bg-red-500/40', 'border-red-500/60');
            wrongBtn.classList.add('bg-red-500/10');
            indicator.textContent = '✓ Doğru';
            indicator.className = 'mt-2 text-[9px] text-center text-emerald-400';
        } else {
            wrongBtn.classList.add('bg-red-500/40', 'border-red-500/60');
            wrongBtn.classList.remove('bg-red-500/10');
            correctBtn.classList.remove('bg-emerald-500/40', 'border-emerald-500/60');
            correctBtn.classList.add('bg-emerald-500/10');
            indicator.textContent = '✗ Yanlış';
            indicator.className = 'mt-2 text-[9px] text-center text-red-400';
        }
        indicator.classList.remove('hidden');
        
        this.modelFeedbacks[modelName] = {
            model_name: modelName,
            predicted_label: predictedLabel,
            predicted_label_text: predictedLabelText,
            predicted_prob: predictedProb,
            is_correct: isCorrect
        };
        
        // Show/hide shared correct label section if any model marked wrong
        const anyIncorrect = Object.values(this.modelFeedbacks).some(fb => fb.is_correct === false);
        const section = document.getElementById('correctLabelSection');
        if (section) {
            if (anyIncorrect) {
                section.classList.remove('hidden');
            } else {
                section.classList.add('hidden');
                this.sharedCorrectLabel = null;
            }
        }
    }
    
    async submitAllFeedback(models) {
        if (!this.currentPredictionId) {
            console.error('No prediction ID');
            return;
        }
        
        const feedbacks = Object.values(this.modelFeedbacks);
        
        if (feedbacks.length === 0) {
            alert('Lütfen en az bir model için değerlendirme yapın');
            return;
        }
        
        const allModels = Object.keys(models).filter(m => !models[m].error);
        if (feedbacks.length < allModels.length) {
            alert('Lütfen tüm modeller için Doğru veya Yanlış seçin');
            return;
        }
        
        // If no correct label selected yet and this is wrong, alert
        const anyIncorrect = feedbacks.some(fb => fb.is_correct === false);
        if (anyIncorrect && this.sharedCorrectLabel === null) {
            alert('Lütfen doğru işareti seçin');
            document.getElementById('correctLabelSelect').focus();
            return;
        }
        
        const finalFeedbacks = feedbacks.map(fb => ({
            ...fb,
            correct_label: fb.is_correct === false ? this.sharedCorrectLabel : null,
            correct_label_text: fb.is_correct === false 
                ? signLabels.find(s => s.id === this.sharedCorrectLabel)?.tr 
                : null,
            model_confidence: 'sure',
            model_notes: null
        }));
        
        const correctCount = finalFeedbacks.filter(fb => fb.is_correct === true).length;
        const incorrectCount = finalFeedbacks.filter(fb => fb.is_correct === false).length;
        const ensembleIsCorrect = correctCount >= incorrectCount;
        
        const payload = {
            prediction_id: this.currentPredictionId,
            ensemble_feedback: {
                prediction_id: this.currentPredictionId,
                is_correct: ensembleIsCorrect,
                correct_label: ensembleIsCorrect ? null : this.sharedCorrectLabel,
                confidence: 'sure',
                notes: null
            },
            model_feedbacks: finalFeedbacks
        };
        
        try {
            const response = await fetch('/api/feedback/detailed', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                },
                body: JSON.stringify(payload)
            });
            
            if (response.ok) {
                this.showFeedbackSuccess();
                setTimeout(() => this.resetResults(), 950);
            } else {
                const errorData = await response.json().catch(() => ({}));
                console.error('Backend validation error:', errorData);
                console.error('Payload sent:', payload);
                alert('Geri bildirim gönderilemedi: ' + (errorData.detail || 'Sunucu hatası'));
            }
        } catch (err) {
            console.error('Network error:', err);
            alert('Bağlantı hatası');
        }
    }
    
    showFeedbackSuccess() {
        this.els.resultsList.innerHTML = `
            <div class="flex flex-col items-center justify-center h-full py-8 text-emerald-400">
                <svg class="w-12 h-12 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/>
                </svg>
                <span class="text-sm font-medium">Geri bildirim gönderildi!</span>
            </div>
        `;
    }

    resetResults() {
        this.els.resultsList.innerHTML = `
            <div class="flex flex-col items-center justify-center h-full text-gray-600">
                <svg class="w-8 h-8 mb-2 opacity-40" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M20 12H4m0 0l6-6m-6 6l6 6" />
                </svg>
                <span class="text-xs">Henüz veri yok</span>
            </div>
        `;
        this.currentPredictionId = null;
        this.modelFeedbacks = {};
        this.sharedCorrectLabel = null;
    }

    setButtonRecording() {
        this.els.recordBtn.disabled = true;
        this.els.btnIcon.innerHTML = '<circle cx="12" cy="12" r="8" fill="currentColor"/>';
        this.els.btnText.textContent = 'Kaydediliyor...';
        this.els.progressBar.className = 'h-full progress-fill rounded-full bg-red-500';
    }

    setButtonProcessing() {
        this.els.btnText.textContent = 'İşleniyor...';
        this.els.progressBar.className = 'h-full progress-fill rounded-full bg-amber-500';
    }

    setButtonAnalyzing() {
        this.els.btnText.textContent = 'Analiz ediliyor...';
        this.els.progressBar.className = 'h-full progress-fill rounded-full bg-brand-500';
    }

    resetButton() {
        this.els.recordBtn.disabled = false;
        this.els.btnIcon.innerHTML = '<circle cx="12" cy="12" r="8"/>';
        this.els.btnText.textContent = 'Kaydı Başlat';
        this.els.progressBar.className = 'h-full progress-fill rounded-full';
        this.els.progressBar.style.width = '0%';
    }

    resetProgress() {
        this.els.progressBar.style.width = '0%';
        this.els.progressText.textContent = '0 / 50';
    }

    updateProgress(percent, text) {
        this.els.progressBar.style.width = `${percent}%`;
        this.els.progressText.textContent = text;
    }

    setProgressSuccess() {
        this.els.progressBar.className = 'h-full progress-fill rounded-full bg-emerald-500';
    }

    updateFrameCount(count) {
        this.els.frameCount.textContent = count;
        this.els.frameCounter.classList.remove('hidden');
    }

    setInferenceTime(ms) {
        this.els.infTime.textContent = `${ms} ms`;
    }

    showError(message) {
        this.els.resultsList.innerHTML = `
            <div class="flex flex-col items-center justify-center h-full text-red-400">
                <svg class="w-8 h-8 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>
                </svg>
                <span class="text-xs">${message || 'Hata oluştu'}</span>
            </div>
        `;
    }

    displayResults(data) {
        this.currentPredictionId = data.prediction_id || null;
        this.modelFeedbacks = {};
        this.sharedCorrectLabel = null;

        let html = '<div id="modelsGrid" class="grid grid-cols-2 gap-2 mb-2.5">';

        Object.entries(data.models).forEach(([modelName, modelData]) => {
            if (modelData.error) {
                html += `<div class="text-[9px] text-red-400/60 font-mono p-2 bg-surface-800/50 rounded-lg col-span-1">${modelName}: Hata</div>`;
                return;
            }

            const top1 = modelData.top1;
            const conf = Math.round(top1.prob * 100);
            const sign = signLabels.find(s => s.id === parseInt(top1.label));
            const labelFull = sign ? `${sign.tr} (${sign.en})` : `İşaret ${top1.label}`;

            html += `<div class="bg-surface-800/60 rounded-lg p-2 border border-white/5 model-card" data-model="${modelName}" data-predicted="${top1.label}" data-predicted-text="${labelFull}" data-prob="${top1.prob}">`;

            // Header: model name + top-1 confidence
            html += `<div class="flex items-center justify-between mb-1.5 pb-1.5 border-b border-white/5">`;
            html += `<span class="text-[9px] font-mono text-gray-500 truncate">${modelName}</span>`;
            html += `<span class="font-mono font-bold ml-1 flex-shrink-0" style="font-size:0.78rem;color:#34d399">${conf}%</span>`;
            html += `</div>`;

            // Top-5 predictions
            html += `<div class="space-y-1.5 mb-2">`;
            modelData.top5.forEach((item, idx) => {
                const w = Math.round(item.prob * 100);
                const isFirst = idx === 0;
                const s = signLabels.find(s => s.id === parseInt(item.label));
                const lbl = s ? s.tr : `İşaret ${item.label}`;
                if (isFirst) {
                    html += `<div style="padding:6px 8px;border-radius:6px;background:rgba(52,211,153,0.1);border:1px solid rgba(52,211,153,0.25);margin-bottom:2px">`;
                    html += `<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px">`;
                    html += `<span style="font-size:1.05rem;font-weight:900;color:#6ee7b7;text-shadow:0 0 12px rgba(52,211,153,0.5);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:75%">${lbl}</span>`;
                    html += `<span style="font-size:0.95rem;font-weight:900;color:#34d399;font-family:monospace;flex-shrink:0;margin-left:4px">${w}%</span>`;
                    html += `</div>`;
                    html += `<div style="height:4px;width:100%;background:rgba(255,255,255,0.06);border-radius:9999px;overflow:hidden">`;
                    html += `<div style="height:100%;width:${w}%;background:linear-gradient(90deg,#059669,#34d399);border-radius:9999px"></div>`;
                    html += `</div></div>`;
                } else {
                    html += `<div style="margin-bottom:2px">`;
                    html += `<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:2px">`;
                    html += `<span style="font-size:0.75rem;color:#6b7280;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:75%">${lbl}</span>`;
                    html += `<span style="font-size:0.7rem;color:#4b5563;font-family:monospace;flex-shrink:0;margin-left:4px">${w}%</span>`;
                    html += `</div>`;
                    html += `<div style="height:1px;width:100%;background:rgba(255,255,255,0.05);border-radius:9999px;overflow:hidden">`;
                    html += `<div style="height:100%;width:${w}%;background:#374151;border-radius:9999px"></div>`;
                    html += `</div></div>`;
                }
            });
            html += `</div>`;

            // Feedback buttons
            html += `<div class="flex gap-1">`;
            html += `<button onclick="ui.setModelFeedback('${modelName}', true)" id="btn-${modelName}-correct" class="flex-1 py-1 bg-emerald-500/10 hover:bg-emerald-500/25 text-emerald-400 border border-emerald-500/25 rounded text-[9px] font-semibold transition-all">✓ Doğru</button>`;
            html += `<button onclick="ui.setModelFeedback('${modelName}', false)" id="btn-${modelName}-wrong" class="flex-1 py-1 bg-red-500/10 hover:bg-red-500/25 text-red-400 border border-red-500/25 rounded text-[9px] font-semibold transition-all">✗ Yanlış</button>`;
            html += `</div>`;
            html += `<div id="indicator-${modelName}" class="hidden mt-1 text-[9px] text-center font-medium"></div>`;
            html += `</div>`;
        });

        html += `</div>`;

        // Correct label picker (shown on wrong)
        html += `<div id="correctLabelSection" class="hidden mb-2.5 p-2.5 bg-surface-800/50 rounded-lg border border-red-500/20">`;
        html += `<div class="text-[9px] font-bold text-red-400 uppercase tracking-wider mb-1.5 font-mono">Doğru işaret hangisiydi?</div>`;
        html += `<select id="correctLabelSelect" class="w-full bg-surface-900 border border-surface-700 text-gray-300 text-xs rounded-lg px-2 py-1.5 outline-none focus:border-brand-500">`;
        html += `<option value="">Seçin...</option>`;
        signLabels.forEach(s => { html += `<option value="${s.id}">${s.tr} (${s.en})</option>`; });
        html += `</select></div>`;

        // Submit row
        html += `<div class="flex gap-2">`;
        html += `<button id="submitAllFeedback" class="flex-1 py-2 bg-brand-500 hover:bg-brand-600 text-white rounded-lg text-xs font-semibold transition-all">Gönder</button>`;
        html += `<button id="skipFeedback" class="px-3 py-2 bg-surface-700 hover:bg-surface-600 text-gray-300 rounded-lg text-xs font-medium transition-all">Atla</button>`;
        html += `</div>`;

        this.els.resultsList.innerHTML = html;

        document.getElementById('submitAllFeedback').addEventListener('click', () => this.submitAllFeedback(data.models));
        document.getElementById('skipFeedback').addEventListener('click', () => this.resetResults());
        document.getElementById('correctLabelSelect').addEventListener('change', e => {
            this.sharedCorrectLabel = e.target.value ? parseInt(e.target.value) : null;
        });
    }

    populateSignSelector(searchTerm = '') {
        const selector = this.els.signSelector;
        if (!selector) return;
        
        selector.innerHTML = '<option value="" disabled selected>İşaret seçin...</option>';
        
        const filtered = searchTerm 
            ? signLabels.filter(s => s.tr.toLowerCase().includes(searchTerm.toLowerCase()) || 
                                    s.en.toLowerCase().includes(searchTerm.toLowerCase()))
            : signLabels;
        
        filtered.forEach(sign => {
            const option = document.createElement('option');
            option.value = sign.id;
            option.textContent = `${sign.tr} (${sign.en})`;
            selector.appendChild(option);
        });
    }

    loadSampleVideo(signId) {
        const video = this.els.sampleVideo;
        const placeholder = this.els.videoPlaceholder;
        
        if (!signId) {
            video.style.display = 'none';
            placeholder.style.display = 'flex';
            video.pause();
            return;
        }
        
        // Find the sign data
        const sign = signLabels.find(s => s.id === parseInt(signId));
        if (!sign || !sign.video) {
            video.style.display = 'none';
            placeholder.style.display = 'flex';
            placeholder.querySelector('span').textContent = 'Video bulunamadı';
            video.pause();
            return;
        }
        
        // Load video with autoplay
        video.src = sign.video;
        video.style.display = 'block';
        placeholder.style.display = 'none';
        video.load(); // Force load
        
        // Autoplay after load
        video.addEventListener('loadeddata', () => {
            video.play().catch(error => {
                console.log('Autoplay blocked:', error);
                // Autoplay might be blocked by browser, user interaction needed
            });
        }, { once: true });
    }

    toggleSignLearn() {
        const content = this.els.signLearnContent;
        const chevron = this.els.signLearnChevron;
        if (content && chevron) {
            content.classList.toggle('hidden');
            chevron.classList.toggle('rotate-180');
        }
    }

    updateCountdown(seconds) {
        this.els.countdown.textContent = seconds;
    }

    showRecording() {
        this.els.recordBtn.disabled = true;
        this.els.btnIcon.innerHTML = '<circle cx="12" cy="12" r="8" fill="currentColor"/>';
        this.els.btnText.textContent = 'Kaydediliyor...';
        this.els.recordingOverlay.classList.remove('hidden');
        this.updateCountdown(3);
    }

    hideRecording() {
        this.els.recordingOverlay.classList.add('hidden');
        this.els.recordBtn.disabled = false;
        this.els.btnIcon.innerHTML = '<circle cx="12" cy="12" r="8"/>';
        this.els.btnText.textContent = 'Kaydı Başlat';
    }

    showCountdown() {
        this.els.timerOverlay.classList.remove('hidden');
    }

    hideCountdown() {
        this.els.timerOverlay.classList.add('hidden');
    }

    setCountdown(seconds) {
        this.els.countdownDisplay.textContent = seconds;
    }

    animateCountdownNumber(callback) {
        const number = this.els.countdownDisplay;
        number.style.transform = 'scale(1.2)';
        number.style.opacity = '0.8';
        setTimeout(() => {
            number.style.transform = 'scale(1)';
            number.style.opacity = '1';
            if (callback) callback();
        }, 150);
    }

    updateStatus(status) {
        const config = STATUS_CONFIGS[status];
        if (!config || !this.els.statusBadge) return;
        
        this.els.statusBadge.className = `tag ${config.bg} ${config.color} border ${config.border}`;
        this.els.statusBadge.dataset.status = status;
        this.els.statusBadge.innerHTML = `
            <span class="w-1.5 h-1.5 rounded-full ${config.dot}"></span>
            ${config.text}
        `;
    }
}

// Initialize UI when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.ui = new UI();
});
