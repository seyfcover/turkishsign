/**
 * Main Application Module
 * Handles recording, backend communication, and coordination
 */

class App {
    constructor() {
        this.isRecordingMode = false;
        this.isCooldown = false;
        this.isCountingDown = false;
        this.captureInterval = null;
        this.previewAnimationId = null;
        this.rawFrameBuffer = [];
        
        this.setupEventListeners();
        this.initialize();
    }

    /**
     * Initialize application
     */
    initialize() {
        if (!mediaPipe) {
            console.error('mediaPipe not ready, retrying initialize in 100ms...');
            setTimeout(() => this.initialize(), 100);
            return;
        }
        if (!ui || !ui.els) {
            console.error('UI not ready, retrying initialize in 100ms...');
            setTimeout(() => this.initialize(), 100);
            return;
        }
        mediaPipe.initialize();
        mediaPipe.startCamera();
        ui.populateSignSelector();
    }

    /**
     * Setup all event listeners
     */
    setupEventListeners() {
        // Check if UI and mediaPipe are ready
        if (!ui || !ui.els || !mediaPipe) {
            console.error('UI or mediaPipe not initialized yet. Retrying in 100ms...');
            setTimeout(() => this.setupEventListeners(), 100);
            return;
        }

        // Record button
        if (ui.els.recordBtn) {
            ui.els.recordBtn.addEventListener('click', () => {
                const isBusy = this.isRecordingMode || mediaPipe.isProcessingMode || this.isCooldown || this.isCountingDown;
                if (isBusy) return;
                this.startCountdown();
            });
        }

        // Keyboard shortcut
        document.addEventListener('keydown', (e) => {
            const isBusy = this.isRecordingMode || mediaPipe.isProcessingMode || this.isCooldown;
            if (e.key.toLowerCase() === 'r' && !isBusy && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
                e.preventDefault();
                this.startCountdown();
            }
        });

        // Sign selector
        if (ui.els.signSelector) {
            ui.els.signSelector.addEventListener('change', (e) => {
                ui.loadSampleVideo(e.target.value);
            });
        }

        // Search input
        if (ui.els.searchInput) {
            ui.els.searchInput.addEventListener('input', (e) => {
                ui.populateSignSelector(e.target.value);
            });
        }

        // Flip camera
        let isFlipped = true;
        document.getElementById('flipCameraBtn').addEventListener('click', () => {
            isFlipped = !isFlipped;
            ui.els.video.classList.toggle('scale-x-[-1]', isFlipped);
            ui.els.canvas.classList.toggle('scale-x-[-1]', isFlipped);
        });
    }

    /**
     * Start countdown before recording
     */
    async startCountdown() {
        if (this.isRecordingMode || mediaPipe.isProcessingMode || this.isCooldown || this.isCountingDown) return;

        const seconds = parseInt(document.getElementById('countdownSelect').value) || 0;

        if (seconds > 0) {
            this.isCountingDown = true;
            ui.showCountdown();
            ui.els.recordBtn.disabled = true;

            for (let i = seconds; i > 0; i--) {
                ui.setCountdown(i);
                ui.animateCountdownNumber();
                await new Promise(r => setTimeout(r, 1000));
            }

            ui.hideCountdown();
            ui.els.recordBtn.disabled = false;
            this.isCountingDown = false;
        }

        this.startRecording();
    }

    /**
     * Start recording phase
     */
    startRecording() {
        if (this.isRecordingMode || mediaPipe.isProcessingMode || this.isCooldown || this.isCountingDown) return;

        this.isCooldown = true;
        this.isRecordingMode = true;
        this.rawFrameBuffer = [];

        ui.resetResults();
        ui.setButtonRecording();
        ui.resetProgress();
        ui.showRecording();
        ui.updateStatus('recording');

        // Setup capture canvas
        const captureCanvas = document.createElement('canvas');
        const vWidth = ui.els.video.videoWidth || 640;
        const vHeight = ui.els.video.videoHeight || 480;
        captureCanvas.width = vWidth;
        captureCanvas.height = vHeight;
        const captureCtx = captureCanvas.getContext('2d');

        // Start preview loop
        const loopPreview = () => {
            if (!this.isRecordingMode) return;
            mediaPipe.drawPreviewFrame();
            this.previewAnimationId = requestAnimationFrame(loopPreview);
        };
        loopPreview();

        // Start capture interval
        this.captureInterval = setInterval(() => {
            if (this.rawFrameBuffer.length >= TARGET_FRAMES) {
                this.finishCapturePhase();
                return;
            }

            captureCtx.drawImage(ui.els.video, 0, 0, vWidth, vHeight);
            const imageData = captureCtx.getImageData(0, 0, vWidth, vHeight);
            this.rawFrameBuffer.push(imageData);

            const count = this.rawFrameBuffer.length;
            const percent = (count / TARGET_FRAMES) * 100;
            ui.updateProgress(percent, `${count} / ${TARGET_FRAMES}`);
            ui.updateFrameCount(count);

        }, CAPTURE_INTERVAL_MS);
    }

    /**
     * Finish capture phase and start processing
     */
    async finishCapturePhase() {
        clearInterval(this.captureInterval);
        this.captureInterval = null;
        this.isRecordingMode = false;

        if (this.previewAnimationId) {
            cancelAnimationFrame(this.previewAnimationId);
            this.previewAnimationId = null;
        }

        console.log('[AUTSL] Capture complete. Frames:', this.rawFrameBuffer.length);
        ui.setButtonProcessing();
        ui.updateStatus('analyzing');

        // Process frames
        const landmarks = await mediaPipe.processFrames(this.rawFrameBuffer);
        this.rawFrameBuffer = []; // Clean up

        if (landmarks.length < 10) {
            this.handleError(new Error('Yeterli veri yok. Veri işlenemedi.'));
            return;
        }

        // Send to backend
        await this.sendToBackend(landmarks);
    }

    /**
     * Send landmarks to backend
     */
    async sendToBackend(landmarks) {
        ui.setButtonAnalyzing();
        const start = performance.now();

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ landmarks })
            });

            if (!response.ok) {
                const errText = await response.text().catch(() => '');
                throw new Error(`Sunucu hatası (${response.status})${errText ? ': ' + errText : ''}`);
            }

            const data = await response.json();
            const elapsed = Math.round(performance.now() - start);
            
            ui.setInferenceTime(elapsed);
            ui.setProgressSuccess();
            ui.displayResults(data);
            ui.updateStatus('ready');

        } catch (error) {
            this.handleError(error);
        } finally {
            this.resetState();
        }
    }

    /**
     * Handle errors
     */
    handleError(error) {
        console.error('[AUTSL] Error:', error);
        ui.showError(error.message);
        ui.updateStatus('error');
    }

    /**
     * Reset application state
     */
    resetState() {
        ui.resetButton();
        ui.hideRecording();

        setTimeout(() => {
            this.isCooldown = false;
            if (ui.els.statusBadge.dataset.status === 'error') {
                ui.updateStatus('ready');
            }
        }, 1000);
    }
}

// Initialize application when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.app = new App();
});
