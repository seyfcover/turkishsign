/**
 * MediaPipe Module
 * Handles MediaPipe Holistic initialization and camera setup
 */

class MediaPipeManager {
    constructor() {
        this.holistic = null;
        this.camera = null;
        this.isProcessingMode = false;
        this.processedLandmarksBuffer = [];
        this.onLandmarksCallback = null;
    }

    /**
     * Initialize MediaPipe Holistic
     */
    initialize() {
        console.log('Initializing MediaPipe Holistic...');
        try {
            this.holistic = new Holistic({
                locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`
            });

            this.holistic.setOptions({
                modelComplexity: 1,
                smoothLandmarks: true,
                enableSegmentation: false,
                minDetectionConfidence: 0.5,
                minTrackingConfidence: 0.5
            });

            this.holistic.onResults((results) => this.onResults(results));
            console.log('MediaPipe Holistic initialized successfully');
        } catch (err) {
            console.error('Failed to initialize MediaPipe:', err);
            ui.els.loading.innerHTML = `
                <div class="text-center">
                    <div class="text-red-400 font-mono text-xs mb-2">MediaPipe Hatası</div>
                    <div class="text-gray-500 text-[10px]">${err.message}</div>
                    <button onclick="location.reload()" class="mt-3 px-3 py-1 bg-surface-700 text-gray-300 rounded text-[10px]">Yenile</button>
                </div>
            `;
        }
    }

    /**
     * Handle MediaPipe results
     */
    onResults(results) {
        // Hide loading overlay on first result
        ui.hideLoading();

        // Draw to canvas
        ui.canvasCtx.save();
        ui.canvasCtx.clearRect(0, 0, ui.els.canvas.width, ui.els.canvas.height);
        ui.canvasCtx.drawImage(results.image, 0, 0, ui.els.canvas.width, ui.els.canvas.height);
        ui.canvasCtx.restore();

        // Store landmarks if in processing mode
        if (this.isProcessingMode) {
            const landmarks = this.extractLandmarks(results);
            this.processedLandmarksBuffer.push(landmarks);
        }
    }

    /**
     * Extract landmarks from MediaPipe results
     */
    extractLandmarks(results) {
        const frame = [];
        const nullPoint = [null, null, null];

        // Pose: 33 landmarks
        for (let i = 0; i < 33; i++) {
            if (results.poseLandmarks && results.poseLandmarks[i]) {
                const lm = results.poseLandmarks[i];
                frame.push([lm.x, lm.y, lm.z]);
            } else {
                frame.push(nullPoint);
            }
        }

        // Left Hand: 21 landmarks
        for (let i = 0; i < 21; i++) {
            if (results.leftHandLandmarks && results.leftHandLandmarks[i]) {
                const lm = results.leftHandLandmarks[i];
                frame.push([lm.x, lm.y, lm.z]);
            } else {
                frame.push(nullPoint);
            }
        }

        // Right Hand: 21 landmarks
        for (let i = 0; i < 21; i++) {
            if (results.rightHandLandmarks && results.rightHandLandmarks[i]) {
                const lm = results.rightHandLandmarks[i];
                frame.push([lm.x, lm.y, lm.z]);
            } else {
                frame.push(nullPoint);
            }
        }

        return frame;
    }

    /**
     * Start camera
     */
    startCamera() {
        // Check if Camera class is available
        if (typeof Camera === 'undefined') {
            console.error('Camera class not available - camera_utils.js failed to load');
            ui.els.loading.innerHTML = `
                <div class="text-center">
                    <div class="text-red-400 font-mono text-xs mb-2">Kamera Kütüphanesi Yüklenemedi</div>
                    <div class="text-gray-500 text-[10px] mb-3">Ad blocker veya eklenti engelliyor</div>
                    <button onclick="ui.hideLoading()" class="px-3 py-1 bg-brand-500/20 text-brand-400 rounded text-[10px] mr-2">Devam Et</button>
                    <button onclick="location.reload()" class="px-3 py-1 bg-surface-700 text-gray-300 rounded text-[10px]">Yenile</button>
                </div>
            `;
            return;
        }
        
        this.camera = new Camera(ui.els.video, {
            onFrame: async () => {
                // Ensure canvas matches video aspect ratio/size
                if (ui.els.canvas.width !== ui.els.video.videoWidth || 
                    ui.els.canvas.height !== ui.els.video.videoHeight) {
                    ui.els.canvas.width = ui.els.video.videoWidth;
                    ui.els.canvas.height = ui.els.video.videoHeight;
                }

                // Only run holistic when not recording or processing
                if (!window.app?.isRecordingMode && !this.isProcessingMode) {
                    await this.holistic.send({ image: ui.els.video });
                }
            },
            width: 1280,
            height: 720
        });

        this.camera.start().then(() => {
            console.log('Camera started successfully');
            // If loading is still visible after 10s, show skip option
            setTimeout(() => {
                if (ui.els.loading && !ui.els.loading.classList.contains('hidden')) {
                    console.warn('MediaPipe taking too long - showing skip option');
                    ui.els.loading.innerHTML = `
                        <div class="text-center">
                            <div class="text-amber-400 font-mono text-xs mb-2">MediaPipe yükleniyor...</div>
                            <div class="text-gray-500 text-[10px] mb-3">Ad blocker veya eklenti engelliyor olabilir</div>
                            <button onclick="ui.hideLoading()" class="px-3 py-1 bg-brand-500/20 text-brand-400 rounded text-[10px] mr-2">Devam Et</button>
                            <button onclick="location.reload()" class="px-3 py-1 bg-surface-700 text-gray-300 rounded text-[10px]">Yenile</button>
                        </div>
                    `;
                }
            }, 8000);
        }).catch(err => {
            console.error('Camera failed to start:', err);
            ui.els.loading.innerHTML = `
                <div class="text-center">
                    <div class="text-red-400 font-mono text-xs mb-2">Kamera Hatası</div>
                    <div class="text-gray-500 text-[10px] mb-2">${err.name}: ${err.message}</div>
                    <div class="text-gray-500 text-[10px] mb-3">Kamera izni verildi mi?</div>
                    <button onclick="location.reload()" class="px-3 py-1 bg-surface-700 text-gray-300 rounded text-[10px]">Yenile</button>
                </div>
            `;
        });
    }

    /**
     * Process frames for landmarks
     */
    async processFrames(rawFrames) {
        this.isProcessingMode = true;
        this.processedLandmarksBuffer = [];

        const startProcessTime = performance.now();

        try {
            for (let i = 0; i < rawFrames.length; i++) {
                // Update progress
                const percent = ((i + 1) / rawFrames.length) * 100;
                ui.updateProgress(percent, `İşleniyor ${i + 1} / ${TARGET_FRAMES}`);

                // Send to Holistic
                await this.holistic.send({ image: rawFrames[i] });
            }

            const processDuration = performance.now() - startProcessTime;
            console.log(`[AUTSL] Processing complete in ${processDuration.toFixed(0)}ms`);

            return [...this.processedLandmarksBuffer];
        } finally {
            this.isProcessingMode = false;
        }
    }

    /**
     * Draw preview frame (for recording mode)
     */
    drawPreviewFrame() {
        ui.canvasCtx.save();
        ui.canvasCtx.clearRect(0, 0, ui.els.canvas.width, ui.els.canvas.height);
        ui.canvasCtx.drawImage(ui.els.video, 0, 0, ui.els.canvas.width, ui.els.canvas.height);
        ui.canvasCtx.restore();
    }
}

// Export MediaPipe manager instance
document.addEventListener('DOMContentLoaded', () => {
    window.mediaPipe = new MediaPipeManager();
});
