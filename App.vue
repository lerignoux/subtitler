<template>
    <div class="container">
        <header>
            <h1>🎬 WebAssembly Subtitler</h1>
            <p>Process videos entirely in your browser using FFmpeg WASM</p>
        </header>

        <div v-if="isLoading" class="loading">
            <div class="spinner"></div>
            <p>{{ status }}</p>
        </div>

        <div v-else class="content">
            <div class="upload-section">
                <div class="drop-zone" @dragover.prevent @drop.prevent="handleDrop">
                    <input
                        type="file"
                        ref="fileInput"
                        accept="video/*,.srt"
                        @change="handleFileUpload"
                        style="display: none"
                    />
                    <div class="icon">📁</div>
                    <p>Drag & drop a video file or click to browse</p>
                    <p class="hint">Supports MP4, WebM, MOV, AVI and subtitle files</p>
                </div>
            </div>

            <div v-if="file" class="file-info">
                <p><strong>File:</strong> {{ file.name }}</p>
                <p><strong>Size:</strong> {{ formatSize(file.size) }}</p>
            </div>

            <button
                v-if="file && !isProcessing"
                class="btn primary"
                @click="processVideo"
                :disabled="isProcessing"
            >
                {{ isProcessing ? 'Processing...' : 'Add Subtitles' }}
            </button>

            <div v-if="isProcessing" class="progress-section">
                <p>{{ status }}</p>
                <div class="progress-bar">
                    <div class="progress-fill" :style="{ width: progress + '%' }"></div>
                </div>
            </div>

            <div v-if="output" class="output-section">
                <h3>✅ Processed Video</h3>
                <video :src="URL.createObjectURL(output)" controls></video>
                <a
                    :href="URL.createObjectURL(output)"
                    :download="`subtitled-${file.name}`"
                    class="btn download"
                >
                    Download Video
                </a>
            </div>

            <div v-if="error" class="error">{{ error }}</div>
        </div>
    </div>
</template>

<script setup>
const emit = defineEmits(['update:error']);

const props = defineProps({
    isLoading: Boolean,
    isProcessing: Boolean,
    status: String,
    progress: Number,
    file: Object,
    output: Blob,
    error: String
});

const handleDrop = (event) => {
    const files = event.dataTransfer.files;
    if (files.length > 0) {
        const file = files[0];
        if (file.type.startsWith('video/') || file.name.endsWith('.srt')) {
            emit('update:file', file);
        }
    }
};

const formatSize = (bytes) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
};
</script>

<style scoped>
.container {
    max-width: 800px;
    margin: 0 auto;
    padding: 2rem;
    font-family: 'Segoe UI', system-ui, sans-serif;
    color: #333;
}

header {
    text-align: center;
    margin-bottom: 2rem;
}

header h1 {
    font-size: 2.5rem;
    margin-bottom: 0.5rem;
    color: #2563eb;
}

header p {
    color: #666;
}

.loading {
    text-align: center;
    padding: 4rem 2rem;
}

.spinner {
    width: 50px;
    height: 50px;
    border: 4px solid #e5e7eb;
    border-top-color: #2563eb;
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 0 auto 1rem;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

.content {
    background: white;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    padding: 2rem;
}

.drop-zone {
    border: 3px dashed #d1d5db;
    border-radius: 12px;
    padding: 3rem 2rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
}

.drop-zone:hover {
    border-color: #2563eb;
    background: #eff6ff;
}

.icon {
    font-size: 3rem;
    margin-bottom: 1rem;
}

.hint {
    font-size: 0.9rem;
    color: #9ca3af;
    margin-top: 0.5rem;
}

.file-info {
    background: #f3f4f6;
    padding: 1rem;
    border-radius: 8px;
    margin: 1rem 0;
    display: flex;
    gap: 2rem;
    justify-content: center;
}

.file-info p {
    margin: 0;
}

.btn {
    display: inline-block;
    padding: 0.75rem 1.5rem;
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    cursor: pointer;
    font-size: 1rem;
    font-weight: 600;
    transition: all 0.2s;
    margin-top: 1rem;
}

.btn:hover:not(:disabled) {
    background: #1d4ed8;
}

.btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.btn.primary {
    width: 100%;
    max-width: 300px;
}

.output-section {
    margin-top: 2rem;
    text-align: center;
}

.output-section video {
    max-width: 100%;
    border-radius: 8px;
    margin: 1rem 0;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

.download {
    background: #10b981;
}

.progress-section {
    margin-top: 2rem;
    text-align: center;
}

.progress-bar {
    width: 100%;
    height: 24px;
    background: #e5e7eb;
    border-radius: 12px;
    overflow: hidden;
    margin-top: 1rem;
}

.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    transition: width 0.3s;
}

.error {
    color: #dc2626;
    text-align: center;
    margin-top: 1rem;
    padding: 1rem;
    background: #fef2f2;
    border-radius: 8px;
}
</style>