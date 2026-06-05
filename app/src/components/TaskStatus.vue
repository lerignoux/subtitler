<template>
    <div class="task-status">
        <!-- Processing state -->
        <div v-if="status === 'processing' || status === 'queued'" class="status-processing">
            <div class="spinner"></div>
            <p class="status-message">{{ message }}</p>
            <div class="progress-bar">
                <div
                    class="progress-fill"
                    :style="{ width: progress + '%' }"
                ></div>
            </div>
            <p class="progress-text">{{ progress }}%</p>
        </div>

        <!-- Completed state -->
        <div v-else-if="status === 'completed'" class="status-completed">
            <div class="status-icon">✅</div>
            <p class="status-message">{{ message }}</p>

            <div v-if="fileUrl" class="download-section">
                <a :href="fileUrl" :download="extractFileName(fileUrl)" class="btn btn-download">
                    📥 Download {{ fileUrl.endsWith('.srt') ? 'SRT File' : 'Video' }}
                </a>
            </div>
        </div>

        <!-- Failed state -->
        <div v-else-if="status === 'failed'" class="status-failed">
            <div class="status-icon">❌</div>
            <p class="status-message">{{ message }}</p>
            <button class="btn btn-retry" @click="$emit('retry')">🔄 Retry</button>
        </div>

        <!-- Empty state -->
        <div v-else-if="!status" class="status-empty">
            <p class="hint">Upload a video to start transcription</p>
        </div>
    </div>
</template>

<script setup lang="ts">
defineProps<{
    status: string;
    message: string;
    progress: number;
    fileUrl: string | null;
}>();

defineEmits<{
    retry: [];
}>();

function extractFileName(url: string): string {
    const parts = url.split('/');
    return parts[parts.length - 1] || 'download';
}
</script>

<style scoped>
.task-status {
    text-align: center;
    padding: 1.5rem;
}

/* Processing */
.status-processing {
    padding: 2rem 0;
}

.spinner {
    width: 48px;
    height: 48px;
    border: 4px solid #e5e7eb;
    border-top-color: #3b82f6;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 1rem;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

.status-message {
    color: #374151;
    font-size: 1rem;
    margin: 0.5rem 0;
}

.progress-bar {
    width: 100%;
    max-width: 400px;
    height: 20px;
    background: #e5e7eb;
    border-radius: 10px;
    overflow: hidden;
    margin: 0.75rem auto;
}

.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #3b82f6, #60a5fa);
    transition: width 0.3s ease;
    border-radius: 10px;
}

.progress-text {
    color: #6b7280;
    font-size: 0.85rem;
    margin: 0;
}

/* Completed */
.status-completed {
    padding: 1.5rem 0;
}

.status-icon {
    font-size: 2.5rem;
    margin-bottom: 0.5rem;
}

.download-section {
    margin-top: 1rem;
}

.btn-download {
    display: inline-block;
    padding: 0.75rem 1.5rem;
    background: #10b981;
    color: white;
    text-decoration: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 1rem;
    transition: background 0.15s;
}

.btn-download:hover {
    background: #059669;
}

/* Failed */
.status-failed {
    padding: 1.5rem 0;
}

.status-failed .status-message {
    color: #dc2626;
    background: #fef2f2;
    padding: 0.75rem;
    border-radius: 8px;
    border: 1px solid #fecaca;
}

.btn-retry {
    margin-top: 1rem;
    padding: 0.5rem 1rem;
    background: #3b82f6;
    color: white;
    border: none;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 600;
}

.btn-retry:hover {
    background: #2563eb;
}

/* Empty */
.status-empty .hint {
    color: #9ca3af;
    font-style: italic;
}
</style>
