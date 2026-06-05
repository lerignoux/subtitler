<template>
    <div class="video-uploader">
        <div
            class="drop-zone"
            :class="{ 'drag-over': isDragOver, 'has-file': file }"
            @dragover.prevent="onDragOver"
            @dragleave.prevent="onDragLeave"
            @drop.prevent="onDrop"
            @click="triggerFileInput"
        >
            <input
                ref="fileInput"
                type="file"
                accept="video/mp4,video/webm,video/quicktime,video/x-msvideo,.mp4,.webm,.mov,.avi"
                @change="onFileSelected"
                style="display: none"
            />
            <div class="icon" v-if="!file">🎬</div>
            <div class="icon" v-else>📹</div>
            <p v-if="!file" class="drop-text">
                <strong>Drag & drop a video file</strong> or click to browse
            </p>
            <p v-else class="drop-text">Click to change file</p>
            <p class="hint">
                Supports MP4, WebM, MOV, AVI · Max {{ maxFileSizeLabel }}
            </p>
        </div>

        <div v-if="file" class="file-info">
            <div class="file-icon">📄</div>
            <div class="file-details">
                <p class="file-name">{{ file.name }}</p>
                <p class="file-size">{{ formatSize(file.size) }}</p>
            </div>
            <button class="btn-remove" @click.stop="removeFile" title="Remove">✕</button>
        </div>

        <div v-if="error" class="error-message">{{ error }}</div>
    </div>
</template>

<script setup lang="ts">
import { ref } from 'vue';

const props = withDefaults(defineProps<{
    maxFileSize?: number;
}>(), {
    maxFileSize: 2 * 1024 * 1024 * 1024, // 2GB
});

const emit = defineEmits<{
    'file-selected': [file: File];
    'file-removed': [];
    'error': [message: string];
}>();

const fileInput = ref<HTMLInputElement | null>(null);
const file = ref<File | null>(null);
const isDragOver = ref(false);
const error = ref('');

function triggerFileInput() {
    fileInput.value?.click();
}

function onDragOver() {
    isDragOver.value = true;
}

function onDragLeave() {
    isDragOver.value = false;
}

function onDrop(event: DragEvent) {
    isDragOver.value = false;
    const files = event.dataTransfer?.files;
    if (files && files.length > 0) {
        validateAndSet(files[0]);
    }
}

function onFileSelected(event: Event) {
    const input = event.target as HTMLInputElement;
    const files = input.files;
    if (files && files.length > 0) {
        validateAndSet(files[0]);
    }
}

function validateAndSet(fileToSet: File) {
    error.value = '';

    // Check file type
    const validTypes = [
        'video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo',
        'video/avi',
    ];
    const validExtensions = ['.mp4', '.webm', '.mov', '.avi'];
    const ext = '.' + fileToSet.name.split('.').pop()?.toLowerCase();

    if (!validTypes.includes(fileToSet.type) && !validExtensions.includes(ext)) {
        error.value = `Unsupported file format: ${ext}. Please use MP4, WebM, MOV, or AVI.`;
        emit('error', error.value);
        return;
    }

    // Check file size
    if (fileToSet.size > props.maxFileSize) {
        error.value = `File too large: ${formatSize(fileToSet.size)}. Max is ${formatSize(props.maxFileSize)}.`;
        emit('error', error.value);
        return;
    }

    file.value = fileToSet;
    emit('file-selected', fileToSet);
}

function removeFile() {
    file.value = null;
    if (fileInput.value) {
        fileInput.value.value = '';
    }
    emit('file-removed');
}

function formatSize(bytes: number): string {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round((bytes / Math.pow(k, i)) * 100) / 100 + ' ' + sizes[i];
}
</script>

<style scoped>
.video-uploader {
    width: 100%;
}

.drop-zone {
    border: 3px dashed #d1d5db;
    border-radius: 16px;
    padding: 3rem 2rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s ease;
    background: #f9fafb;
}

.drop-zone:hover {
    border-color: #3b82f6;
    background: #eff6ff;
}

.drop-zone.drag-over {
    border-color: #3b82f6;
    background: #dbeafe;
    transform: scale(1.01);
}

.drop-zone.has-file {
    border-style: solid;
    border-color: #10b981;
    background: #ecfdf5;
}

.icon {
    font-size: 3.5rem;
    margin-bottom: 1rem;
}

.drop-text {
    font-size: 1.1rem;
    color: #374151;
    margin: 0 0 0.5rem;
}

.drop-text strong {
    color: #1d4ed8;
}

.hint {
    font-size: 0.85rem;
    color: #9ca3af;
    margin: 0;
}

.file-info {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 12px;
    margin-top: 1rem;
}

.file-icon {
    font-size: 1.5rem;
}

.file-name {
    margin: 0;
    font-weight: 600;
    color: #111827;
    word-break: break-all;
}

.file-size {
    margin: 0;
    font-size: 0.85rem;
    color: #6b7280;
}

.btn-remove {
    background: none;
    border: none;
    font-size: 1.2rem;
    color: #9ca3af;
    cursor: pointer;
    padding: 0.25rem 0.5rem;
    border-radius: 6px;
    transition: all 0.15s;
}

.btn-remove:hover {
    color: #dc2626;
    background: #fef2f2;
}

.error-message {
    color: #dc2626;
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-top: 1rem;
    font-size: 0.9rem;
}
</style>
