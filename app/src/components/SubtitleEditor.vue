<template>
    <div class="subtitle-editor" v-if="srtContent !== null">
        <div class="editor-header">
            <h3>📝 Subtitle Preview</h3>
            <div class="editor-actions">
                <button class="btn-small" @click="$emit('download')" :disabled="!srtContent">
                    💾 Download SRT
                </button>
                <button class="btn-small btn-close" @click="$emit('close')">✕</button>
            </div>
        </div>

        <div class="editor-body">
            <textarea
                ref="editorRef"
                v-model="srtContent"
                class="srt-textarea"
                spellcheck="false"
                placeholder="Subtitle content will appear here..."
            ></textarea>
        </div>
    </div>

    <div v-else class="editor-empty">
        <p>No subtitle content available.</p>
        <p class="hint">Download the SRT file first, then open it for editing.</p>
    </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue';

defineProps<{
    srtContent: string | null;
}>();

defineEmits<{
    download: [];
    close: [];
}>();

const editorRef = ref<HTMLTextAreaElement | null>(null);

// Keep local state in sync with prop
const srtContent = ref<string | null>(null);

watch(
    () => props.srtContent,
    (val) => {
        srtContent.value = val;
    },
    { immediate: true },
);
</script>

<style scoped>
.subtitle-editor {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    overflow: hidden;
}

.editor-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 1rem 1.25rem;
    background: #f9fafb;
    border-bottom: 1px solid #e5e7eb;
}

.editor-header h3 {
    margin: 0;
    font-size: 1.05rem;
    color: #374151;
}

.editor-actions {
    display: flex;
    gap: 0.5rem;
}

.btn-small {
    padding: 0.4rem 0.8rem;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    background: white;
    cursor: pointer;
    font-size: 0.85rem;
    transition: all 0.15s;
}

.btn-small:hover:not(:disabled) {
    background: #f3f4f6;
    border-color: #9ca3af;
}

.btn-small:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.btn-close {
    color: #9ca3af;
}

.btn-close:hover {
    color: #dc2626;
}

.editor-body {
    padding: 1rem;
}

.srt-textarea {
    width: 100%;
    min-height: 300px;
    max-height: 500px;
    padding: 1rem;
    font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.85rem;
    line-height: 1.6;
    color: #374151;
    background: #111827;
    color: #e5e7eb;
    border: none;
    border-radius: 8px;
    resize: vertical;
    outline: none;
    tab-size: 2;
}

.srt-textarea:focus {
    box-shadow: 0 0 0 2px #3b82f6;
}

.editor-empty {
    text-align: center;
    padding: 2rem;
    color: #9ca3af;
}

.hint {
    font-size: 0.85rem;
    margin-top: 0.25rem;
}
</style>
