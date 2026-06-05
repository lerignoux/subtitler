<template>
    <div class="subtitle-options">
        <h3>Subtitle Options</h3>

        <div class="field">
            <label for="language">Language</label>
            <select id="language" v-model="localLanguage" :disabled="loadingLanguages">
                <option v-if="loadingLanguages" value="">Loading languages...</option>
                <option v-else value="auto">Auto-detect</option>
                <option
                    v-for="lang in languages"
                    :key="lang.code"
                    :value="lang.code"
                >
                    {{ lang.name }}
                </option>
            </select>
        </div>

        <fieldset>
            <legend>Output Format</legend>
            <div class="format-options">
                <label class="format-option" :class="{ active: localFormat === 'srt' }">
                    <input
                        type="radio"
                        name="format"
                        value="srt"
                        v-model="localFormat"
                    />
                    <span class="format-icon">📝</span>
                    <span class="format-label">
                        <strong>SRT File</strong>
                        <span class="format-desc">Download a raw subtitle file</span>
                    </span>
                </label>

                <label class="format-option" :class="{ active: localFormat === 'embed' }">
                    <input
                        type="radio"
                        name="format"
                        value="embed"
                        v-model="localFormat"
                    />
                    <span class="format-icon">📀</span>
                    <span class="format-label">
                        <strong>Embed Subtitles</strong>
                        <span class="format-desc">Add SRT track to the video</span>
                    </span>
                </label>

                <label class="format-option" :class="{ active: localFormat === 'burn' }">
                    <input
                        type="radio"
                        name="format"
                        value="burn"
                        v-model="localFormat"
                    />
                    <span class="format-icon">🔥</span>
                    <span class="format-label">
                        <strong>Burn Subtitles</strong>
                        <span class="format-desc">Hardcode subtitles into frames</span>
                    </span>
                </label>
            </div>
        </fieldset>

        <div v-if="!loadingLanguages" class="submit-btn">
            <slot :canSubmit="!!localLanguage && !!localFormat">
                <button
                    class="btn-primary"
                    :disabled="!localLanguage || !localFormat"
                >
                    Start Transcription
                </button>
            </slot>
        </div>
    </div>
</template>

<script setup lang="ts">
import { ref, watch, onMounted } from 'vue';
import type { LanguageInfo, SubtitleFormat } from '../types';
import { useApi } from '../composables/useApi';

const props = defineProps<{
    modelLanguage: string;
    modelFormat: SubtitleFormat;
}>();

const emit = defineEmits<{
    'update:modelLanguage': [language: string];
    'update:modelFormat': [format: SubtitleFormat];
    'submit': [];
}>();

const api = useApi();

const localLanguage = ref<string>(props.modelLanguage);
const localFormat = ref<SubtitleFormat>(props.modelFormat);
const languages = ref<LanguageInfo[]>([]);
const loadingLanguages = ref(false);

watch(() => props.modelLanguage, (val) => {
    localLanguage.value = val;
});

watch(() => props.modelFormat, (val) => {
    localFormat.value = val;
});

watch(localLanguage, (val) => emit('update:modelLanguage', val));
watch(localFormat, (val) => emit('update:modelFormat', val));

onMounted(async () => {
    loadingLanguages.value = true;
    try {
        languages.value = await api.getLanguages();
    } catch (e) {
        console.warn('Failed to load languages:', e);
    }
    loadingLanguages.value = false;
});

function handleSubmit() {
    emit('submit');
}

defineExpose({
    handleSubmit,
});
</script>

<style scoped>
.subtitle-options {
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
}

.subtitle-options h3 {
    margin: 0 0 1rem;
    color: #111827;
    font-size: 1.1rem;
}

.field {
    margin-bottom: 1.25rem;
}

.field label {
    display: block;
    margin-bottom: 0.4rem;
    font-weight: 600;
    color: #374151;
    font-size: 0.9rem;
}

.field select {
    width: 100%;
    padding: 0.6rem 0.8rem;
    border: 1px solid #d1d5db;
    border-radius: 8px;
    font-size: 0.95rem;
    background: white;
    cursor: pointer;
}

.field select:disabled {
    background: #f3f4f6;
}

fieldset {
    border: none;
    padding: 0;
    margin: 0 0 1rem;
}

legend {
    font-weight: 600;
    color: #374151;
    font-size: 0.9rem;
    margin-bottom: 0.5rem;
}

.format-options {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
}

.format-option {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    border: 2px solid #e5e7eb;
    border-radius: 10px;
    cursor: pointer;
    transition: all 0.15s;
}

.format-option:hover {
    border-color: #93c5fd;
    background: #eff6ff;
}

.format-option.active {
    border-color: #3b82f6;
    background: #eff6ff;
}

.format-option input[type="radio"] {
    width: 1.1rem;
    height: 1.1rem;
    accent-color: #3b82f6;
}

.format-icon {
    font-size: 1.3rem;
}

.format-label {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
}

.format-label strong {
    color: #111827;
    font-size: 0.95rem;
}

.format-desc {
    font-size: 0.8rem;
    color: #6b7280;
}

.submit-btn {
    margin-top: 1rem;
}

.btn-primary {
    width: 100%;
    padding: 0.75rem 1.5rem;
    background: #3b82f6;
    color: white;
    border: none;
    border-radius: 8px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s;
}

.btn-primary:hover:not(:disabled) {
    background: #2563eb;
}

.btn-primary:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}
</style>
