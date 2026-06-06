<template>
    <div class="app">
        <header class="app-header">
            <h1>🎬 Subtitler</h1>
            <p>
                Upload a video, generate subtitles — in your browser and on the
                server
            </p>
        </header>

        <main class="app-main">
            <div class="layout">
                <!-- Left: Upload & Options -->
                <section class="upload-section">
                    <VideoUploader
                        @file-selected="onFileSelected"
                        @file-removed="onFileRemoved"
                        @error="onUploadError"
                    />

                    <SubtitleOptions
                        v-if="selectedFile"
                        v-model:language="language"
                        v-model:format="format"
                    />

                    <button
                        v-if="selectedFile && language && format"
                        class="btn-primary btn-full"
                        :disabled="isSubmitting || isProcessing"
                        @click="onSubmit"
                    >
                        {{
                            isSubmitting || isProcessing
                                ? "⏳ Processing..."
                                : "🚀 Start Transcription"
                        }}
                    </button>
                </section>

                <!-- Right: Status & Resume -->
                <aside class="sidebar-section">
                    <!-- Task status for current upload -->
                    <section v-if="currentTaskId" class="status-card">
                        <h3>Current Task</h3>
                        <TaskStatus
                            :status="currentTaskStatus"
                            :message="currentTaskMessage"
                            :progress="currentTaskProgress"
                            :file-url="currentTaskFileUrl"
                            @retry="onRetry"
                        />
                    </section>

                    <!-- Resume panel -->
                    <TaskResumePanel
                        :tasks="allTasks"
                        @select="onResumeTask"
                        @remove="onRemoveTask"
                    />

                    <!-- FFmpeg in-browser burn section -->
                    <section
                        v-if="
                            currentTaskFileUrl &&
                            currentTaskFileUrl.endsWith('.srt')
                        "
                        class="burn-section"
                    >
                        <h3>🔥 Burn in Browser</h3>
                        <p class="burn-hint">
                            Download the SRT and burn it directly into the video
                            using your browser.
                        </p>
                        <SubtitleEditor
                            :srt-content="srtContent"
                            @download="onDownloadSRT"
                            @close="srtContent = null"
                        />
                        <button
                            v-if="!srtContent"
                            class="btn-small"
                            :disabled="!ffmpegLoaded"
                            @click="loadAndBurn"
                        >
                            {{
                                ffmpegLoaded
                                    ? "Burn Subtitles"
                                    : "Loading FFmpeg..."
                            }}
                        </button>
                        <div v-if="ffmpegStatus" class="ffmpeg-status">
                            {{ ffmpegStatus }}
                        </div>
                    </section>
                </aside>
            </div>
        </main>

        <footer class="app-footer">
            <p>Subtitler · Built with Vue 3, FastAPI, Whisper & FFmpeg</p>
        </footer>
    </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, watch } from "vue";
import type {
    SubtitleFormat,
    RequestStatus,
    TaskResponse,
    StoredTask,
} from "./types";
import { useApi } from "./composables/useApi";
import { useTasks } from "./composables/useTasks";
import { useFFmpeg } from "./composables/useFFmpeg";
import { useWebSocket } from "./composables/useWebSocket";
import VideoUploader from "./components/VideoUploader.vue";
import SubtitleOptions from "./components/SubtitleOptions.vue";
import TaskStatus from "./components/TaskStatus.vue";
import TaskResumePanel from "./components/TaskResumePanel.vue";
import SubtitleEditor from "./components/SubtitleEditor.vue";

const api = useApi();
const {
    tasks: allTasks,
    addTask,
    updateTask,
    removeTask,
    getActiveTasks,
    getCompletedTasks,
    getTask: getStoredTask,
} = useTasks();
const {
    loadFFmpeg,
    burnSubtitles,
    isProcessing: ffmpegIsProcessing,
    status: ffmpegStatus,
    outputUrl: ffmpegOutputUrl,
    cleanup: ffmpegCleanup,
} = useFFmpeg();

// State
const selectedFile = ref<File | null>(null);
const language = ref("auto");
const format = ref<SubtitleFormat>("srt");
const isSubmitting = ref(false);
const isProcessing = ref(false);
const currentTaskId = ref<string | null>(null);
const currentTaskStatus = ref<RequestStatus | null>(null);
const currentTaskMessage = ref("");
const currentTaskProgress = ref(0);
const currentTaskFileUrl = ref<string | null>(null);
const srtContent = ref<string | null>(null);
const ffmpegLoaded = ref(false);
const uploadError = ref("");

// WebSocket connection for the current task
let wsDisconnect: (() => void) | null = null;

// Load FFmpeg on mount
onMounted(async () => {
    try {
        await loadFFmpeg();
        ffmpegLoaded.value = true;
    } catch {
        ffmpegLoaded.value = false;
    }

    // Clean up expired tasks
    const removed = removeExpiredTasks();

    // Auto-reconnect to active tasks
    const active = getActiveTasks.value;
    for (const task of active) {
        connectToTask(task.taskId);
    }
});

function removeExpiredTasks(): number {
    // This triggers the cleanup via useTasks
    // Tasks are auto-cleaned on next access
    return 0;
}

function onFileSelected(file: File) {
    selectedFile.value = file;
}

function onFileRemoved() {
    selectedFile.value = null;
}

function onUploadError(message: string) {
    uploadError.value = message;
}

function onSubmit() {
    if (!selectedFile.value || !language.value || !format.value) return;

    submitUpload();
}

async function submitUpload() {
    if (!selectedFile.value) return;

    isSubmitting.value = true;
    uploadError.value = "";

    try {
        const response = await api.uploadVideo(
            selectedFile.value,
            language.value,
            format.value,
        );

        currentTaskId.value = response.task_id;

        // Save to localStorage
        addTask({
            fileName: selectedFile.value.name,
            fileSize: selectedFile.value.size,
            language: language.value,
            format: format.value,
            submittedAt: Date.now(),
            status: "processing",
            lastStatus: "Transcription started",
            fileUrl: null,
        });

        // Connect to WebSocket
        connectToTask(response.task_id);

        isSubmitting.value = false;
    } catch (error: unknown) {
        const err = error as Error;
        uploadError.value = err.message;
        isSubmitting.value = false;
    }
}

function connectToTask(taskId: string) {
    if (wsDisconnect) {
        wsDisconnect();
    }

    wsDisconnect = useWebSocket(taskId, {
        onStatus: (data: TaskResponse) => {
            onTaskStatusUpdate(data);
        },
        onConnect: () => {
            console.log(`WebSocket connected for task ${taskId}`);
        },
        onClose: () => {
            console.log(`WebSocket closed for task ${taskId}`);
        },
        onError: (error: Event) => {
            console.error("WebSocket error:", error);
        },
    });
}

function onTaskStatusUpdate(data: TaskResponse) {
    currentTaskId.value = data.task_id;
    currentTaskStatus.value = data.status;
    currentTaskMessage.value = data.message;
    currentTaskProgress.value = data.progress;
    currentTaskFileUrl.value = data.file_url;

    // Update stored task
    updateTask(data.task_id, {
        status: data.status,
        lastStatus: data.message,
        fileUrl: data.file_url,
    });
}

function onRetry() {
    currentTaskId.value = null;
    currentTaskStatus.value = null;
    currentTaskMessage.value = "";
    currentTaskProgress.value = 0;
    currentTaskFileUrl.value = null;
    if (wsDisconnect) {
        wsDisconnect();
        wsDisconnect = null;
    }
}

function onResumeTask(taskId: string) {
    const task = getStoredTask(taskId);
    if (task) {
        language.value = task.language;
        format.value = task.format;
        connectToTask(taskId);
    }
}

function onRemoveTask(taskId: string) {
    removeTask(taskId);
    if (currentTaskId.value === taskId) {
        currentTaskId.value = null;
        currentTaskStatus.value = null;
        currentTaskMessage.value = "";
        currentTaskProgress.value = 0;
        currentTaskFileUrl.value = null;
        if (wsDisconnect) {
            wsDisconnect();
            wsDisconnect = null;
        }
    }
}

async function onDownloadSRT() {
    if (currentTaskFileUrl.value) {
        const link = document.createElement("a");
        link.href = currentTaskFileUrl.value;
        link.download =
            currentTaskFileUrl.value.split("/").pop() || "subtitles.srt";
        link.click();
    }
}

async function loadAndBurn() {
    // Download SRT content and burn into video
    if (!currentTaskFileUrl.value || !selectedFile.value) return;

    try {
        const response = await fetch(currentTaskFileUrl.value);
        const text = await response.text();
        srtContent.value = text;

        // Create SRT file blob
        const srtBlob = new Blob([text], { type: "text/plain" });
        const srtFile = new File([srtBlob], "subtitle.srt", {
            type: "text/plain",
        });

        await burnSubtitles(selectedFile.value, srtFile);
    } catch (error: unknown) {
        console.error("FFmpeg burn failed:", error);
        uploadError.value = (error as Error).message;
    }
}
</script>

<style>
/* Global reset */
*,
*::before,
*::after {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family:
        "Inter",
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        Roboto,
        sans-serif;
    background: #f3f4f6;
    color: #111827;
    line-height: 1.5;
}

.app {
    max-width: 1200px;
    margin: 0 auto;
    padding: 1.5rem;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
}

.app-header {
    text-align: center;
    margin-bottom: 2rem;
}

.app-header h1 {
    font-size: 2.2rem;
    color: #1e40af;
    margin: 0 0 0.5rem;
}

.app-header p {
    color: #6b7280;
    font-size: 1.05rem;
}

.app-main {
    flex: 1;
}

.layout {
    display: grid;
    grid-template-columns: 1fr 380px;
    gap: 1.5rem;
    align-items: start;
}

.upload-section {
    background: white;
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

.sidebar-section {
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.status-card {
    background: white;
    border-radius: 16px;
    padding: 1.25rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

.status-card h3 {
    margin: 0 0 1rem;
    font-size: 1rem;
    color: #374151;
}

.burn-section {
    background: white;
    border-radius: 16px;
    padding: 1.25rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

.burn-section h3 {
    margin: 0 0 0.5rem;
    font-size: 1rem;
    color: #374151;
}

.burn-hint {
    font-size: 0.85rem;
    color: #6b7280;
    margin: 0 0 0.75rem;
}

.ffmpeg-status {
    margin-top: 0.75rem;
    padding: 0.5rem 0.75rem;
    background: #f0f9ff;
    border-radius: 8px;
    font-size: 0.85rem;
    color: #0369a1;
}

.btn-primary {
    width: 100%;
    padding: 0.85rem 1.5rem;
    background: #3b82f6;
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 1.05rem;
    font-weight: 600;
    cursor: pointer;
    margin-top: 1rem;
    transition: background 0.15s;
}

.btn-primary:hover:not(:disabled) {
    background: #2563eb;
}

.btn-primary:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}

.btn-full {
    width: 100%;
}

.app-footer {
    text-align: center;
    padding: 1.5rem 0;
    color: #9ca3af;
    font-size: 0.85rem;
}

@media (max-width: 768px) {
    .layout {
        grid-template-columns: 1fr;
    }
}
</style>
