<template>
    <div v-if="tasks.length > 0" class="task-resume-panel">
        <h3>📋 Saved Tasks</h3>

        <div class="task-list">
            <!-- Active tasks -->
            <template v-if="activeTasks.length > 0">
                <div class="task-section-label">In Progress</div>
                <div
                    v-for="task in activeTasks"
                    :key="task.taskId"
                    class="task-item task-item--active"
                >
                    <div class="task-item-info">
                        <p class="task-name">{{ task.fileName }}</p>
                        <p class="task-meta">
                            {{ task.language }} · {{ task.format }} · {{ formatDate(task.submittedAt) }}
                        </p>
                    </div>
                    <div class="task-item-actions">
                        <span class="task-badge" :class="'task-badge--' + task.status">
                            {{ task.status }}
                        </span>
                        <button class="btn-icon" @click="$emit('select', task.taskId)" title="Resume">
                            ▶
                        </button>
                    </div>
                </div>
            </template>

            <!-- Completed tasks -->
            <template v-if="completedTasks.length > 0">
                <div class="task-section-label">Completed</div>
                <div
                    v-for="task in completedTasks"
                    :key="task.taskId"
                    class="task-item task-item--completed"
                >
                    <div class="task-item-info">
                        <p class="task-name">{{ task.fileName }}</p>
                        <p class="task-meta">
                            {{ task.language }} · {{ task.format }} · {{ formatDate(task.submittedAt) }}
                        </p>
                    </div>
                    <div class="task-item-actions">
                        <span class="task-badge task-badge--completed">Done</span>
                        <a
                            v-if="task.fileUrl"
                            :href="task.fileUrl"
                            :download="extractFileName(task.fileUrl)"
                            class="btn-icon btn-download"
                            title="Download"
                        >
                            📥
                        </a>
                        <button class="btn-icon" @click="$emit('remove', task.taskId)" title="Remove">
                            🗑
                        </button>
                    </div>
                </div>
            </template>
        </div>
    </div>
</template>

<script setup lang="ts">
import type { StoredTask } from '../types';

const props = defineProps<{
    tasks: StoredTask[];
}>();

defineEmits<{
    select: [taskId: string];
    remove: [taskId: string];
}>();

import { computed } from 'vue';

const activeTasks = computed(() =>
    props.tasks.filter((t) => t.status === 'queued' || t.status === 'processing'),
);

const completedTasks = computed(() =>
    props.tasks.filter((t) => t.status === 'completed'),
);

function formatDate(ts: number): string {
    const d = new Date(ts);
    return d.toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
    });
}

function extractFileName(url: string): string {
    const parts = url.split('/');
    return parts[parts.length - 1] || 'download';
}
</script>

<style scoped>
.task-resume-panel {
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1.5rem;
}

h3 {
    margin: 0 0 0.75rem;
    font-size: 1.05rem;
    color: #374151;
}

.task-list {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
}

.task-section-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.5rem;
}

.task-section-label:first-child {
    margin-top: 0;
}

.task-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1rem;
    background: white;
    border-radius: 8px;
    border: 1px solid #e5e7eb;
    transition: all 0.15s;
}

.task-item--active {
    border-left: 3px solid #3b82f6;
}

.task-item--completed {
    border-left: 3px solid #10b981;
}

.task-item-info {
    flex: 1;
    min-width: 0;
}

.task-name {
    margin: 0;
    font-size: 0.95rem;
    font-weight: 600;
    color: #111827;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.task-meta {
    margin: 0.2rem 0 0;
    font-size: 0.8rem;
    color: #6b7280;
}

.task-item-actions {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-shrink: 0;
    margin-left: 1rem;
}

.task-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: capitalize;
}

.task-badge--queued { background: #eff6ff; color: #2563eb; }
.task-badge--processing { background: #fef3c7; color: #d97706; }
.task-badge--completed { background: #d1fae5; color: #059669; }
.task-badge--failed { background: #fee2e2; color: #dc2626; }

.btn-icon {
    background: none;
    border: none;
    font-size: 1.1rem;
    cursor: pointer;
    padding: 0.2rem 0.3rem;
    border-radius: 6px;
    transition: all 0.15s;
    text-decoration: none;
}

.btn-icon:hover {
    background: #f3f4f6;
}

.btn-download {
    color: #10b981;
}
</style>
