/**
 * LocalStorage persistence for subtitler tasks.
 * Survives page reloads, enables resume of in-progress tasks.
 */
import { ref, readonly } from 'vue';
import type { StoredTask, TaskStatus } from '../types';

const STORAGE_KEY = 'subtitler_tasks';
const EXPIRY_HOURS = 24;

function loadTasks(): StoredTask[] {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return [];
        const tasks = JSON.parse(raw) as StoredTask[];
        // Filter out expired tasks
        const now = Date.now();
        const cutoff = now - EXPIRY_HOURS * 3600 * 1000;
        return tasks.filter((t) => t.submittedAt > cutoff);
    } catch {
        return [];
    }
}

function saveTasks(tasks: StoredTask[]) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(tasks));
}

export function useTasks() {
    const tasks = ref<StoredTask[]>(loadTasks());

    function getTask(taskId: string): StoredTask | undefined {
        return tasks.value.find((t) => t.taskId === taskId);
    }

    function addTask(task: Omit<StoredTask, 'taskId'>): StoredTask {
        const newTask: StoredTask = {
            ...task,
            taskId: crypto.randomUUID(),
        };
        tasks.value.push(newTask);
        saveTasks(tasks.value);
        return newTask;
    }

    function updateTask(
        taskId: string,
        updates: Partial<Pick<StoredTask, 'status' | 'lastStatus' | 'fileUrl'>>,
    ): boolean {
        const idx = tasks.value.findIndex((t) => t.taskId === taskId);
        if (idx === -1) return false;

        tasks.value[idx] = {
            ...tasks.value[idx],
            ...updates,
            status: updates.status ?? tasks.value[idx].status,
        };
        saveTasks(tasks.value);
        return true;
    }

    function removeTask(taskId: string): boolean {
        const before = tasks.value.length;
        tasks.value = tasks.value.filter((t) => t.taskId !== taskId);
        if (tasks.value.length < before) {
            saveTasks(tasks.value);
            return true;
        }
        return false;
    }

    function removeExpired(): number {
        const now = Date.now();
        const cutoff = now - EXPIRY_HOURS * 3600 * 1000;
        const before = tasks.value.length;
        tasks.value = tasks.value.filter((t) => t.submittedAt > cutoff);
        if (tasks.value.length < before) {
            saveTasks(tasks.value);
        }
        return before - tasks.value.length;
    }

    function getActiveTasks(): StoredTask[] {
        return tasks.value.filter(
            (t) => t.status === 'queued' || t.status === 'processing',
        );
    }

    function getCompletedTasks(): StoredTask[] {
        return tasks.value.filter((t) => t.status === 'completed');
    }

    return {
        tasks: readonly(tasks),
        getTask,
        addTask,
        updateTask,
        removeTask,
        removeExpired,
        getActiveTasks,
        getCompletedTasks,
    };
}
