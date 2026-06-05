/**
 * HTTP API client for the Subtitler backend.
 */
import type { LanguageInfo, SubtitleFormat, TaskResponse, UploadResponse } from '../types';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

export function useApi() {

    async function getLanguages(): Promise<LanguageInfo[]> {
        const res = await fetch(`${API_BASE}/languages`);
        if (!res.ok) throw new Error(`Failed to fetch languages: ${res.status}`);
        const data = await res.json();
        return data.languages;
    }

    async function uploadVideo(
        file: File,
        language: string,
        format: SubtitleFormat,
    ): Promise<UploadResponse> {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('language', language);
        formData.append('format', format);

        const res = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData,
        });

        if (!res.ok) {
            const errorText = await res.text();
            throw new Error(`Upload failed: ${res.status} ${errorText}`);
        }

        return res.json() as Promise<UploadResponse>;
    }

    async function getTask(taskId: string): Promise<TaskResponse> {
        const res = await fetch(`${API_BASE}/tasks/${taskId}`);
        if (!res.ok) throw new Error(`Failed to fetch task: ${res.status}`);
        return res.json() as Promise<TaskResponse>;
    }

    async function getAllTasks(): Promise<TaskResponse[]> {
        const res = await fetch(`${API_BASE}/tasks`);
        if (!res.ok) throw new Error(`Failed to fetch tasks: ${res.status}`);
        const data = await res.json();
        return Array.isArray(data) ? data : [];
    }

    function getOutputUrl(taskId: string, filename: string): string {
        return `${API_BASE}/output/${taskId}/${filename}`;
    }

    return {
        getLanguages,
        uploadVideo,
        getTask,
        getAllTasks,
        getOutputUrl,
    };
}
