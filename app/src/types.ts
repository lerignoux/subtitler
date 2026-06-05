/**
 * Subtitler frontend TypeScript types.
 */

export type TaskStatus = 'queued' | 'processing' | 'completed' | 'failed';
export type SubtitleFormat = 'srt' | 'embed' | 'burn';

export interface StoredTask {
    taskId: string;
    fileName: string;
    fileSize: number;
    language: string;
    format: SubtitleFormat;
    submittedAt: number;
    status: TaskStatus;
    lastStatus: string;
    fileUrl: string | null;
}

export interface TaskResponse {
    task_id: string;
    status: TaskStatus;
    progress: number;
    message: string;
    file_url: string | null;
    language: string;
    format: SubtitleFormat;
    created_at: string;
    video_name: string;
}

export interface UploadResponse {
    task_id: string;
    status: string;
    message: string;
}

export interface LanguageInfo {
    code: string;
    name: string;
}
