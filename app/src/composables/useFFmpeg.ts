/**
 * FFmpeg.wasm composable for in-browser subtitle burning.
 * Uses @ffmpeg/ffmpeg and @ffmpeg/util for client-side processing.
 */
import { ref, readonly } from 'vue';
import type { FFmpeg } from '@ffmpeg/ffmpeg';
import { fetchFile, toBlobURL } from '@ffmpeg/util';

export interface FfprobeResult {
    format?: {
        duration?: string;
        size?: string;
    };
}

export interface UseFFmpegReturn {
    isLoaded: boolean;
    isProcessing: boolean;
    status: string;
    progress: number;
    outputBlob: Blob | null;
    outputUrl: string | null;
    ffmpeg: FFmpeg | null;
    loadFFmpeg: () => Promise<void>;
    burnSubtitles: (
        videoFile: File,
        srtFile: File,
    ) => Promise<void>;
    cleanup: () => void;
}

let ffmpegInstance: FFmpeg | null = null;

export function useFFmpeg(): UseFFmpegReturn {
    const isLoaded = ref(false);
    const isProcessing = ref(false);
    const status = ref('');
    const progress = ref(0);
    const outputBlob = ref<Blob | null>(null);
    const outputUrl = ref<string | null>(null);

    async function loadFFmpeg(): Promise<void> {
        if (isLoaded.value) return;

        status.value = 'Loading FFmpeg WASM...';
        try {
            const ffmpeg = new FFmpeg();
            const baseURL = 'https://unpkg.com/@ffmpeg/core@0.12.6/dist/umd';

            ffmpeg.on('log', ({ message }: { message: string }) => {
                console.log('[FFmpeg]', message);
            });

            ffmpeg.on('progress', ({ progress: p }: { progress: number }) => {
                progress.value = Math.round(p * 100);
            });

            await ffmpeg.load({
                coreURL: await toBlobURL(
                    `${baseURL}/ffmpeg-core.js`,
                    'text/javascript',
                ),
                wasmURL: await toBlobURL(
                    `${baseURL}/ffmpeg-core.wasm`,
                    'application/wasm',
                ),
            });

            ffmpegInstance = ffmpeg;
            isLoaded.value = true;
            status.value = 'FFmpeg ready!';
        } catch (error: unknown) {
            const err = error as Error;
            console.error('Failed to load FFmpeg:', err);
            status.value = `Error: ${err.message}`;
            throw err;
        }
    }

    async function burnSubtitles(
        videoFile: File,
        srtFile: File,
    ): Promise<void> {
        if (!ffmpegInstance || !isLoaded.value) {
            await loadFFmpeg();
        }

        isProcessing.value = true;
        status.value = 'Burning subtitles into video...';
        progress.value = 0;

        try {
            const ffmpeg = ffmpegInstance!;

            // Write input files
            await ffmpeg.writeFile('input.mp4', await fetchFile(videoFile));
            await ffmpeg.writeFile('subtitle.srt', await fetchFile(srtFile));

            // Burn subtitles using the subtitles filter
            await ffmpeg.exec([
                '-i', 'input.mp4',
                '-vf', 'subtitles=subtitle.srt:force_style=\'FontSize=20\'',
                '-c:a', 'copy',
                'output.mp4',
            ]);

            // Read output
            const data = await ffmpeg.readFile('output.mp4');
            outputBlob.value = new Blob([data.buffer], { type: 'video/mp4' });
            outputUrl.value = URL.createObjectURL(outputBlob.value);
            status.value = 'Subtitle burning complete!';
        } catch (error: unknown) {
            const err = error as Error;
            console.error('FFmpeg processing error:', err);
            status.value = `Error: ${err.message}`;
            throw err;
        } finally {
            isProcessing.value = false;
        }
    }

    function cleanup(): void {
        if (outputUrl.value) {
            URL.revokeObjectURL(outputUrl.value);
            outputUrl.value = null;
        }
        outputBlob.value = null;
    }

    return {
        isLoaded: readonly(isLoaded),
        isProcessing: readonly(isProcessing),
        status: readonly(status),
        progress: readonly(progress),
        outputBlob: readonly(outputBlob),
        outputUrl: readonly(outputUrl),
        ffmpeg: ffmpegInstance,
        loadFFmpeg,
        burnSubtitles,
        cleanup,
    };
}
