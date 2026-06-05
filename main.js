import { createApp, ref, onMounted } from 'vue';
import { FFmpeg } from '@ffmpeg/ffmpeg';
import { fetchFile, toBlobURL } from '@ffmpeg/util';
import App from './App.vue';

const ffmpeg = new FFmpeg();

createApp({
    setup() {
        const isLoading = ref(true);
        const isProcessing = ref(false);
        const status = ref('Initializing...');
        const progress = ref(0);
        const file = ref(null);
        const output = ref(null);

        const loadFFmpeg = async () => {
            status.value = 'Loading FFmpeg WASM...';
            try {
                const baseURL = 'https://unpkg.com/@ffmpeg/core@0.12.6/dist/umd';
                await ffmpeg.load({
                    coreURL: await toBlobURL(`${baseURL}/ffmpeg-core.js`, 'text/javascript'),
                    wasmURL: await toBlobURL(`${baseURL}/ffmpeg-core.wasm`, 'application/wasm'),
                });
                status.value = 'FFmpeg loaded successfully!';
                isLoading.value = false;
            } catch (error) {
                console.error('Failed to load FFmpeg:', error);
                status.value = `Error: ${error.message}`;
                isLoading.value = false;
            }
        };

        const processVideo = async () => {
            if (!file.value) return;

            isProcessing.value = true;
            status.value = 'Processing video...';

            try {
                const inputFilename = 'input.mp4';
                const outputFilename = 'output.mp4';

                // Write input file
                ffmpeg.writeFile(inputFilename, await fetchFile(file.value));

                // Run FFmpeg command
                await ffmpeg.exec([
                    '-i', inputFilename,
                    '-vf', 'subtitles=subtitle.srt',
                    outputFilename
                ]);

                // Read output file
                const data = await ffmpeg.readFile(outputFilename);
                output.value = new Blob([data.buffer], { type: 'video/mp4' });
                status.value = 'Processing complete!';
            } catch (error) {
                console.error('Processing error:', error);
                status.value = `Error: ${error.message}`;
            } finally {
                isProcessing.value = false;
            }
        };

        const handleFileUpload = (event) => {
            file.value = event.target.files[0];
        };

        onMounted(() => {
            loadFFmpeg();
        });

        return {
            isLoading,
            isProcessing,
            status,
            progress,
            file,
            output,
            processVideo,
            handleFileUpload
        };
    }
}).mount('#app');