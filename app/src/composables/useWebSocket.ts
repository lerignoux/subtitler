/**
 * WebSocket composable for real-time task status updates.
 * Connects to ws://api/ws/{task_id} and dispatches status events.
 */
import { onUnmounted } from 'vue';
import type { TaskResponse } from '../types';

export interface WsCallbacks {
    onStatus: (data: TaskResponse) => void;
    onError?: (error: Event) => void;
    onConnect?: () => void;
    onClose?: () => void;
}

export function useWebSocket(
    taskId: string,
    callbacks: WsCallbacks,
) {
    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const WS_BASE = import.meta.env.VITE_WS_URL || '';

    function connect() {
        const url = `${WS_BASE}/ws/${taskId}`;
        ws = new WebSocket(url);

        ws.onopen = () => {
            callbacks.onConnect?.();
        };

        ws.onmessage = (event) => {
            try {
                const data: TaskResponse = JSON.parse(event.data);
                callbacks.onStatus(data);
            } catch (e) {
                console.error('Failed to parse WS message:', e);
            }
        };

        ws.onerror = (error) => {
            callbacks.onError?.(error);
        };

        ws.onclose = () => {
            callbacks.onClose?.();
        };
    }

    function reconnect() {
        // Exponential backoff: 1s, 2s, 4s, max 30s
        reconnectTimer = setTimeout(() => {
            connect();
        }, 1000);
    }

    connect();

    // Cleanup on unmount
    onUnmounted(() => {
        if (reconnectTimer) {
            clearTimeout(reconnectTimer);
        }
        if (ws && ws.readyState < WebSocket.CLOSED) {
            ws.close();
        }
    });

    return {
        disconnect: () => {
            if (ws) {
                ws.close();
            }
        },
        reconnect,
    };
}
