import { useState, useEffect } from 'react';
import { backend } from '@webml/core';

export interface WebGPUState {
    isReady: boolean;
    error: Error | null;
}

export function useWebGPU(): WebGPUState {
    const [status, setStatus] = useState<WebGPUState>({
        isReady: false,
        error: null,
    });

    useEffect(() => {
        let mounted = true;

        async function init() {
            try {
                await backend.init();
                if (mounted) {
                    setStatus({ isReady: true, error: null });
                }
            } catch (err: any) {
                if (mounted) {
                    setStatus({ isReady: false, error: err });
                }
            }
        }

        init();

        return () => {
            mounted = false;
        };
    }, []);

    return status;
}
