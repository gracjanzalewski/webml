import { useState, useCallback, useRef, useEffect } from 'react';
import { Model } from '../model';
import type { ProfileData } from '../model';
import { Tensor } from '../tensor';
import { useWebGPU } from './useWebGPU';

export interface ModelResult {
    result: number[] | null;
    error: Error | null;
    isLoading: boolean;
}

export function useModel(modelBuilder: () => Promise<Model>, deps: any[] = []) {
    const { isReady, error: backendError } = useWebGPU();
    const [model, setModel] = useState<Model | null>(null);
    const [error, setError] = useState<Error | null>(null);
    const [loading, setLoading] = useState(false);

    // We keep a secondary ref for runInference to access the model imperatively
    // without depending on the state update cycle, although 'model' state is fine too.
    const modelRef = useRef<Model | null>(null);

    // Initialize model when backend is ready
    useEffect(() => {
        if (!isReady) return;

        let mounted = true;
        setLoading(true);

        modelBuilder().then(m => {
            if (mounted) {
                setModel(m);
                modelRef.current = m;
                setLoading(false);
            } else {
                m.destroy();
            }
        }).catch(e => {
            if (mounted) {
                setError(e);
                setLoading(false);
            }
        });

        return () => {
            mounted = false;
        };
    }, [isReady, ...deps]);

    // Validation cleanup
    useEffect(() => {
        return () => {
            // If the effect above runs again, it replaces 'model'.
            // We should destroy the OLD model. 
            // The cleanup function of the useEffect above handles unmounting during load.
            // This useEffect handles manual replacement?
            // Actually, the previous implementation was fine.
            model?.destroy();
        };
    }, [model]);

    const runInference = useCallback(async (data: number[], shape: number[], profile: boolean = false): Promise<{ output: number[], profile?: ProfileData }> => {
        // Use ref if available, else state
        // (State is safer for rendering, ref is safer for callbacks if deps missing)
        const activeModel = modelRef.current || model;

        if (!activeModel) {
            throw new Error("Model not ready");
        }

        const input = await Tensor.create(data, shape);
        try {
            const outputTensor = await activeModel.predict(input, { profile });
            const outputData = await outputTensor.read();

            // Cleanup:
            // input is owned by us (created here)
            input.destroy();
            // output from predict is owned by us
            const prof = activeModel.lastProfile;

            outputTensor.destroy();

            return {
                output: Array.from(outputData),
                profile: prof
            };
        } catch (e) {
            input.destroy();
            throw e;
        }
    }, [model]);

    return {
        runInference,
        error: error || backendError,
        isLoading: loading || (!isReady && !backendError)
    };
}


