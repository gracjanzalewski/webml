export class WebGPUBackend {
    device: GPUDevice | null = null;

    async init(): Promise<void> {
        if (this.device) return;

        if (!navigator.gpu) {
            throw new Error("WebGPU not supported in this browser.");
        }

        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            throw new Error("Failed to request WebGPU adapter.");
        }

        this.device = await adapter.requestDevice();
    }

    getDevice(): GPUDevice {
        if (!this.device) {
            throw new Error("Backend not initialized. Call init() first.");
        }
        return this.device;
    }
}

export const backend = new WebGPUBackend();
