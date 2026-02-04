import { backend } from './backend';
import type { Shape } from './types';

export class Tensor {
    shape: Shape;
    gpuBuffer: GPUBuffer;

    /** Gradient tensor (populated during backward pass) */
    grad?: Tensor;

    /** Whether this tensor requires gradient computation */
    requiresGrad: boolean = false;

    constructor(gpuBuffer: GPUBuffer, shape: Shape) {
        this.shape = shape;
        this.gpuBuffer = gpuBuffer;
    }

    static async create(data: number[] | Float32Array, shape: Shape): Promise<Tensor> {
        const device = backend.getDevice();
        const size = data.length * 4; // float32 is 4 bytes

        // Verify shape matches data length
        const shapeSize = shape.reduce((a, b) => a * b, 1);
        if (shapeSize !== data.length) {
            throw new Error(`Shape [${shape}] does not match data length ${data.length}`);
        }

        // Create mapped buffer to upload data
        // Usage: STORAGE for compute kernels, COPY_SRC to read back, COPY_DST for uploading
        const gpuBuffer = device.createBuffer({
            size,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true
        });

        const arrayBuffer = gpuBuffer.getMappedRange();
        new Float32Array(arrayBuffer).set(data);
        gpuBuffer.unmap();

        return new Tensor(gpuBuffer, shape);
    }

    static async zeros(shape: Shape): Promise<Tensor> {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = new Float32Array(size); // Zero initialized by default
        return Tensor.create(data, shape);
    }

    async read(): Promise<Float32Array> {
        const device = backend.getDevice();
        const size = this.gpuBuffer.size;

        // Create a staging buffer for reading
        const stagingBuffer = device.createBuffer({
            size,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });

        // Copy from storage buffer to staging buffer
        const commandEncoder = device.createCommandEncoder();
        commandEncoder.copyBufferToBuffer(this.gpuBuffer, 0, stagingBuffer, 0, size);
        device.queue.submit([commandEncoder.finish()]);

        // Map staging buffer
        await stagingBuffer.mapAsync(GPUMapMode.READ);
        const arrayBuffer = stagingBuffer.getMappedRange();
        const result = new Float32Array(arrayBuffer.slice(0)); // Copy data
        stagingBuffer.unmap();
        stagingBuffer.destroy(); // Cleanup staging buffer

        return result;
    }

    /**
     * Zero out the gradient tensor.
     */
    zeroGrad(): void {
        if (this.grad) {
            this.grad.release();
            this.grad = undefined;
        }
    }

    /**
     * Accumulate gradient from another tensor.
     */
    async accumulateGrad(gradTensor: Tensor): Promise<void> {
        if (!this.grad) {
            // First gradient - just store it
            this.grad = gradTensor;
        } else {
            // Accumulate by adding to existing gradient
            const device = backend.getDevice();
            const n = this.shape.reduce((a, b) => a * b, 1);

            const shader = `
                @group(0) @binding(0) var<storage, read_write> acc : array<f32>;
                @group(0) @binding(1) var<storage, read> add : array<f32>;

                @compute @workgroup_size(256)
                fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
                    let idx = gid.x;
                    if (idx >= arrayLength(&acc)) { return; }
                    acc[idx] = acc[idx] + add[idx];
                }
            `;

            const pipeline = device.createComputePipeline({
                layout: 'auto',
                compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
            });

            const bindGroup = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.grad.gpuBuffer } },
                    { binding: 1, resource: { buffer: gradTensor.gpuBuffer } },
                ]
            });

            const commandEncoder = device.createCommandEncoder();
            const pass = commandEncoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.dispatchWorkgroups(Math.ceil(n / 256));
            pass.end();
            device.queue.submit([commandEncoder.finish()]);

            gradTensor.release(); // Cleanup the input gradient tensor
        }
    }

    /** Reference count for memory management */
    private refCount: number = 1;

    /**
     * Retain this tensor (increment ref count).
     * Call this when storing a reference to the tensor that you want to keep peristent.
     */
    retain(): Tensor {
        this.refCount++;
        return this;
    }

    /**
     * Release this tensor (decrement ref count).
     * If ref count reaches 0, the GPU buffer is destroyed.
     */
    release(): void {
        this.refCount--;
        if (this.refCount <= 0) {
            this.destroy();
        }
    }

    destroy() {
        if (this.refCount > 0) {
            // Force destroy regardless of ref count?
            // Usually we should use release().
            // But let's keep destroy internal or for explicit cleanup.
        }
        this.gpuBuffer.destroy();
        this.grad?.release(); // Recursively release gradient
    }
}

