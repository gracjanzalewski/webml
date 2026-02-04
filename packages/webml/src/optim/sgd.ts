import { backend } from '../backend';
import { Tensor } from '../tensor';

/**
 * Stochastic Gradient Descent (SGD) optimizer.
 * 
 * @example
 * const optimizer = new SGD(model.parameters(), 0.01);
 * // After backward pass...
 * await optimizer.step();
 * optimizer.zeroGrad();
 */
export class SGD {
    private parameters: Tensor[];
    private lr: number;

    constructor(parameters: Tensor[], lr: number = 0.01) {
        this.parameters = parameters;
        this.lr = lr;

        // Mark all parameters as requiring gradients
        for (const param of this.parameters) {
            param.requiresGrad = true;
        }
    }

    /**
     * Update parameters using gradients: param = param - lr * grad
     */
    async step(): Promise<void> {
        const device = backend.getDevice();

        const shader = `
            @group(0) @binding(0) var<storage, read_write> param : array<f32>;
            @group(0) @binding(1) var<storage, read> grad : array<f32>;
            @group(0) @binding(2) var<uniform> lr : f32;

            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
                let idx = gid.x;
                if (idx >= arrayLength(&param)) { return; }
                param[idx] = param[idx] - lr * grad[idx];
            }
        `;

        const pipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
        });

        const lrBuffer = device.createBuffer({
            size: 4,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true
        });
        new Float32Array(lrBuffer.getMappedRange()).set([this.lr]);
        lrBuffer.unmap();

        for (const param of this.parameters) {
            if (!param.grad) {
                console.warn('Parameter has no gradient, skipping');
                continue;
            }

            const n = param.shape.reduce((a, b) => a * b, 1);

            const bindGroup = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: param.gpuBuffer } },
                    { binding: 1, resource: { buffer: param.grad.gpuBuffer } },
                    { binding: 2, resource: { buffer: lrBuffer } },
                ]
            });

            const commandEncoder = device.createCommandEncoder();
            const pass = commandEncoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.dispatchWorkgroups(Math.ceil(n / 256));
            pass.end();
            device.queue.submit([commandEncoder.finish()]);
        }
    }

    /**
     * Zero all parameter gradients.
     */
    zeroGrad(): void {
        for (const param of this.parameters) {
            param.zeroGrad();
        }
    }
}
