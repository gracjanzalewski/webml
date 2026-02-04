import { backend } from '../backend';
import { Tensor } from '../tensor';

/**
 * Backward pass for ReLU.
 * dL/dX = dL/dY * (X > 0 ? 1 : 0)
 * 
 * @param dY - Upstream gradient
 * @param X - Input from forward pass
 * @returns dX - Gradient for input
 */
export async function runReluBackward(dY: Tensor, X: Tensor): Promise<Tensor> {
    const device = backend.getDevice();
    const n = dY.shape.reduce((a, b) => a * b, 1);

    const dX = await Tensor.zeros(dY.shape);

    const shader = `
        @group(0) @binding(0) var<storage, read> dY : array<f32>;
        @group(0) @binding(1) var<storage, read> X : array<f32>;
        @group(0) @binding(2) var<storage, read_write> dX : array<f32>;

        @compute @workgroup_size(256)
        fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
            let idx = gid.x;
            if (idx >= arrayLength(&dY)) { return; }
            
            // Gradient is passed through only where X > 0
            dX[idx] = select(0.0, dY[idx], X[idx] > 0.0);
        }
    `;

    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
    });

    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: dY.gpuBuffer } },
            { binding: 1, resource: { buffer: X.gpuBuffer } },
            { binding: 2, resource: { buffer: dX.gpuBuffer } },
        ]
    });

    const commandEncoder = device.createCommandEncoder();
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    device.queue.submit([commandEncoder.finish()]);

    return dX;
}
