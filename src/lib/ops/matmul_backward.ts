import { backend } from '../backend';
import { Tensor } from '../tensor';

/**
 * Backward pass for Matrix Multiplication.
 * Given: Y = X @ W
 * Compute: dL/dX = dL/dY @ W^T
 *          dL/dW = X^T @ dL/dY
 * 
 * @param dY - Upstream gradient [M, N]
 * @param X - Input from forward pass [M, K]
 * @param W - Weights [K, N]
 * @returns { dX, dW } - Gradients for input and weights
 */
export async function runMatMulBackward(
    dY: Tensor,
    X: Tensor,
    W: Tensor
): Promise<{ dX: Tensor; dW: Tensor }> {
    // dX = dY @ W^T  [M, N] @ [N, K] = [M, K]
    const dX = await matmulTransposeRight(dY, W);

    // dW = X^T @ dY  [K, M] @ [M, N] = [K, N]
    const dW = await matmulTransposeLeft(X, dY);

    return { dX, dW };
}

/**
 * Compute A @ B^T
 */
async function matmulTransposeRight(A: Tensor, B: Tensor): Promise<Tensor> {
    const device = backend.getDevice();
    const [M, N] = A.shape;
    const [K, N2] = B.shape; // B is [K, N], we want B^T which is [N, K]

    if (N !== N2) {
        throw new Error(`Shape mismatch: A[${A.shape}] @ B^T[${B.shape}]`);
    }

    const output = await Tensor.zeros([M, K]);

    const uniformData = new Uint32Array([M, K, N, 0]);
    const uniformBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    const shader = `
        struct Uniforms { M: u32, K: u32, N: u32 };
        @group(0) @binding(0) var<storage, read> A : array<f32>;
        @group(0) @binding(1) var<storage, read> B : array<f32>;
        @group(0) @binding(2) var<storage, read_write> C : array<f32>;
        @group(0) @binding(3) var<uniform> u : Uniforms;

        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
            let row = gid.y;
            let col = gid.x;
            if (row >= u.M || col >= u.K) { return; }

            var sum = 0.0;
            for (var n = 0u; n < u.N; n = n + 1u) {
                // A[row, n] * B^T[n, col] = A[row, n] * B[col, n]
                sum = sum + A[row * u.N + n] * B[col * u.N + n];
            }
            C[row * u.K + col] = sum;
        }
    `;

    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
    });

    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: A.gpuBuffer } },
            { binding: 1, resource: { buffer: B.gpuBuffer } },
            { binding: 2, resource: { buffer: output.gpuBuffer } },
            { binding: 3, resource: { buffer: uniformBuffer } },
        ]
    });

    const commandEncoder = device.createCommandEncoder();
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(K / 8), Math.ceil(M / 8));
    pass.end();
    device.queue.submit([commandEncoder.finish()]);

    return output;
}

/**
 * Compute A^T @ B
 */
async function matmulTransposeLeft(A: Tensor, B: Tensor): Promise<Tensor> {
    const device = backend.getDevice();
    const [M, K] = A.shape; // A is [M, K], we want A^T which is [K, M]
    const [M2, N] = B.shape;

    if (M !== M2) {
        throw new Error(`Shape mismatch: A^T[${A.shape}] @ B[${B.shape}]`);
    }

    const output = await Tensor.zeros([K, N]);

    const uniformData = new Uint32Array([K, N, M, 0]);
    const uniformBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    const shader = `
        struct Uniforms { K: u32, N: u32, M: u32 };
        @group(0) @binding(0) var<storage, read> A : array<f32>;
        @group(0) @binding(1) var<storage, read> B : array<f32>;
        @group(0) @binding(2) var<storage, read_write> C : array<f32>;
        @group(0) @binding(3) var<uniform> u : Uniforms;

        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
            let row = gid.y; // row in output = row in A^T = col in A
            let col = gid.x; // col in output = col in B
            if (row >= u.K || col >= u.N) { return; }

            var sum = 0.0;
            for (var m = 0u; m < u.M; m = m + 1u) {
                // A^T[row, m] * B[m, col] = A[m, row] * B[m, col]
                sum = sum + A[m * u.K + row] * B[m * u.N + col];
            }
            C[row * u.N + col] = sum;
        }
    `;

    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
    });

    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: A.gpuBuffer } },
            { binding: 1, resource: { buffer: B.gpuBuffer } },
            { binding: 2, resource: { buffer: output.gpuBuffer } },
            { binding: 3, resource: { buffer: uniformBuffer } },
        ]
    });

    const commandEncoder = device.createCommandEncoder();
    const pass = commandEncoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(K / 8));
    pass.end();
    device.queue.submit([commandEncoder.finish()]);

    return output;
}
