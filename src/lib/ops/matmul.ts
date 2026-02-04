import { backend } from '../backend';
import { Tensor } from '../tensor';

export async function runMatMul(A: Tensor, B: Tensor): Promise<Tensor> {
    const device = backend.getDevice();

    const [M, K] = A.shape;
    const [K2, N] = B.shape;

    if (K !== K2) {
        throw new Error(`MatMul shape mismatch: A=${A.shape}, B=${B.shape}. Dimension K must match.`);
    }

    const outputShape = [M, N];
    const outputTensor = await Tensor.zeros(outputShape);

    // Buffer for uniforms: M, N, K (3 * 4 bytes)
    const uniformBufferSize = 4 * 4; // vec4 (std140 alignment often requires 16 bytes minimal or padding)
    const uniformData = new Uint32Array([M, N, K, 0]);

    const uniformBuffer = device.createBuffer({
        size: uniformBufferSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    const shader = `
    struct Uniforms {
      M : u32,
      N : u32,
      K : u32,
    };

    @group(0) @binding(0) var<storage, read> A : array<f32>;
    @group(0) @binding(1) var<storage, read> B : array<f32>;
    @group(0) @binding(2) var<storage, read_write> C : array<f32>;
    @group(0) @binding(3) var<uniform> uniforms : Uniforms;

    @compute @workgroup_size(8, 8)
    fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
      let row = global_id.y;
      let col = global_id.x;

      if (row >= uniforms.M || col >= uniforms.N) {
        return;
      }

      var sum = 0.0;
      for (var k = 0u; k < uniforms.K; k = k + 1u) {
        let indexA = row * uniforms.K + k;
        let indexB = k * uniforms.N + col;
        sum = sum + A[indexA] * B[indexB];
      }

      let indexC = row * uniforms.N + col;
      C[indexC] = sum;
    }
  `;

    // Pipeline setup
    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: {
            module: device.createShaderModule({ code: shader }),
            entryPoint: 'main',
        },
    });

    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: A.gpuBuffer } },
            { binding: 1, resource: { buffer: B.gpuBuffer } },
            { binding: 2, resource: { buffer: outputTensor.gpuBuffer } },
            { binding: 3, resource: { buffer: uniformBuffer } },
        ],
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindGroup);

    // Workgroup calculations
    const workgroupCountX = Math.ceil(N / 8);
    const workgroupCountY = Math.ceil(M / 8);
    passEncoder.dispatchWorkgroups(workgroupCountX, workgroupCountY);

    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);

    // Cleanup uniform buffer immediately as it's not needed after submission
    // Actually, we should probably wait or let GC handle it, but for safety in simple loop:
    // device.queue.onSubmittedWorkDone().then(() => uniformBuffer.destroy());
    // For now, let's just keep it simple.

    return outputTensor;
}

const TILE_SIZE = 16;

/**
 * Optimized Matrix Multiplication using Tiling and Shared Memory.
 * Each workgroup loads tiles of A and B into fast workgroup memory,
 * reducing global memory access by a factor of TILE_SIZE.
 */
export async function runMatMulTiled(A: Tensor, B: Tensor): Promise<Tensor> {
    const device = backend.getDevice();

    const [M, K] = A.shape;
    const [K2, N] = B.shape;

    if (K !== K2) {
        throw new Error(`MatMul shape mismatch: A=${A.shape}, B=${B.shape}. Dimension K must match.`);
    }

    const outputShape = [M, N];
    const outputTensor = await Tensor.zeros(outputShape);

    const uniformBufferSize = 4 * 4;
    const uniformData = new Uint32Array([M, N, K, 0]);

    const uniformBuffer = device.createBuffer({
        size: uniformBufferSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    const shader = `
    const TILE_SIZE: u32 = ${TILE_SIZE}u;

    struct Uniforms {
      M : u32,
      N : u32,
      K : u32,
    };

    @group(0) @binding(0) var<storage, read> A : array<f32>;
    @group(0) @binding(1) var<storage, read> B : array<f32>;
    @group(0) @binding(2) var<storage, read_write> C : array<f32>;
    @group(0) @binding(3) var<uniform> uniforms : Uniforms;

    var<workgroup> aTile : array<f32, ${TILE_SIZE * TILE_SIZE}>;
    var<workgroup> bTile : array<f32, ${TILE_SIZE * TILE_SIZE}>;

    @compute @workgroup_size(${TILE_SIZE}, ${TILE_SIZE})
    fn main(
        @builtin(global_invocation_id) global_id : vec3<u32>,
        @builtin(local_invocation_id) local_id : vec3<u32>,
        @builtin(workgroup_id) workgroup_id : vec3<u32>
    ) {
        let row = global_id.y;
        let col = global_id.x;
        let localRow = local_id.y;
        let localCol = local_id.x;

        var sum = 0.0;

        let numTiles = (uniforms.K + TILE_SIZE - 1u) / TILE_SIZE;

        for (var t = 0u; t < numTiles; t = t + 1u) {
            // Load tile of A into shared memory
            let aRow = row;
            let aCol = t * TILE_SIZE + localCol;
            if (aRow < uniforms.M && aCol < uniforms.K) {
                aTile[localRow * TILE_SIZE + localCol] = A[aRow * uniforms.K + aCol];
            } else {
                aTile[localRow * TILE_SIZE + localCol] = 0.0;
            }

            // Load tile of B into shared memory
            let bRow = t * TILE_SIZE + localRow;
            let bCol = col;
            if (bRow < uniforms.K && bCol < uniforms.N) {
                bTile[localRow * TILE_SIZE + localCol] = B[bRow * uniforms.N + bCol];
            } else {
                bTile[localRow * TILE_SIZE + localCol] = 0.0;
            }

            // Synchronize to ensure the tiles are loaded
            workgroupBarrier();

            // Compute partial dot product
            for (var k = 0u; k < TILE_SIZE; k = k + 1u) {
                sum = sum + aTile[localRow * TILE_SIZE + k] * bTile[k * TILE_SIZE + localCol];
            }

            // Synchronize before loading next tile
            workgroupBarrier();
        }

        // Write result
        if (row < uniforms.M && col < uniforms.N) {
            C[row * uniforms.N + col] = sum;
        }
    }
    `;

    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: {
            module: device.createShaderModule({ code: shader }),
            entryPoint: 'main',
        },
    });

    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: A.gpuBuffer } },
            { binding: 1, resource: { buffer: B.gpuBuffer } },
            { binding: 2, resource: { buffer: outputTensor.gpuBuffer } },
            { binding: 3, resource: { buffer: uniformBuffer } },
        ],
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindGroup);

    const workgroupCountX = Math.ceil(N / TILE_SIZE);
    const workgroupCountY = Math.ceil(M / TILE_SIZE);
    passEncoder.dispatchWorkgroups(workgroupCountX, workgroupCountY);

    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);

    return outputTensor;
}

