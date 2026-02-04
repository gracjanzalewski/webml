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

    // CheckVectorization
    const canVectorize = (M % 4 === 0) && (N % 4 === 0) && (K % 4 === 0);

    const uniformBufferSize = 4 * 4;
    const uniformData = new Uint32Array([M, N, K, 0]);

    const uniformBuffer = device.createBuffer({
        size: uniformBufferSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    let shader = '';

    if (canVectorize) {
        // Vectorized Shader (loads 4 floats at a time)
        shader = `
        const TILE_SIZE: u32 = ${TILE_SIZE}u; // 16

        struct Uniforms {
          M : u32,
          N : u32,
          K : u32,
        };

        // Inputs binding as vec4 arrays
        @group(0) @binding(0) var<storage, read> A : array<vec4<f32>>;
        @group(0) @binding(1) var<storage, read> B : array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read_write> C : array<f32>; // Output C treated as f32 for now in compute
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
            
            // Linear thread index in workgroup (0..255)
            let tid = localRow * TILE_SIZE + localCol;

            var sum = 0.0;

            let numTiles = (uniforms.K + TILE_SIZE - 1u) / TILE_SIZE;

            for (var t = 0u; t < numTiles; t = t + 1u) {
                // Vectorized Load: 256 threads coop to load 256 floats.
                // Each vec4 is 4 floats. We need to load 64 vec4s for A and 64 vec4s for B.
                // Threads 0..63 load A. Threads 64..127 load B?
                // Or threads 0..63 load both? Let's use threads 0..63 to load A's 64 vectors, and 64..127 to load B's?
                // A Tile size: 16x16 = 256 floats = 64 vec4s.
                
                // Load A Tile
                if (tid < 64u) {
                    let vecIdx = tid; // 0..63
                    // Map vecIdx back to row/col in tile
                    // A is row-major. Tile is 16 wide.
                    // vec4 is 4 floats.
                    // Row in tile = vecIdx / (16/4) = vecIdx / 4
                    // Col in tile (vec4 aligned) = vecIdx % 4
                    
                    let rt = vecIdx / 4u;
                    let ct = vecIdx % 4u; // col index of vec4
                    
                    // Global A indices
                    let globalRowA = workgroup_id.y * TILE_SIZE + rt;
                    let globalColA_vec = t * (TILE_SIZE / 4u) + ct; // vec4 index
                    
                    // Boundary check (A is padded/aligned to 4, assuming valid)
                    // We assume valid input since we checked K%4==0
                    
                    // A index in vec4 array
                    // A width is K. K floats = K/4 vec4s.
                    let aIndex = globalRowA * (uniforms.K / 4u) + globalColA_vec;
                    
                    let val = A[aIndex];
                    
                    // Unpack to shared memory (f32)
                    // shared memory index
                    let smBase = rt * TILE_SIZE + ct * 4u;
                    aTile[smBase] = val.x;
                    aTile[smBase + 1u] = val.y;
                    aTile[smBase + 2u] = val.z;
                    aTile[smBase + 3u] = val.w;
                }
                
                // Load B Tile
                // Use threads 64..127? Or just reuse threads 0..63? 
                // Let's reuse 0..63 to keep register pressure low if compiler is smart, or just use next 64 threads.
                // Using 0..63 causes serialize? No, SIMD execution.
                // Let's use 64..127 for B to increase parallelism if hardware supports it?
                // Only 64 threads active for load A.
                
                if (tid >= 64u && tid < 128u) {
                    let vecIdx = tid - 64u;
                    let rt = vecIdx / 4u;
                    let ct = vecIdx % 4u;
                    
                    let globalRowB = t * TILE_SIZE + rt;
                    let globalColB_vec = workgroup_id.x * (TILE_SIZE / 4u) + ct;
                    
                    let bIndex = globalRowB * (uniforms.N / 4u) + globalColB_vec;
                    let val = B[bIndex];
                    
                    let smBase = rt * TILE_SIZE + ct * 4u;
                    bTile[smBase] = val.x;
                    bTile[smBase + 1u] = val.y;
                    bTile[smBase + 2u] = val.z;
                    bTile[smBase + 3u] = val.w;
                }

                workgroupBarrier();

                // Compute (standard f32 dot product)
                for (var k = 0u; k < TILE_SIZE; k = k + 1u) {
                    sum = sum + aTile[localRow * TILE_SIZE + k] * bTile[k * TILE_SIZE + localCol];
                }

                workgroupBarrier();
            }

            if (row < uniforms.M && col < uniforms.N) {
                C[row * uniforms.N + col] = sum;
            }
        }
       `;
    } else {
        // Fallback scalar shader (existing)
        shader = `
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
                let aRow = row;
                let aCol = t * TILE_SIZE + localCol;
                if (aRow < uniforms.M && aCol < uniforms.K) {
                    aTile[localRow * TILE_SIZE + localCol] = A[aRow * uniforms.K + aCol];
                } else {
                    aTile[localRow * TILE_SIZE + localCol] = 0.0;
                }

                let bRow = t * TILE_SIZE + localRow;
                let bCol = col;
                if (bRow < uniforms.K && bCol < uniforms.N) {
                    bTile[localRow * TILE_SIZE + localCol] = B[bRow * uniforms.N + bCol];
                } else {
                    bTile[localRow * TILE_SIZE + localCol] = 0.0;
                }

                workgroupBarrier();

                for (var k = 0u; k < TILE_SIZE; k = k + 1u) {
                    sum = sum + aTile[localRow * TILE_SIZE + k] * bTile[k * TILE_SIZE + localCol];
                }

                workgroupBarrier();
            }

            if (row < uniforms.M && col < uniforms.N) {
                C[row * uniforms.N + col] = sum;
            }
        }
        `;
    }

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

