import { backend } from '../backend';
import { Tensor } from '../tensor';

export async function runAdd(A: Tensor, B: Tensor): Promise<Tensor> {
  const device = backend.getDevice();
  const totalElements = A.shape.reduce((a, b) => a * b, 1);
  const outputTensor = await Tensor.zeros(A.shape);

  // Bias Logic: 
  // If B is 1D and matches the last dimension of A, we broadcast.
  // For now, let's implement strict element-wise addition first, 
  // and handle bias broadcasting (assuming rows) if useful.
  // The prompt asks for "Add/Bias".
  // Let's support:
  // 1. Exact shape match: Element-wise.
  // 2. B is 1D size N, A is MxN: Add B to every row of A.

  let isBroadcast = false;
  let N = 0;

  if (B.shape.length === 1 && A.shape.length === 2 && A.shape[1] === B.shape[0]) {
    isBroadcast = true;
    N = A.shape[1];
  } else if (JSON.stringify(A.shape) !== JSON.stringify(B.shape)) {
    throw new Error(`Add: Shapes incompatible for basic add or bias broadcast. A=${A.shape}, B=${B.shape}`);
  }

  // Check for vectorization (vec4)
  // Conditions:
  // 1. Not a broadcast (strict element-wise)
  // 2. Total elements divisible by 4
  const canVectorize = !isBroadcast && (totalElements % 4 === 0);

  // Uniforms: totalElements, isBroadcast (boolean passed as u32), N
  const uniformData = new Uint32Array([totalElements, isBroadcast ? 1 : 0, N, 0]);
  const uniformBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });
  new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
  uniformBuffer.unmap();

  let shader = '';

  if (canVectorize) {
    shader = `
        struct Uniforms {
          size : u32,
          isBroadcast : u32,
          broadcastDim : u32,
        };

        @group(0) @binding(0) var<storage, read> A : array<vec4<f32>>;
        @group(0) @binding(1) var<storage, read> B : array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read_write> Out : array<vec4<f32>>;
        @group(0) @binding(3) var<uniform> uniforms : Uniforms;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
          let idx = global_id.x;
          // size is in scalar elements, so vec size is size / 4
          if (idx >= uniforms.size / 4u) {
            return;
          }
          Out[idx] = A[idx] + B[idx];
        }
      `;
  } else {
    shader = `
        struct Uniforms {
          size : u32,
          isBroadcast : u32,
          broadcastDim : u32,
        };

        @group(0) @binding(0) var<storage, read> A : array<f32>;
        @group(0) @binding(1) var<storage, read> B : array<f32>;
        @group(0) @binding(2) var<storage, read_write> Out : array<f32>;
        @group(0) @binding(3) var<uniform> uniforms : Uniforms;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
          let idx = global_id.x;
          if (idx >= uniforms.size) {
            return;
          }

          var bVal : f32;
          if (uniforms.isBroadcast == 1u) {
            bVal = B[idx % uniforms.broadcastDim];
          } else {
            bVal = B[idx];
          }

          Out[idx] = A[idx] + bVal;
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

  let workgroupCount;
  if (canVectorize) {
    workgroupCount = Math.ceil((totalElements / 4) / 64);
  } else {
    workgroupCount = Math.ceil(totalElements / 64);
  }

  passEncoder.dispatchWorkgroups(workgroupCount);

  passEncoder.end();
  device.queue.submit([commandEncoder.finish()]);

  return outputTensor;
}
