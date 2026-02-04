import { backend } from '../backend';
import { Tensor } from '../tensor';

export async function runRelu(A: Tensor): Promise<Tensor> {
  const device = backend.getDevice();
  const totalElements = A.shape.reduce((a, b) => a * b, 1);
  const outputTensor = await Tensor.zeros(A.shape);

  // Check for vectorization (vec4)
  const canVectorize = totalElements % 4 === 0;

  // Uniform: size
  const uniformData = new Uint32Array([totalElements, 0, 0, 0]);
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
        };

        @group(0) @binding(0) var<storage, read> A : array<vec4<f32>>;
        @group(0) @binding(1) var<storage, read_write> Out : array<vec4<f32>>;
        @group(0) @binding(2) var<uniform> uniforms : Uniforms;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
          let idx = global_id.x;
          if (idx >= uniforms.size / 4u) {
            return;
          }
          Out[idx] = max(vec4<f32>(0.0), A[idx]);
        }
      `;
  } else {
    shader = `
        struct Uniforms {
          size : u32,
        };

        @group(0) @binding(0) var<storage, read> A : array<f32>;
        @group(0) @binding(1) var<storage, read_write> Out : array<f32>;
        @group(0) @binding(2) var<uniform> uniforms : Uniforms;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
          let idx = global_id.x;
          if (idx >= uniforms.size) {
            return;
          }
          Out[idx] = max(0.0, A[idx]);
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
      { binding: 1, resource: { buffer: outputTensor.gpuBuffer } },
      { binding: 2, resource: { buffer: uniformBuffer } },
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
