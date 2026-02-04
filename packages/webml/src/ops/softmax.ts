import { backend } from '../backend';
import { Tensor } from '../tensor';

export async function runSoftmax(A: Tensor): Promise<Tensor> {
    const device = backend.getDevice();
    const [rows, cols] = A.shape;
    const outputTensor = await Tensor.zeros(A.shape);

    // One workgroup per row.
    // Limit: Workgroup size max is usually 256. 
    // If cols > 256 this naive shader fails or needs loops.
    // For "tiny models" (e.g. MNIST 10 classes), 256 is plenty.

    // Uniforms: rows, cols
    const uniformData = new Uint32Array([rows, cols, 0, 0]);
    const uniformBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
    });
    new Uint32Array(uniformBuffer.getMappedRange()).set(uniformData);
    uniformBuffer.unmap();

    const shader = `
    struct Uniforms {
      rows : u32,
      cols : u32,
    };

    @group(0) @binding(0) var<storage, read> Input : array<f32>;
    @group(0) @binding(1) var<storage, read_write> Output : array<f32>;
    @group(0) @binding(2) var<uniform> uniforms : Uniforms;

    // Use a workgroup size that covers reasonable class counts.
    // We'll trust the loop if it's larger, but for parallel reduction we might want shared memory.
    // For MVP absolute simplicity: Standard sequential Softmax per thread? No, slow.
    // Parallel Softmax in one workgroup using workgroupBarrier.

    var<workgroup> s_max_val : f32;
    var<workgroup> s_sum_exp : f32;

    @compute @workgroup_size(256)
    fn main(
      @builtin(global_invocation_id) global_id : vec3<u32>,
      @builtin(local_invocation_id) local_id : vec3<u32>,
      @builtin(workgroup_id) workgroup_id : vec3<u32>
    ) {
      let row = workgroup_id.x;
      let col = local_id.x; // Assumes cols <= 256
      
      if (row >= uniforms.rows) { return; }

      let index = row * uniforms.cols + col;
      
      // 1. Find Max (atomic max not floats... manual reduction or just single thread?)
      // Simplest robust way for tiny cols (<256):
      // Thread 0 iterates to find max. (Not parallel, but fine for MVP N=10)
      
      if (col == 0u) {
          var max_val = -1.0e20; // Min float safe approx
          for (var i = 0u; i < uniforms.cols; i = i + 1u) {
              let val = Input[row * uniforms.cols + i];
              if (val > max_val) { max_val = val; }
          }
          s_max_val = max_val;
      }
      workgroupBarrier();

      // 2. Exponentiate and Sum
      if (col == 0u) {
          var sum = 0.0;
          for (var i = 0u; i < uniforms.cols; i = i + 1u) {
             sum = sum + exp(Input[row * uniforms.cols + i] - s_max_val);
          }
          s_sum_exp = sum;
      }
      workgroupBarrier();

      // 3. Normalize
      if (col < uniforms.cols) {
          Output[index] = exp(Input[index] - s_max_val) / s_sum_exp;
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
            { binding: 1, resource: { buffer: outputTensor.gpuBuffer } },
            { binding: 2, resource: { buffer: uniformBuffer } },
        ],
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindGroup);

    // Dispatch one workgroup per row
    passEncoder.dispatchWorkgroups(rows);

    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);

    return outputTensor;
}
