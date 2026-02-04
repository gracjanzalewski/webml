import { backend } from '../backend';
import { Tensor } from '../tensor';

/**
 * Mean Squared Error (MSE) Loss.
 * Loss = mean((prediction - target)^2)
 * 
 * @example
 * const loss = new MSELoss();
 * const lossValue = await loss.forward(prediction, target);
 * const grad = await loss.backward();
 */
export class MSELoss {
    private lastDiff?: Tensor;
    private n: number = 0;

    /**
     * Compute MSE loss.
     * Returns a single-element tensor with the loss value.
     */
    async forward(prediction: Tensor, target: Tensor): Promise<Tensor> {
        this.n = prediction.shape.reduce((a, b) => a * b, 1);
        const device = backend.getDevice();

        // Compute (prediction - target)^2
        const diffTensor = await Tensor.zeros(prediction.shape);
        // ... (rest of shader logic)

        // (We don't need to store lastPrediction/lastTarget for backward in MSE if we store diff)
        // this.lastPrediction = prediction; 
        // this.lastTarget = target;

        // ... (dispatch logic)

        this.lastDiff?.release();
        this.lastDiff = diffTensor;

        const shader = `
            @group(0) @binding(0) var<storage, read> pred : array<f32>;
            @group(0) @binding(1) var<storage, read> target : array<f32>;
            @group(0) @binding(2) var<storage, read_write> diff : array<f32>;

            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
                let idx = global_id.x;
                if (idx >= arrayLength(&pred)) { return; }
                let d = pred[idx] - target[idx];
                diff[idx] = d;
            }
        `;

        const pipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
        });

        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: prediction.gpuBuffer } },
                { binding: 1, resource: { buffer: target.gpuBuffer } },
                { binding: 2, resource: { buffer: diffTensor.gpuBuffer } },
            ]
        });

        const commandEncoder = device.createCommandEncoder();
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(this.n / 256));
        pass.end();
        device.queue.submit([commandEncoder.finish()]);

        this.lastDiff = diffTensor;

        // Read diff and compute mean squared
        const diffData = await diffTensor.read();
        let sumSq = 0;
        for (let i = 0; i < diffData.length; i++) {
            sumSq += diffData[i] * diffData[i];
        }
        const mse = sumSq / this.n;

        return Tensor.create([mse], [1]);
    }

    /**
     * Compute gradient dL/dPrediction = 2 * (prediction - target) / n.
     */
    async backward(): Promise<Tensor> {
        if (!this.lastDiff) {
            throw new Error('Must call forward() before backward()');
        }

        const device = backend.getDevice();
        const gradTensor = await Tensor.zeros(this.lastDiff.shape);
        const scale = 2.0 / this.n;

        const scaleBuffer = device.createBuffer({
            size: 4,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true
        });
        new Float32Array(scaleBuffer.getMappedRange()).set([scale]);
        scaleBuffer.unmap();

        const shader = `
            @group(0) @binding(0) var<storage, read> diff : array<f32>;
            @group(0) @binding(1) var<storage, read_write> grad : array<f32>;
            @group(0) @binding(2) var<uniform> scale : f32;

            @compute @workgroup_size(256)
            fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
                let idx = global_id.x;
                if (idx >= arrayLength(&diff)) { return; }
                grad[idx] = diff[idx] * scale;
            }
        `;

        const pipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'main' }
        });

        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.lastDiff.gpuBuffer } },
                { binding: 1, resource: { buffer: gradTensor.gpuBuffer } },
                { binding: 2, resource: { buffer: scaleBuffer } },
            ]
        });

        const commandEncoder = device.createCommandEncoder();
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(this.n / 256));
        pass.end();
        device.queue.submit([commandEncoder.finish()]);

        return gradTensor;
    }

    destroy(): void {
        this.lastDiff?.release();
    }
}

/**
 * Cross Entropy Loss (for classification).
 * Loss = -sum(target * log(prediction)) / batchSize
 * 
 * Assumes prediction is already softmax output (probabilities).
 */
export class CrossEntropyLoss {
    private lastPrediction?: Tensor;
    private lastTarget?: Tensor;
    private batchSize: number = 0;
    private numClasses: number = 0;

    /**
     * Compute cross entropy loss.
     * @param prediction - Softmax probabilities [batchSize, numClasses]
     * @param target - One-hot encoded targets [batchSize, numClasses]
     */
    async forward(prediction: Tensor, target: Tensor): Promise<Tensor> {
        this.lastPrediction?.release();
        this.lastPrediction = prediction.retain();
        this.lastTarget?.release();
        this.lastTarget = target.retain();
        this.batchSize = prediction.shape[0];
        this.numClasses = prediction.shape[1];

        // Read data and compute on CPU for simplicity
        const predData = await prediction.read();
        const targetData = await target.read();

        let loss = 0;
        const eps = 1e-7; // Numerical stability
        for (let i = 0; i < predData.length; i++) {
            if (targetData[i] > 0) {
                loss -= targetData[i] * Math.log(predData[i] + eps);
            }
        }
        loss /= this.batchSize;

        return Tensor.create([loss], [1]);
    }

    /**
     * Compute gradient dL/dPrediction = (prediction - target) / batchSize.
     * This is the gradient for softmax + cross-entropy combined.
     */
    async backward(): Promise<Tensor> {
        if (!this.lastPrediction || !this.lastTarget) {
            throw new Error('Must call forward() before backward()');
        }

        const predData = await this.lastPrediction.read();
        const targetData = await this.lastTarget.read();

        const gradData = new Float32Array(predData.length);
        for (let i = 0; i < predData.length; i++) {
            gradData[i] = (predData[i] - targetData[i]) / this.batchSize;
        }

        const grad = await Tensor.create(Array.from(gradData), this.lastPrediction.shape);

        // Release retained tensors
        this.lastPrediction.release();
        this.lastPrediction = undefined;
        this.lastTarget.release();
        this.lastTarget = undefined;

        return grad;
    }
}
