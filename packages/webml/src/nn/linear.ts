import { Layer } from '../layers/layer';
import { Tensor } from '../tensor';
import { runMatMul, runMatMulTiled } from '../ops/matmul';
import { runAdd } from '../ops/add';
import { runMatMulBackward } from '../ops/matmul_backward';
import * as init from './init';

export interface LinearOptions {
    bias?: boolean;
    useTiled?: boolean;
    initFn?: (shape: number[]) => Promise<Tensor>;
}

/**
 * Linear (fully connected) layer with backward pass support.
 * Y = X @ W + b
 */
export class Linear extends Layer {
    weights: Tensor;
    bias: Tensor | null;
    useTiled: boolean;

    readonly inFeatures: number;
    readonly outFeatures: number;

    // Saved for backward pass
    private lastInput?: Tensor;

    constructor(
        inFeatures: number,
        outFeatures: number,
        weights: Tensor,
        bias: Tensor | null,
        useTiled: boolean = true
    ) {
        super();
        this.inFeatures = inFeatures;
        this.outFeatures = outFeatures;
        this.weights = weights;
        this.bias = bias;
        this.useTiled = useTiled;
    }

    async forward(input: Tensor): Promise<Tensor> {
        // Save input for backward pass (retain it)
        this.lastInput?.release();
        this.lastInput = input.retain();

        const matmulFn = this.useTiled ? runMatMulTiled : runMatMul;
        const z = await matmulFn(input, this.weights);

        if (this.bias) {
            const out = await runAdd(z, this.bias);
            z.release();
            return out;
        }

        return z;
    }

    /**
     * Backward pass: compute gradients and propagate upstream.
     * @param dY - Gradient from upstream layer
     * @returns dX - Gradient to pass to previous layer
     */
    async backward(dY: Tensor): Promise<Tensor> {
        if (!this.lastInput) {
            throw new Error('Must call forward() before backward()');
        }

        // Compute gradients for weights and input
        const { dX, dW } = await runMatMulBackward(dY, this.lastInput, this.weights);

        // Release input after use
        this.lastInput.release();
        this.lastInput = undefined;

        // Accumulate weight gradient
        await this.weights.accumulateGrad(dW);

        // Accumulate bias gradient (sum over batch dimension)
        if (this.bias) {
            const dYData = await dY.read();
            const batchSize = dY.shape[0];
            const numFeatures = dY.shape[1];

            const dB = new Float32Array(numFeatures);
            for (let i = 0; i < batchSize; i++) {
                for (let j = 0; j < numFeatures; j++) {
                    dB[j] += dYData[i * numFeatures + j];
                }
            }

            const dBiasTensor = await Tensor.create(Array.from(dB), [numFeatures]);
            await this.bias.accumulateGrad(dBiasTensor);
        }

        return dX;
    }

    parameters(): Tensor[] {
        return this.bias ? [this.weights, this.bias] : [this.weights];
    }

    destroy(): void {
        this.weights.release();
        this.bias?.release();
        this.lastInput?.release();
    }
}

/**
 * Factory function to create a Linear layer with auto-initialized weights.
 */
export async function createLinear(
    inFeatures: number,
    outFeatures: number,
    options: LinearOptions = {}
): Promise<Linear> {
    const {
        bias = true,
        useTiled = true,
        initFn = init.kaiming
    } = options;

    const weights = await initFn([inFeatures, outFeatures]);
    weights.requiresGrad = true;

    const biasT = bias ? await init.zeros([outFeatures]) : null;
    if (biasT) biasT.requiresGrad = true;

    return new Linear(inFeatures, outFeatures, weights, biasT, useTiled);
}

