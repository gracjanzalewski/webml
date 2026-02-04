import { Layer } from '../layers/layer';
import { Tensor } from '../tensor';
import { runRelu } from '../ops/relu';
import { runReluBackward } from '../ops/relu_backward';
import { runSoftmax } from '../ops/softmax';

/**
 * ReLU activation layer with backward pass support.
 */
export class ReLU extends Layer {
    private lastInput?: Tensor;

    async forward(input: Tensor): Promise<Tensor> {
        this.lastInput?.release();
        this.lastInput = input.retain();
        return runRelu(input);
    }

    async backward(dY: Tensor): Promise<Tensor> {
        if (!this.lastInput) {
            throw new Error('Must call forward() before backward()');
        }
        const grad = await runReluBackward(dY, this.lastInput);
        this.lastInput.release();
        this.lastInput = undefined;
        return grad;
    }

    parameters(): Tensor[] {
        return [];
    }

    destroy(): void {
        this.lastInput?.release();
    }
}

/**
 * Softmax activation layer.
 * Note: backward() for softmax is typically combined with CrossEntropyLoss.
 */
export class Softmax extends Layer {
    async forward(input: Tensor): Promise<Tensor> {
        return runSoftmax(input);
    }

    /**
     * For softmax + cross-entropy, the gradient is computed in the loss.
     * This is a passthrough for the combined gradient.
     */
    async backward(dY: Tensor): Promise<Tensor> {
        // Combined softmax + CE gradient already computed in CrossEntropyLoss
        return dY;
    }

    parameters(): Tensor[] {
        return [];
    }

    destroy(): void {
        // No parameters to destroy
    }
}

/**
 * Sigmoid activation layer.
 */
export class Sigmoid extends Layer {
    async forward(_input: Tensor): Promise<Tensor> {
        throw new Error('Sigmoid not yet implemented');
    }

    async backward(_dY: Tensor): Promise<Tensor> {
        throw new Error('Sigmoid backward not yet implemented');
    }

    parameters(): Tensor[] {
        return [];
    }

    destroy(): void {
        // No parameters to destroy
    }
}

