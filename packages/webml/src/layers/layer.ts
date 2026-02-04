import { Tensor } from '../tensor';

export abstract class Layer {
    abstract forward(input: Tensor): Promise<Tensor>;
    abstract destroy(): void;

    /**
     * Get all trainable parameters for this layer.
     * Override in subclasses that have learnable weights.
     */
    parameters(): Tensor[] {
        return [];
    }
}

