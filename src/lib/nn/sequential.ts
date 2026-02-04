import { Layer } from '../layers/layer';
import { Tensor } from '../tensor';
import { backend } from '../backend';

export interface ProfileData {
    [layerIndex: number]: {
        type: string;
        duration: number;
    };
    total: number;
}

/**
 * Sequential container for layers.
 * Passes input through each layer in order.
 * 
 * @example
 * const model = new Sequential(
 *     await nn.Linear(2, 4),
 *     nn.ReLU(),
 *     await nn.Linear(4, 2),
 *     nn.Softmax()
 * );
 * const output = await model.forward(input);
 */
export class Sequential extends Layer {
    layers: Layer[];
    lastProfile?: ProfileData;

    constructor(...layers: Layer[]) {
        super();
        this.layers = layers;
    }

    /**
     * Add a layer to the sequence.
     */
    add(layer: Layer): void {
        this.layers.push(layer);
    }

    /**
     * Forward pass through all layers.
     */
    async forward(input: Tensor, options: { profile?: boolean } = {}): Promise<Tensor> {
        if (options.profile) {
            await backend.getDevice().queue.onSubmittedWorkDone();
        }

        let nextInput = input;
        let isIntermediate = false;

        const profile: ProfileData = { total: 0 };
        const startTotal = performance.now();

        for (let i = 0; i < this.layers.length; i++) {
            const layer = this.layers[i];

            const startLayer = performance.now();
            const output = await layer.forward(nextInput);

            if (options.profile) {
                await backend.getDevice().queue.onSubmittedWorkDone();
                const endLayer = performance.now();
                profile[i] = {
                    type: layer.constructor.name,
                    duration: endLayer - startLayer
                };
            }

            if (isIntermediate) {
                nextInput.destroy();
            }

            nextInput = output;
            isIntermediate = true;
        }

        if (options.profile) {
            profile.total = performance.now() - startTotal;
            this.lastProfile = profile;
        }

        return nextInput;
    }

    /**
     * Backward pass through all layers in reverse order.
     * @param dOutput - Gradient from loss function
     */
    async backward(dOutput: Tensor): Promise<void> {
        let dY = dOutput;

        // Propagate gradients in reverse order
        for (let i = this.layers.length - 1; i >= 0; i--) {
            const layer = this.layers[i] as Layer & { backward?: (dY: Tensor) => Promise<Tensor> };

            if (layer.backward) {
                const dX = await layer.backward(dY);

                // Don't destroy the original dOutput
                if (dY !== dOutput) {
                    dY.destroy();
                }

                dY = dX;
            }
        }

        // Clean up final gradient if not the original
        if (dY !== dOutput) {
            dY.destroy();
        }
    }

    /**
     * Get all trainable parameters from all layers.
     */
    parameters(): Tensor[] {
        return this.layers.flatMap(layer => layer.parameters());
    }

    destroy(): void {
        for (const layer of this.layers) {
            layer.destroy();
        }
    }
}
