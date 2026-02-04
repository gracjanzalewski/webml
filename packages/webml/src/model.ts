import { Layer } from './layers/layer';
import { Tensor } from './tensor';
import { Dense } from './layers/dense';
import { Relu, Softmax } from './layers/activations';
import { backend } from './backend';

export type LayerConfig =
    | { type: 'dense', weights: number[], bias?: number[], shape: [number, number] } // shape: [rows, cols] of weights
    | { type: 'relu' }
    | { type: 'softmax' };

export interface ModelConfig {
    layers: LayerConfig[];
}

export interface ProfileData {
    [layerIndex: number]: {
        type: string;
        duration: number;
    };
    total: number;
}

export class Model {
    layers: Layer[];
    lastProfile?: ProfileData;

    constructor(layers: Layer[]) {
        this.layers = layers;
    }

    add(layer: Layer) {
        this.layers.push(layer);
    }

    async predict(input: Tensor, options: { profile?: boolean } = {}): Promise<Tensor> {
        // If profiling, we synchronize before starting to get a clean slate.
        if (options.profile) {
            await backend.getDevice().queue.onSubmittedWorkDone();
        }

        let nextInput = input;
        let isIntermediate = false; // Is 'nextInput' a temporary tensor we own?

        const profile: ProfileData = { total: 0 };
        const startTotal = performance.now();

        for (let i = 0; i < this.layers.length; i++) {
            const layer = this.layers[i];

            const startLayer = performance.now();
            const output = await layer.forward(nextInput);

            if (options.profile) {
                // Force GPU synchronization to measure this specific layer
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

    destroy() {
        for (const layer of this.layers) {
            layer.destroy();
        }
    }

    static async fromJSON(config: ModelConfig): Promise<Model> {
        const layers: Layer[] = [];

        for (const layerConf of config.layers) {
            if (layerConf.type === 'dense') {
                const w = await Tensor.create(layerConf.weights, layerConf.shape);
                let b: Tensor | undefined;
                if (layerConf.bias) {
                    // Bias size = shape[1] (cols of weights = output units)
                    b = await Tensor.create(layerConf.bias, [layerConf.shape[1]]);
                }
                layers.push(new Dense(w, b));
            } else if (layerConf.type === 'relu') {
                layers.push(new Relu());
            } else if (layerConf.type === 'softmax') {
                layers.push(new Softmax());
            } else {
                throw new Error(`Unknown layer type: ${(layerConf as any).type}`);
            }
        }

        return new Model(layers);
    }

    async toJSON(): Promise<ModelConfig> {
        const config: ModelConfig = { layers: [] };

        for (const layer of this.layers) {
            if (layer instanceof Dense) {
                const wData = await layer.weights.read();
                const lConf: LayerConfig = {
                    type: 'dense',
                    weights: Array.from(wData),
                    shape: [layer.weights.shape[0], layer.weights.shape[1]]
                };

                if (layer.bias) {
                    const bData = await layer.bias.read();
                    lConf.bias = Array.from(bData);
                }
                config.layers.push(lConf);
            } else if (layer instanceof Relu) {
                config.layers.push({ type: 'relu' });
            } else if (layer instanceof Softmax) {
                config.layers.push({ type: 'softmax' });
            }
        }

        return config;
    }
}
