import { Layer } from './layer';
import { Tensor } from '../tensor';
import { runMatMul, runMatMulTiled } from '../ops/matmul';
import { runAdd } from '../ops/add';

export class Dense extends Layer {
    weights: Tensor;
    bias?: Tensor;
    useTiled: boolean;

    constructor(weights: Tensor, bias?: Tensor, useTiled: boolean = true) {
        super();
        this.weights = weights;
        this.bias = bias;
        this.useTiled = useTiled;
    }

    async forward(input: Tensor): Promise<Tensor> {
        // Z = X @ W
        const matmulFn = this.useTiled ? runMatMulTiled : runMatMul;
        const z = await matmulFn(input, this.weights);

        if (this.bias) {
            // Out = Z + b
            const out = await runAdd(z, this.bias);
            z.destroy(); // Intermediate tensor cleanup
            return out;
        }

        return z;
    }

    destroy(): void {
        this.weights.destroy();
        this.bias?.destroy();
    }

    override parameters(): Tensor[] {
        return this.bias ? [this.weights, this.bias] : [this.weights];
    }
}

