import { Layer } from './layer';
import { Tensor } from '../tensor';
import { runRelu } from '../ops/relu';
import { runSoftmax } from '../ops/softmax';

export class Relu extends Layer {
    async forward(input: Tensor): Promise<Tensor> {
        return runRelu(input);
    }
    destroy(): void { }
}

export class Softmax extends Layer {
    async forward(input: Tensor): Promise<Tensor> {
        return runSoftmax(input);
    }
    destroy(): void { }
}
