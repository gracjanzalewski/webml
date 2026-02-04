import { Tensor } from '../tensor';

/**
 * Xavier/Glorot uniform initialization.
 * Suitable for layers with sigmoid or tanh activations.
 */
export async function xavier(shape: number[]): Promise<Tensor> {
    const [fanIn, fanOut] = shape.length === 2 ? [shape[0], shape[1]] : [shape[0], 1];
    const limit = Math.sqrt(6 / (fanIn + fanOut));
    const data = new Array(shape.reduce((a, b) => a * b, 1))
        .fill(0)
        .map(() => (Math.random() * 2 - 1) * limit);
    return Tensor.create(data, shape);
}

/**
 * Kaiming/He uniform initialization.
 * Suitable for layers with ReLU activations.
 */
export async function kaiming(shape: number[]): Promise<Tensor> {
    const fanIn = shape[0];
    const limit = Math.sqrt(6 / fanIn);
    const data = new Array(shape.reduce((a, b) => a * b, 1))
        .fill(0)
        .map(() => (Math.random() * 2 - 1) * limit);
    return Tensor.create(data, shape);
}

/**
 * Initialize with zeros.
 */
export async function zeros(shape: number[]): Promise<Tensor> {
    return Tensor.zeros(shape);
}

/**
 * Initialize with a constant value.
 */
export async function constant(shape: number[], value: number): Promise<Tensor> {
    const data = new Array(shape.reduce((a, b) => a * b, 1)).fill(value);
    return Tensor.create(data, shape);
}
