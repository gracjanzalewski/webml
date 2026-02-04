/**
 * Neural Network module.
 * 
 * Provides PyTorch-style factory functions and layer classes.
 * 
 * @example
 * import { nn } from './lib/nn';
 * 
 * const model = new nn.Sequential(
 *     await nn.Linear(2, 4),
 *     new nn.ReLU(),
 *     await nn.Linear(4, 2),
 *     new nn.Softmax()
 * );
 */

// Layer classes
export { Linear, createLinear } from './linear';
export { ReLU, Softmax, Sigmoid } from './activations';
export { Sequential } from './sequential';
export type { ProfileData } from './sequential';
export { MSELoss, CrossEntropyLoss } from './loss';

// Initialization utilities
export * as init from './init';

// Convenience namespace for PyTorch-like usage
import { createLinear, Linear as LinearClass } from './linear';
import { ReLU as ReLUClass, Softmax as SoftmaxClass, Sigmoid as SigmoidClass } from './activations';
import { Sequential as SequentialClass } from './sequential';

export const nn = {
    Linear: createLinear,
    LinearClass,
    ReLU: ReLUClass,
    Softmax: SoftmaxClass,
    Sigmoid: SigmoidClass,
    Sequential: SequentialClass
};
