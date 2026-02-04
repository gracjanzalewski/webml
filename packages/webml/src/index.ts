/**
 * WebML - A WebGPU-accelerated ML framework.
 * 
 * @example
 * import { Tensor, nn, SGD } from './lib';
 * 
 * const model = new nn.Sequential(
 *   await nn.Linear(2, 4),
 *   new nn.ReLU(),
 *   await nn.Linear(4, 2),
 *   new nn.Softmax()
 * );
 */

// Core
export { backend } from './backend';
export { Tensor } from './tensor';
export type { Shape } from './types';

// Neural network module
export * from './nn';

// Optimizers
export { SGD } from './optim';

// Operations (for advanced usage)
export * as ops from './ops';

// High-level Model API
export { Model, type ModelConfig, type ProfileData } from './model';

// Benchmarking
export { runBenchmarkComparison, benchmarkMatMul } from './benchmark';
