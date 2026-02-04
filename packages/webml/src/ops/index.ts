/**
 * Export all compute operations for cleaner imports.
 * 
 * @example
 * import { runMatMul, runRelu, runSoftmax } from './lib/ops';
 */

// Forward operations
export { runMatMul, runMatMulTiled } from './matmul';
export { runAdd } from './add';
export { runRelu } from './relu';
export { runSoftmax } from './softmax';

// Backward operations
export { runMatMulBackward } from './matmul_backward';
export { runReluBackward } from './relu_backward';
