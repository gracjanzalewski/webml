import { backend } from './backend';
import { Tensor } from './tensor';
import { runMatMul, runMatMulTiled } from './ops/matmul';

export interface BenchmarkResult {
    name: string;
    avgTime: number;
    iterations: number;
    shape: { M: number, K: number, N: number };
}

/**
 * Benchmark MatMul implementations.
 * Runs 'iterations' of MatMul on random data and returns average time.
 */
export async function benchmarkMatMul(
    M: number,
    K: number,
    N: number,
    iterations: number = 10,
    useTiled: boolean = false
): Promise<BenchmarkResult> {
    const device = backend.getDevice();

    // Create random input tensors
    const aData = new Array(M * K).fill(0).map(() => Math.random());
    const bData = new Array(K * N).fill(0).map(() => Math.random());

    const A = await Tensor.create(aData, [M, K]);
    const B = await Tensor.create(bData, [K, N]);

    const matmulFn = useTiled ? runMatMulTiled : runMatMul;
    const name = useTiled ? 'MatMul (Tiled + Vec4)' : 'MatMul (Naive)';

    // Warmup run
    const warmupResult = await matmulFn(A, B);
    await device.queue.onSubmittedWorkDone();
    warmupResult.destroy();

    // Timed runs
    const times: number[] = [];
    for (let i = 0; i < iterations; i++) {
        const start = performance.now();
        const result = await matmulFn(A, B);
        await device.queue.onSubmittedWorkDone();
        const end = performance.now();
        times.push(end - start);
        result.destroy();
    }

    A.destroy();
    B.destroy();

    const avgTime = times.reduce((a, b) => a + b, 0) / times.length;

    return {
        name,
        avgTime,
        iterations,
        shape: { M, K, N }
    };
}

/**
 * Run a quick comparison benchmark.
 */
export async function runBenchmarkComparison(M: number, K: number, N: number): Promise<string> {
    const naive = await benchmarkMatMul(M, K, N, 10, false);
    const tiled = await benchmarkMatMul(M, K, N, 10, true);

    const speedup = naive.avgTime / tiled.avgTime;

    return `
=== MatMul Benchmark (${M}x${K} * ${K}x${N}) ===
Naive:  ${naive.avgTime.toFixed(2)}ms avg
Tiled:  ${tiled.avgTime.toFixed(2)}ms avg
Speedup: ${speedup.toFixed(2)}x
`.trim();
}
