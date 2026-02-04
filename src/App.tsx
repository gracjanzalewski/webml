import { useState } from 'react';
import { useWebGPU } from './lib/hooks/useWebGPU';
import { XorDemo } from './XorDemo';
import { TrainingDemo } from './TrainingDemo';
import { ErrorBoundary } from './components/ErrorBoundary';
import { runBenchmarkComparison } from './lib/benchmark';

function App() {
  const { isReady, error } = useWebGPU();
  const [benchmarkResult, setBenchmarkResult] = useState<string>('');
  const [isBenchmarking, setIsBenchmarking] = useState(false);

  const runBenchmark = async () => {
    setIsBenchmarking(true);
    setBenchmarkResult('Running benchmark...');
    try {
      const result = await runBenchmarkComparison(128, 128, 128);
      setBenchmarkResult(result);
    } catch (e: any) {
      setBenchmarkResult(`Benchmark Error: ${e.message}`);
    }
    setIsBenchmarking(false);
  };

  if (error) {
    return <div className="error">WebGPU Error: {error.message}</div>;
  }

  return (
    <ErrorBoundary>
      <div style={{ padding: 20, fontFamily: 'monospace' }}>
        <h1>The WebML Framework Demo</h1>

        <div style={{ marginBottom: 20 }}>
          <strong>Backend Status: </strong>
          {isReady ? <span style={{ color: 'green' }}>Ready</span> : <span>Initializing...</span>}
        </div>

        {isReady && (
          <>
            <div style={{ marginBottom: 20, padding: 10, border: '1px solid #ccc' }}>
              <h3>MatMul Benchmark (128x128 * 128x128)</h3>
              <button onClick={runBenchmark} disabled={isBenchmarking}>
                {isBenchmarking ? 'Running...' : 'Run Benchmark'}
              </button>
              {benchmarkResult && (
                <pre style={{ marginTop: 10, background: '#f5f5f5', padding: 10 }}>
                  {benchmarkResult}
                </pre>
              )}
            </div>

            <TrainingDemo />

            <XorDemo />
          </>
        )}
      </div>
    </ErrorBoundary>
  );
}

export default App;


