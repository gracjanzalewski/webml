import type { ProfileData } from '../lib/model';

export interface InspectorProps {
    input: number[] | null;
    output: number[] | null;
    inferenceTime?: number;
    profile?: ProfileData;
}

export function Inspector({ input, output, inferenceTime, profile }: InspectorProps) {
    if (!input || !output) {
        return (
            <div style={{ border: '1px solid #ddd', padding: 15, width: 250, background: '#f9f9f9' }}>
                <h3 style={{ margin: '0 0 10px 0' }}>Inspector</h3>
                <div style={{ color: '#888', fontStyle: 'italic' }}>
                    Click on the visualization to inspect a point.
                </div>
            </div>
        );
    }

    const predictedClass = output[1] > output[0] ? 1 : 0;
    const probability = output[predictedClass];

    return (
        <div style={{ border: '1px solid #ddd', padding: 15, width: 250, background: '#fff', fontSize: '0.9em' }}>
            <h3 style={{ margin: '0 0 10px 0', borderBottom: '1px solid #eee', paddingBottom: 5 }}>Inspector</h3>

            <div style={{ marginBottom: 15 }}>
                <strong>Input Coordinates:</strong>
                <div style={{ fontFamily: 'monospace', margin: '5px 0' }}>
                    X: {input[0].toFixed(3)}<br />
                    Y: {input[1].toFixed(3)}
                </div>
            </div>

            <div style={{ marginBottom: 15 }}>
                <strong>Prediction:</strong>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, margin: '5px 0' }}>
                    <div style={{
                        width: 20, height: 20,
                        background: predictedClass === 1 ? 'orange' : 'blue',
                        borderRadius: 3
                    }} />
                    <span>{predictedClass === 1 ? 'TRUE (Orange)' : 'FALSE (Blue)'}</span>
                </div>
                <div style={{ color: '#666' }}>
                    Confidence: {(probability * 100).toFixed(1)}%
                </div>
            </div>

            <div style={{ marginBottom: 15 }}>
                <strong>Raw Output (Softmax):</strong>
                <pre style={{ margin: '5px 0', background: '#f5f5f5', padding: 5, borderRadius: 3 }}>
                    [<br />
                    &nbsp;&nbsp;{output[0].toFixed(6)},<br />
                    &nbsp;&nbsp;{output[1].toFixed(6)}<br />
                    ]
                </pre>
            </div>

            {profile && (
                <div style={{ marginBottom: 15 }}>
                    <strong>GPU Profile (Layer-wise):</strong>
                    <div style={{ fontSize: '0.85em', fontFamily: 'monospace', margin: '5px 0' }}>
                        {Object.entries(profile).map(([key, val]) => {
                            if (key === 'total') return null;
                            const v = val as { type: string, duration: number };
                            return (
                                <div key={key} style={{ display: 'flex', justifyContent: 'space-between' }}>
                                    <span>{key}. {v.type}:</span>
                                    <span>{v.duration.toFixed(2)}ms</span>
                                </div>
                            );
                        })}
                        <div style={{ borderTop: '1px solid #eee', marginTop: 3, paddingTop: 3, display: 'flex', justifyContent: 'space-between', fontWeight: 'bold' }}>
                            <span>Total (Sync):</span>
                            <span>{profile.total.toFixed(2)}ms</span>
                        </div>
                    </div>
                </div>
            )}

            {!profile && typeof inferenceTime === 'number' && (
                <div style={{ fontSize: '0.85em', color: '#888', textAlign: 'right' }}>
                    Latency: {inferenceTime.toFixed(2)}ms
                </div>
            )}
        </div>
    );
}
