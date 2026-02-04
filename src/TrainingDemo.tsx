import { useState, useRef } from 'react';
import { nn, CrossEntropyLoss, Sequential } from './lib/nn';
import { SGD } from './lib/optim';
import { Tensor } from './lib/tensor';
import { useWebGPU } from './lib/hooks/useWebGPU';

// XOR training data
const XOR_DATA = {
    inputs: [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ],
    // One-hot encoded labels: [0] = [1, 0], [1] = [0, 1]
    targets: [
        [1, 0], // 0 XOR 0 = 0
        [0, 1], // 0 XOR 1 = 1
        [0, 1], // 1 XOR 0 = 1
        [1, 0]  // 1 XOR 1 = 0
    ]
};

interface TrainingLog {
    epoch: number;
    loss: number;
    accuracy: number;
}

export function TrainingDemo() {
    const { isReady } = useWebGPU();
    const [isTraining, setIsTraining] = useState(false);
    const [logs, setLogs] = useState<TrainingLog[]>([]);
    const [status, setStatus] = useState('Ready to train');
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const modelRef = useRef<Sequential | null>(null);

    const train = async () => {
        if (!isReady) return;

        setIsTraining(true);
        setLogs([]);
        setStatus('Initializing model...');

        try {
            // Create model with random weights
            // Using 16 hidden units for better convergence on XOR
            const model = new nn.Sequential(
                await nn.Linear(2, 16),
                new nn.ReLU(),
                await nn.Linear(16, 2),
                new nn.Softmax()
            );
            modelRef.current = model;

            const optimizer = new SGD(model.parameters(), 1.0); // Higher LR for small network
            const lossFn = new CrossEntropyLoss();

            // Create tensors for training data
            const inputData = XOR_DATA.inputs.flat();
            const targetData = XOR_DATA.targets.flat();
            const inputTensor = await Tensor.create(inputData, [4, 2]);
            const targetTensor = await Tensor.create(targetData, [4, 2]);

            const epochs = 500;
            const newLogs: TrainingLog[] = [];

            for (let epoch = 0; epoch < epochs; epoch++) {
                optimizer.zeroGrad();

                // Forward pass
                const output = await model.forward(inputTensor);

                // Compute loss
                const lossT = await lossFn.forward(output, targetTensor);
                const lossData = await lossT.read();
                const loss = lossData[0];

                // Compute accuracy
                const outputData = await output.read();
                let correct = 0;
                for (let i = 0; i < 4; i++) {
                    const pred = outputData[i * 2 + 1] > outputData[i * 2] ? 1 : 0;
                    const actual = XOR_DATA.targets[i][1] > XOR_DATA.targets[i][0] ? 1 : 0;
                    if (pred === actual) correct++;
                }
                const accuracy = correct / 4;

                // Backward pass
                const dOutput = await lossFn.backward();
                await model.backward(dOutput);

                // Update weights
                await optimizer.step();

                // Log every 25 epochs
                if (epoch % 25 === 0 || epoch === epochs - 1) {
                    newLogs.push({ epoch, loss, accuracy });
                    setLogs([...newLogs]);
                    setStatus(`Epoch ${epoch + 1}/${epochs} - Loss: ${loss.toFixed(4)} - Acc: ${(accuracy * 100).toFixed(0)}%`);
                }

                // Cleanup
                lossT.destroy();
                output.destroy();
                dOutput.destroy();
            }

            // Render final decision boundary
            await renderDecisionBoundary(model);

            inputTensor.destroy();
            targetTensor.destroy();
            setStatus('Training complete!');

        } catch (e: any) {
            setStatus(`Error: ${e.message}`);
            console.error(e);
        }

        setIsTraining(false);
    };

    const renderDecisionBoundary = async (model: Sequential) => {
        if (!canvasRef.current) return;
        const ctx = canvasRef.current.getContext('2d');
        if (!ctx) return;

        const width = canvasRef.current.width;
        const height = canvasRef.current.height;
        const imageData = ctx.createImageData(width, height);

        // Create grid of inputs
        const inputs: number[] = [];
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                inputs.push(x / width);
                inputs.push(y / height);
            }
        }

        const inputTensor = await Tensor.create(inputs, [width * height, 2]);
        const output = await model.forward(inputTensor);
        const outputData = await output.read();

        for (let i = 0; i < width * height; i++) {
            const falseScore = outputData[2 * i];
            const trueScore = outputData[2 * i + 1];
            const isTrue = trueScore > falseScore;

            const ptr = i * 4;
            imageData.data[ptr] = isTrue ? 255 : 0;     // R
            imageData.data[ptr + 1] = isTrue ? 165 : 0; // G
            imageData.data[ptr + 2] = isTrue ? 0 : 255; // B
            imageData.data[ptr + 3] = 255;              // Alpha
        }

        ctx.putImageData(imageData, 0, 0);

        // Draw XOR points
        for (let i = 0; i < 4; i++) {
            const [x, y] = XOR_DATA.inputs[i];
            const label = XOR_DATA.targets[i][1] > XOR_DATA.targets[i][0] ? 1 : 0;

            ctx.beginPath();
            ctx.arc(x * width, y * height, 8, 0, 2 * Math.PI);
            ctx.fillStyle = label === 1 ? '#ff6600' : '#0066ff';
            ctx.fill();
            ctx.strokeStyle = 'white';
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        inputTensor.destroy();
        output.destroy();
    };

    return (
        <div style={{ border: '1px solid #ccc', padding: 20, margin: 20 }}>
            <h2>XOR Training Demo</h2>
            <p>Train a neural network from scratch to learn XOR.</p>

            <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap' }}>
                <div>
                    <canvas
                        ref={canvasRef}
                        width={100}
                        height={100}
                        style={{
                            width: 200,
                            height: 200,
                            imageRendering: 'pixelated',
                            background: '#333',
                            boxShadow: '0 0 5px rgba(0,0,0,0.2)'
                        }}
                    />
                    <div style={{ marginTop: 10 }}>
                        <button onClick={train} disabled={isTraining || !isReady}>
                            {isTraining ? 'Training...' : 'Train Model'}
                        </button>
                    </div>
                    <div style={{ marginTop: 5, fontSize: '0.9em', color: '#666' }}>
                        {status}
                    </div>
                </div>

                <div style={{ minWidth: 300, maxHeight: 250, overflow: 'auto', fontSize: '0.85em', fontFamily: 'monospace' }}>
                    <strong>Training Log:</strong>
                    <table style={{ width: '100%', borderCollapse: 'collapse', marginTop: 5 }}>
                        <thead>
                            <tr style={{ borderBottom: '1px solid #ddd' }}>
                                <th style={{ textAlign: 'left', padding: 4 }}>Epoch</th>
                                <th style={{ textAlign: 'left', padding: 4 }}>Loss</th>
                                <th style={{ textAlign: 'left', padding: 4 }}>Accuracy</th>
                            </tr>
                        </thead>
                        <tbody>
                            {logs.map((log, i) => (
                                <tr key={i} style={{ borderBottom: '1px solid #eee' }}>
                                    <td style={{ padding: 4 }}>{log.epoch}</td>
                                    <td style={{ padding: 4 }}>{log.loss.toFixed(4)}</td>
                                    <td style={{ padding: 4, color: log.accuracy === 1 ? 'green' : 'inherit' }}>
                                        {(log.accuracy * 100).toFixed(0)}%
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
