import { useRef, useState } from 'react';
import { useModel } from './lib/hooks/useModel';
import { Model } from './lib/model';
import type { ModelConfig, ProfileData } from './lib/model';
import { Inspector } from './components/Inspector';

// Template: XOR Model (2-2-1)
// Weights derived from previous implementation.
const XOR_MODEL_JSON: ModelConfig = {
    layers: [
        {
            type: 'dense',
            weights: [1, 1, 1, 1], // [2, 2]
            shape: [2, 2],
            bias: [-0.5, -1.5]
        },
        { type: 'relu' },
        {
            type: 'dense',
            // Row 0 (from OR neuron): [False_w, True_w] -> [-2, 1]
            // Row 1 (from AND neuron): [False_w, True_w] -> [4, -4]
            weights: [-2, 1, 4, -4],
            shape: [2, 2],
            // Bias [False, True]. Favor False (0,0 case) by default.
            bias: [1, 0]
        },
        { type: 'softmax' }
    ]
};

async function buildXorModel() {
    return Model.fromJSON(XOR_MODEL_JSON);
}

export function XorDemo() {
    const { runInference, error, isLoading } = useModel(buildXorModel);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [status, setStatus] = useState("Idle");

    // Inspector State
    const [selectedInput, setSelectedInput] = useState<number[] | null>(null);
    const [selectedOutput, setSelectedOutput] = useState<number[] | null>(null);
    const [lastTime, setLastTime] = useState<number>(0);
    const [lastProfile, setLastProfile] = useState<ProfileData | undefined>(undefined);

    const runDemo = async () => {
        if (!canvasRef.current) return;
        const ctx = canvasRef.current.getContext('2d');
        if (!ctx) return;

        const width = canvasRef.current.width;
        const height = canvasRef.current.height;
        const imageData = ctx.createImageData(width, height);

        setStatus("Generating Input Grid...");

        const inputs: number[] = [];
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                inputs.push(x / width);
                inputs.push(y / height);
            }
        }

        setStatus("Running Inference on GPU...");

        try {
            const start = performance.now();
            const { output } = await runInference(inputs, [width * height, 2], false);
            const elapsed = performance.now() - start;

            setStatus(`Inference Complete in ${elapsed.toFixed(1)}ms. Rendering...`);

            for (let i = 0; i < width * height; i++) {
                const falseScore = output[2 * i];
                const trueScore = output[2 * i + 1];
                const isTrue = trueScore > falseScore;

                const ptr = i * 4;
                imageData.data[ptr] = isTrue ? 255 : 0;     // R
                imageData.data[ptr + 1] = isTrue ? 165 : 0; // G
                imageData.data[ptr + 2] = isTrue ? 0 : 255; // B
                imageData.data[ptr + 3] = 255;              // Alpha
            }

            ctx.putImageData(imageData, 0, 0);

        } catch (e: any) {
            setStatus("Inference Failed (Expected if NO GPU)");
            console.error(e);
        }
    };

    const handleCanvasClick = async (e: React.MouseEvent<HTMLCanvasElement>) => {
        if (!canvasRef.current || isLoading || error) return;

        const rect = canvasRef.current.getBoundingClientRect();
        // Calculate true position relative to the element size (handled by CSS vs internal width)
        const scaleX = canvasRef.current.width / rect.width;
        const scaleY = canvasRef.current.height / rect.height;

        const x = (e.clientX - rect.left) * scaleX;
        const y = (e.clientY - rect.top) * scaleY;

        // Normalize 0..1
        const normX = x / canvasRef.current.width;
        const normY = y / canvasRef.current.height;

        const input = [normX, normY];
        setSelectedInput(input);

        try {
            const start = performance.now();
            // Single point inference
            const { output, profile } = await runInference(input, [1, 2], true);
            const elapsed = performance.now() - start;
            setLastTime(elapsed);
            setSelectedOutput(output);
            setLastProfile(profile);

            // Draw marker
            const ctx = canvasRef.current.getContext('2d');
            if (ctx) {
                // Redraw image? We lost previous image data if we didn't save it.
                // For MVP, just draw a circle over whatever is there.
                // Note: If we just draw over, it persists properly until next full run.
                // Better: Restore full run then draw? 
                // Let's just draw a white ring.
                ctx.beginPath();
                ctx.arc(x, y, 3, 0, 2 * Math.PI);
                ctx.strokeStyle = 'white';
                ctx.lineWidth = 1;
                ctx.stroke();
            }
        } catch (e) {
            console.error(e);
        }
    };


    return (
        <div style={{ border: '1px solid #ccc', padding: 20, margin: 20 }}>
            <h2>XOR Decision Boundary Demo</h2>
            <p>Visualizes the decision boundary of a neural network (2-2-2) with hardcoded weights.</p>

            <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap' }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <canvas
                        ref={canvasRef}
                        width={100}
                        height={100}
                        onClick={handleCanvasClick}
                        style={{
                            width: 200,
                            height: 200,
                            imageRendering: 'pixelated',
                            background: '#000',
                            cursor: 'crosshair',
                            boxShadow: '0 0 5px rgba(0,0,0,0.2)'
                        }}
                    />

                    <div>
                        <button onClick={runDemo} disabled={isLoading || !!error}>
                            {isLoading ? "Loading Model..." : "Run Visualization"}
                        </button>
                        <div style={{ marginTop: 10, color: error ? 'red' : 'black', fontSize: '0.9em' }}>
                            Status: {error ? "GPU Error" : status}
                        </div>
                    </div>
                </div>

                <Inspector
                    input={selectedInput}
                    output={selectedOutput}
                    inferenceTime={lastTime}
                    profile={lastProfile}
                />
            </div>
        </div>
    );
}
