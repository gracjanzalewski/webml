# WebML: React + WebGPU Framework MVP

## Overview
This is a proof-of-concept MVP for a WebGPU-accelerated machine learning inference framework designed for React developers.

## Features
- **Zero WebGPU Knowledge Required**: Use simple hooks like `useModel`.
- **100% Client Side**: Runs entirely in the browser using WebGPU.
- **React First**: Integrated into the React lifecycle.
- **Inference Only**: Designed for running pre-trained tiny models.

## Usage
```tsx
const model = new Model([]);
model.add(new Dense(w1, b1));
model.add(new Relu());
// ...
```

## Running
```bash
npm install
npm run dev
```
Requires a browser with WebGPU support (Chrome 113+).
