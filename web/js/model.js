// Rebuilds the network from src/train.py in TensorFlow.js and loads the weights
// written by src/export_web.py. The random rotation/shift layers only act during
// training, so they are left out here.
/* global tf */

async function get(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  return res;
}

export async function loadModel(base = 'data/') {
  const [meta, buffer] = await Promise.all([
    get(`${base}model.json`).then((r) => r.json()),
    get(`${base}weights.bin`).then((r) => r.arrayBuffer()),
  ]);
  const size = meta.imageSize;
  const net = tf.sequential();
  [32, 64, 128].forEach((filters, i) => {
    net.add(tf.layers.conv2d({
      filters, kernelSize: 3, activation: 'relu',
      ...(i === 0 ? { inputShape: [size, size, 1] } : {}),
    }));
    net.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  });
  net.add(tf.layers.flatten());
  net.add(tf.layers.dense({ units: 128, activation: 'relu' }));
  net.add(tf.layers.dense({ units: meta.labels.length, activation: 'softmax' }));

  const values = new Float32Array(buffer);
  let at = 0;
  const weights = meta.shapes.map((shape) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const t = tf.tensor(values.subarray(at, at + n), shape);
    at += n;
    return t;
  });
  if (at !== values.length) throw new Error('The model file is incomplete.');
  net.setWeights(weights);
  weights.forEach((t) => t.dispose());

  async function predict(image) {
    const out = tf.tidy(() => net.predict(
      tf.tensor(Float32Array.from(image, (v) => v / 255), [1, size, size, 1])));
    const probs = await out.data();
    out.dispose();
    return probs;
  }
  await predict(new Uint8Array(size * size)); // the first run is slow; do it now
  return { ...meta, predict };
}
