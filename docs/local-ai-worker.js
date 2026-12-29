/**
 * Dedicated Module Web Worker for optional in-browser Local AI (@huggingface/transformers v3).
 * Uses single-threaded WASM (numThreads = 1) when WebGPU is absent so it never starves or freezes the browser.
 */
import { TextStreamer, env, pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

env.allowLocalModels = false;
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
}

let generator = null;
let loadedModel = '';
let activeBackend = '';

async function detectDevice() {
  try {
    if (self.navigator && self.navigator.gpu) {
      const adapter = await self.navigator.gpu.requestAdapter();
      if (adapter) return 'webgpu';
    }
  } catch {
    // WebGPU unavailable — fall back cleanly to single-threaded CPU/WASM
  }
  return 'wasm';
}

async function ensureLoaded(modelId) {
  if (generator && loadedModel === modelId) {
    return { model: loadedModel, backend: activeBackend };
  }
  const device = await detectDevice();
  const modeLabel = device === 'webgpu' ? 'WebGPU' : 'CPU / WASM';

  self.postMessage({
    type: 'status',
    text: `Loading Local AI (${modelId.split('/').pop()}) on ${modeLabel}...`,
  });

  const progressCb = (info) => {
    if (info && typeof info.progress === 'number') {
      self.postMessage({
        type: 'progress',
        progress: Math.min(100, Math.round(info.progress)),
        file: info.file ? info.file.split('/').pop() : '',
        backend: modeLabel,
      });
    }
  };

  try {
    generator = await pipeline('text-generation', modelId, {
      device,
      dtype: 'q4',
      progress_callback: progressCb,
    });
    activeBackend = modeLabel;
  } catch (err) {
    if (device === 'webgpu') {
      self.postMessage({ type: 'status', text: 'WebGPU unavailable — switching to CPU / WASM...' });
      generator = await pipeline('text-generation', modelId, {
        device: 'wasm',
        dtype: 'q4',
        progress_callback: progressCb,
      });
      activeBackend = 'CPU / WASM';
    } else {
      throw err;
    }
  }

  loadedModel = modelId;
  return { model: loadedModel, backend: activeBackend };
}

self.addEventListener('message', async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;

  try {
    if (type === 'load') {
      const info = await ensureLoaded(msg.model);
      self.postMessage({ id, type: 'loaded', ...info });
      return;
    }

    if (type === 'generate') {
      const info = await ensureLoaded(msg.model);
      self.postMessage({ type: 'status', text: `Generating locally on ${info.backend}...` });

      let streamed = '';
      let lastPush = 0;
      const streamer = new TextStreamer(generator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (tokenText) => {
          streamed += tokenText;
          const now = Date.now();
          if (now - lastPush > 80) {
            lastPush = now;
            self.postMessage({ id, type: 'token', text: streamed });
          }
        },
      });

      const output = await generator(msg.messages, {
        max_new_tokens: 120,
        do_sample: false,
        repetition_penalty: 1.15,
        streamer,
      });

      const generated = output && output[0] && output[0].generated_text;
      let reply = streamed.trim();
      if (!reply) {
        if (Array.isArray(generated) && generated.length) {
          reply = String(generated[generated.length - 1].content || '').trim();
        } else if (typeof generated === 'string') {
          reply = generated.trim();
        }
      }

      self.postMessage({
        id,
        type: 'done',
        reply,
        model: info.model,
        backend: info.backend,
      });
    }
  } catch (err) {
    self.postMessage({
      id,
      type: 'error',
      error: (err && err.message) ? err.message : String(err),
    });
  }
});
