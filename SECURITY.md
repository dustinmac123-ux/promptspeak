# Security Policy & Privacy Notice

## Architecture & Data Flow

- **Public Web App (`docs/index.html`)**: 100% static client-side HTML/JS hosted on GitHub Pages over HTTPS. There is no PromptSpeak backend server.
  - **Default In-Browser Local AI (WebLLM / WebGPU)**: Downloads open-source model weights once from HuggingFace/CDN and runs inference 100% locally on your own GPU—your prompts never leave your device.
  - If you optionally connect a cloud API key (Gemini, Groq, OpenRouter), it is stored in `sessionStorage` by default (automatically cleared when the browser tab closes) and is only persisted to `localStorage` if you explicitly opt in.
  - Saved notes and prompt history are stored locally in your browser's `localStorage`.
- **Desktop & Local Web App (`promptspeak/`)**:
  - Stores settings, notes, and history locally with restrictive permissions (`0700` directory, `0600` files on Unix).
  - The local web server (`--web`) binds to `127.0.0.1` by default and enforces strict `Host` validation, `Origin` checks, a per-session CSRF token (`X-PromptSpeak-Token`), request payload caps, and security headers (`Content-Security-Policy`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`).

## Best Practices for Users

- Do **not** record or paste passwords, private keys, financial details, medical records, or other confidential information.
- Do **not** enable *"Remember key across browser restarts"* on shared or public computers.
- Set usage/spending limits on your Google AI Studio / Cloud API key.

## Reporting a Vulnerability

If you discover a security issue, please open a GitHub issue or contact the repository maintainer directly with reproduction steps.
