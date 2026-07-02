# Training

This trainer keeps the game runtime in the browser and runs the learning loop in Python with PyTorch.

## Quick Start

1. Install the Python dependencies:

```bash
python -m pip install -r training/requirements.txt
```

2. Start the trainer server:

```bash
python -m training
```

3. Open the dashboard URL printed by the trainer, or just let the game open it for you.

4. Open the game, choose `Training` from the main menu, pick a track and settings, then start the session.

## What Changed

- One shared PPO learner trains across multiple browser workers in parallel.
- A separate dashboard shows aggregate progress, charts, rollout fill, throughput, and worker cards.
- The current game tab stays as the live worker view while the extra workers run as cloned training envs in the same browser session.

## Defaults

- Trainer websocket: `ws://127.0.0.1:8765`
- Dashboard: `http://127.0.0.1:8766/training/dashboard/index.html`
- Action space: `continuous3` Gaussian PPO over steer, throttle, and brake
- Vision worker count: `4`
- Vision decision/capture rate: `10 Hz`
- Vision memory: `4` DINO frames
- Policy head: small transformer over pooled DINO patch tokens
- Transformer tokens: `6 x 3` pooled DINO patch tokens per frame
- Time scale: `1x`

`continuous3` sends analog values plus button fallbacks. The current browser vehicle API still consumes the fallback buttons, while the trainer/checkpoint format is ready for true analog physics controls.

Vision mode sends the rendered game canvas as a compressed RGB image observation. The default is `336x196`, which preserves a driving-friendly widescreen crop while keeping both dimensions divisible by a 14px patch size. Use the in-play `Vision` panel to pick the crop/pad/stretch window, width, height, pan settings, and capture rate before training seriously.

Hybrid mode is `Vision + speed`: the policy receives the same DINO vision embedding stack plus one normalized `speedKmh` value. It does not receive the full privileged state vector.

Launch assist is a clickable training option. When enabled, the browser/trainer briefly holds throttle before the car has started moving. Disable it to make starts fully policy-controlled.

Vision and Hybrid modes use real embedded browser workers. Each worker renders its own game/camera frame, sends its own `visionObservation`, and the trainer micro-batches near-simultaneous DINO requests with `--vision-batch-delay-ms`.

The DINO backbone stays frozen during PPO. The trainable part is the PPO actor-critic head. By default, the trainer pools DINO patch tokens to a compact grid per frame, stacks recent frames, and trains a small TransformerEncoder before the policy/value heads. Switch `Policy head` to `GRU` in the training menu to use the older compact DINO summary embedding head.

For smooth vision training, keep the resolution high enough for DINO and lower capture/decision Hz before lowering resolution. The browser throttles JPEG capture and sends only one in-flight trainer request at a time, so slow DINO forwards hold the last action instead of building a laggy queue.

By default the trainer uses `--vision-backend auto`: it runs a frozen `facebook/dinov2-small` encoder when `transformers` is installed, and falls back to raw RGB only if the DINO backend cannot load. Use `--vision-backend dino` to require DINO and fail fast instead of falling back.
