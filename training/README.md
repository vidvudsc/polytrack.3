# PolyTrack AI training

The training stack keeps the authoritative car physics in the browser and runs a shared TorchRL PPO learner in Python. Protocol v2 is lockstep: the browser freezes simulation after sending a numbered state, and it only advances after the trainer returns the control for that exact step. That ordering keeps every action, reward, and next state in the same episode and policy version.

## Start training

Create an isolated environment and install the trainer dependencies:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r training/requirements.txt
```

Start the websocket trainer and dashboard server from the repository root:

```bash
.venv/bin/python -m training
```

Open the game, select **Training**, choose the track and settings, then start a run. The dashboard is available at [http://127.0.0.1:8766/training/dashboard/](http://127.0.0.1:8766/training/dashboard/) and normally opens from the training menu.

## Observation modes

The training menu exposes three policy inputs:

- **Inputs only** keeps the normalized state-vector MLP. It uses the ray sensors, local velocity and target geometry, wheel state, progress, and previous controls.
- **Vision only** sends real rendered browser frames to a compact residual CNN. The CNN starts with random weights and trains end-to-end with PPO; it does not download or run DINO, a pretrained ViT, or another frozen backbone.
- **Vision + speed** uses the same pixels and adds one normalized speed value. It deliberately withholds the ray sensors and target geometry so the policy cannot ignore the image and solve the track through privileged inputs.

Vision defaults to two `160x96` RGB frames at `10 Hz`. Two frames give the CNN short motion context without adding a recurrent model, while residual blocks with GroupNorm remain stable with PPO's shuffled minibatches. Pixel values bypass the running state normalizer and are mapped from `[0, 1]` to `[-1, 1]` inside the encoder. Rollout frames are stored as float16 on CPU to keep a 1024-step visual rollout practical.

Vision workers are real browser canvases. The main worker stays visible, additional workers use off-screen `320x180` browser iframes, and each worker captures its own camera. Open the in-game **Vision** panel to verify the exact image being sent. Missing frames fail the protocol instead of silently switching to state inputs or black placeholder observations.

The browser refreshes the cached vision observation only inside the WebGL renderer's post-render hook. State transport and the preview panel read that cache without touching the WebGL drawing buffer, which prevents cleared black frames from replacing a valid render. Decoded pixels remain contiguous Torch tensors through frame stacking, normalization, inference, and rollout storage instead of expanding into Python float objects.

Useful trainer options include:

```bash
.venv/bin/python -m training \
  --device cpu \
  --rollout-steps 1024 \
  --seed 7 \
  --eval-every 10 \
  --eval-episodes 2
```

## Multiple workers and trainers

The **Workers** setting starts multiple independent browser environments that all feed one Python trainer and update one shared PPO policy. Inputs-only workers can use the cheaper vectorized physics path; every vision worker needs its own rendered browser canvas. Increase visual workers until aggregate dashboard steps per second stops improving, because every extra WebGL scene adds browser and GPU work.

One Python process owns one active launch, policy, track, and observation configuration. To train independent policies at the same time, start separate trainer processes with distinct websocket ports, dashboard ports, checkpoint directories, and run directories:

```bash
# Trainer A
.venv/bin/python -m training \
  --port 8765 --dashboard-port 8766 \
  --checkpoint-dir training/checkpoints/vision-a \
  --run-dir training/runs/vision-a

# Trainer B
.venv/bin/python -m training \
  --port 8775 --dashboard-port 8776 \
  --checkpoint-dir training/checkpoints/vision-b \
  --run-dir training/runs/vision-b
```

Set the second browser launch's Trainer URL to `ws://127.0.0.1:8775`. Sharing checkpoint or run directories between simultaneous trainers is unsafe because both processes would replace the same `latest.pt` and `best.pt` files.

For visual throughput, resolution, frame memory, capture rate, and worker count are the main cost controls. The `160x96`, two-frame, `10 Hz` defaults are the balanced starting point; `128x72`, two frames, and `8 Hz` is the faster preset, while increasing resolution or stacking three to four frames grows CNN and rollout cost roughly in proportion to the added pixels. The visual actor and critic share one CNN pass, PPO defaults to four training passes, and `--target-kl 0.03` stops an update early once the policy has moved enough. A faster preset can use `--rollout-steps 512 --batch-size 128 --train-epochs 2`, but that trades some PPO stability for more frequent, shorter updates.

## Complex route learning

The trainer does not assume that getting physically closer to the next checkpoint is always correct. Before a route is known, distance reward is best-so-far rather than step-to-step, so driving away and returning cannot farm reward. Entering a new 3D spatial cell gives a small one-time exploration bonus, which lets a car investigate a ramp, switchback, bridge, jump, or tunnel without the stall timer treating every detour as failure; revisiting the same cells stops paying.

Checkpoint successes build a shared curriculum automatically. When any worker reaches the next checkpoint, its full 3D checkpoint-to-checkpoint drive becomes a dense reference for every worker on that section. Faster successful versions replace slower ones. After the first finish, the fastest complete drive becomes the global reference line. Projection uses height, heading, and a stateful local segment window, so vertically stacked roads and crossing track sections do not collapse onto the same top-down point. Learned leg and full-route references are stored in checkpoints and appear as dashed guidance in the dashboard map.

## What is recorded

Each launch writes an immutable manifest and JSONL event log under `training/runs/<run-id>/`. Atomic checkpoints live under `training/checkpoints/`:

- `latest.pt` contains the policy, value network, optimizer, observation normalizer, RNG state, trainer counters, and environment fingerprint.
- `best.pt` is updated when the best training or deterministic evaluation result improves.
- `best-policy.onnx` contains the normalized policy logits and can run directly in the browser.

Resume mode rejects a checkpoint when the physics version, track geometry, sensor layout, action space, decision interval, or observation schema differs. Visual checkpoints also fingerprint the mode, resolution, frame memory, fit mode, and crop, so an incompatible camera cannot accidentally resume the same policy.

## Dashboard map

The **Track Intelligence** panel projects the track and all sampled car positions into a top-down view. Its layers can be toggled independently:

- **Heatmap** shows where the fleet spends simulation time, so repeated crashes and slow corners become visible.
- **Best Lines** ranks completed trajectories by finish status, progress, return, and lap time.
- **Live Drives** shows the active trajectory for every worker, or only the leading worker when dashboard focus is set to Best Worker.

## Headless and browser policy modes

The **Headless** rendering option is available for Inputs-only training, where it suppresses scene, UI, and FPS rendering while leaving browser physics alive. Vision modes force visible rendering because their observations come from actual camera frames.

Choose **Play ONNX policy** in the training menu to drive an Inputs-only `training/checkpoints/best-policy.onnx` without the Python trainer. Visual policies are checkpointed normally, but browser-side visual ONNX playback is not enabled yet. ONNX Runtime Web is loaded on demand from jsDelivr, so the first local-policy launch needs network access unless that runtime is supplied as `window.ort` by the host page.

## Verification

Run the Python, TorchRL, protocol, telemetry, ONNX export, and browser/Python feature-parity tests with:

```bash
.venv/bin/python -m unittest discover -s training/tests -v
node --check training/web/training_mode.js
node --check training/dashboard/app.js
node --check dist/main.bundle.js
```
