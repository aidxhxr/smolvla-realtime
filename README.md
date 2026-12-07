# smolvla-realtime

Real-time SmolVLA inference for the SO-101 arm. A static-shape reimplementation of lerobot's SmolVLA
sampler, captured as one CUDA graph, turns an observation into a 50-action chunk in **11.5 ms** on an
RTX 5090. lerobot 0.6.1 takes 110.6 ms, or 18.1 ms with its own `compile_model=True`. The outputs match
lerobot to bf16 rounding.

On top of the engine: real-time chunking (RTC) guidance with and without the Jacobian, an asynchronous
control loop for the arm, and a measurement of what each chunk-switching strategy does to the command
stream.

This picks up where [so-101](https://github.com/aidxhxr/so-101) stopped. That repo fine-tuned SmolVLA
on `lerobot/svla_so101_pickplace`, measured 108.8 ms per chunk, and noted that "CUDA graphs or
torch.compile are the obvious next step". Every number below uses so-101's final checkpoint and its
held-out episodes (1, 14, 28, 36, 43).

## Results at a glance

- **9.6× faster than lerobot as deployed, 1.58× faster than lerobot compiled**, at the same 10
  denoising steps: 11.51 ms median, 11.53 ms p99.
- **Same outputs.** With identical noise, the engine and lerobot (bf16) differ by 0.016 RMS in
  normalized action units, the same as lerobot bf16 vs lerobot fp32 (0.015). Two noise draws of
  lerobot itself differ by 0.048. Held-out chunk MSE: 0.1556 (engine) vs 0.1553 (lerobot).
- **Fewer denoising steps barely change held-out error**: 0.1555 at 5 steps (7.9 ms) and 0.1591 at
  1 step (4.9 ms).
- **lerobot 0.6.1's RTC never uses the Jacobian.** Its code calls `torch.autograd.grad`, but the
  velocity is computed before the input is marked as requiring gradients, so the gradient is the
  identity. Its output matches this engine's Jacobian-free mode to rounding (0.077 RMS, raw joint
  units) and differs from the true vector-Jacobian product by 1.80.
- **That choice is a real trade-off.** In a replay of held-out episodes with chunks arriving 4 ticks
  late, lerobot's Jacobian-free guidance makes chunk switches 3.5× smoother than naive switching but
  tracks the teleoperator 30% worse. Backpropagated guidance smooths switches less (1.5×) and tracks
  as well as naive switching. Which matters more for task success is a closed-loop question. The
  companion repo [so101-latency-sim](https://github.com/aidxhxr/so101-latency-sim) answers it in a
  MuJoCo SO-101 pick-and-place task, with chunks requested every 12 ticks:
  - The Jacobian-free version holds 81–84% success up to 300 ms of delay and 68% at 400 ms.
  - Naive switching falls to 32% at 400 ms.
  - The backpropagated version does no better, at 3.4× the inference cost.
- **The control loop holds 30 Hz.** In a dry run on recorded frames, every engine strategy ran
  223/223 ticks on time, with a worst tick gap of 34 ms. lerobot's inline `select_action` stalls the
  loop for 117 ms every 50 ticks.
- **The arm itself has not been measured yet.** `smolvla-rt deploy` runs and logs the trials, and the
  table under [On the arm](#on-the-arm) fills itself in from that log.

## Latency

![Latency ladder](docs/figures/latency.png)

Each number is the median over 500 host-to-host calls (after 30 warm-up calls), at batch 1:

- **Start:** pinned CPU uint8 images and the joint state.
- **End:** the 50 × 6 chunk back on the CPU.
- **Inside:** preprocessing, the vision encoder, the 16 VLM layers and all 10 denoising steps.

<!-- report:latency -->
| configuration | p50 ms | p99 ms | vs lerobot | vs lerobot compiled |
|---|---|---|---|---|
| lerobot 0.6.1, bf16 autocast | 110.63 | 112.64 | 1.0× | 0.16× |
| lerobot 0.6.1, bf16 autocast, compile_model=True | 18.12 | 18.57 | 6.1× | 1.00× |
| engine, eager attention | 64.08 | 66.11 | 1.7× | 0.28× |
| + SDPA attention | 62.41 | 64.38 | 1.8× | 0.29× |
| + CUDA graph | 21.78 | 21.85 | 5.1× | 0.83× |
| + torch.compile | 11.51 | 11.53 | 9.6× | 1.58× |
| full engine, cross-attention K/V recomputed every step | 11.98 | 12.01 | 9.2× | 1.51× |
| full engine, CUDA graph without compile, eager attention | 21.38 | 21.45 | 5.2× | 0.85× |
| full engine, 5 denoising steps | 7.85 | 7.88 | 14.1× | 2.31× |
| full engine, 3 denoising steps | 6.37 | 6.39 | 17.4× | 2.85× |
| full engine, 2 denoising steps | 5.61 | 5.63 | 19.7× | 3.23× |
| full engine, 1 denoising steps | 4.87 | 4.89 | 22.7× | 3.72× |
<!-- /report:latency -->

What the ladder shows:

- **lerobot is launch-bound.** Its eager path spends about 30 ms of GPU time inside 110 ms of wall
  time.
- **Static shapes help first.** Removing per-step host-to-device copies and the growing KV cache gets
  to 64 ms.
- **Kernels launch faster than the GPU runs them.** Capturing everything as one CUDA graph removes the
  per-kernel launch cost (21.8 ms).
- **torch.compile then fuses** the small elementwise and normalization kernels (11.5 ms).
- **Two changes are worth little at these sizes.** SDPA attention saves 1.7 ms: the sequences are 139
  prefix tokens and 50 action tokens. Hoisting the cross-attention keys and values out of the
  denoising loop saves 0.5 ms.

The only other process on the GPU was an idle Docker Swarm worker. Each row of
`results/latency_rtx-5090.json` records `nvidia-smi` before and after the measurement.

## Does it compute the same thing?

The engine does not wrap lerobot. It reimplements the sampler, loading lerobot's weights and
reproducing its dtype rules: a bf16 autocast, plus the vision tower's fp32 residual stream.
`smolvla-rt quality` runs every held-out frame (1248) through lerobot and through the engine with the
same noise:

<!-- report:parity -->
| comparison (normalized action units) | RMS | max abs |
|---|---|---|
| engine vs lerobot bf16, same noise | 0.01627 | 1.88 |
| lerobot fp32 vs lerobot bf16, same noise | 0.01521 | 1.8047 |
| lerobot bf16, two different noise draws | 0.04828 | 1.4361 |
<!-- /report:parity -->

The engine sits as far from lerobot as lerobot's own bf16 path sits from its fp32 path. While building
the engine, I checked each piece against lerobot: the vision tower, language embedding, the prefix KV
cache, and one expert step. The remaining difference is the same bf16 rounding that separates
lerobot's two precisions.

## Fewer denoising steps

![Latency and held-out error by number of denoising steps](docs/figures/steps.png)

<!-- report:quality -->
| denoising steps | engine p50 ms | lerobot MSE | engine MSE | engine vs lerobot, RMS |
|---|---|---|---|---|
| 10 | 11.51 | 0.1553 | 0.1556 | 0.0163 |
| 5 | 7.85 | 0.1552 | 0.1555 | 0.0160 |
| 3 | 6.37 | 0.1549 | 0.1552 | 0.0154 |
| 2 | 5.61 | 0.1556 | 0.1558 | 0.0146 |
| 1 | 4.87 | 0.1590 | 0.1591 | 0.0155 |
<!-- /report:quality -->

MSE is pooled the way so-101 pools it: normalized units, padding masked, over all held-out frames.
so-101 reports 0.151 for this checkpoint and notes that the figure moves between 0.145 and 0.157 with
sampler noise and batch size. Here every frame runs at batch 1 with a fixed seed.

**Caveat:** MSE against a single demonstration rewards predicting the average action, which is roughly
what one Euler step of a flow model returns. That 1 step scores almost as well as 10 says the policy
is nearly unimodal on this data. It does not prove that 1 step is as good on the arm.

## Real-time chunking

While a chunk executes, the next one is computed. With asynchronous execution the arm switches to the
new chunk partway through the old one, and nothing guarantees the two agree. RTC ([Black et al.,
2025](https://arxiv.org/abs/2506.07339)) treats the switch as inpainting:

- **Frozen prefix:** the first `delay` actions of the new chunk will be executed from the old chunk
  anyway.
- **Guidance:** during denoising, the new chunk is steered toward the old chunk with weights that fall
  from 1 on that frozen prefix to 0.
- **The gradient:** the paper backpropagates the guidance through the model: a vector-Jacobian
  product (VJP) of the predicted clean actions with respect to the noisy input.

The engine implements both versions in the same CUDA-graph sampler:

- `guidance="vjp"`: runs a backward pass through the action expert at every step.
- `guidance="identity"`: takes the Jacobian as the identity.

### What lerobot 0.6.1 computes

`lerobot/policies/rtc/modeling_rtc.py`, `RTCProcessor.denoise_step`:

```python
with torch.enable_grad():
    v_t = original_denoise_step_partial(x_t)  # computed before x_t requires grad
    x_t.requires_grad_(True)
    x1_t = x_t - time * v_t
    err = (prev_chunk_left_over - x1_t) * weights
    grad_outputs = err.clone().detach()
    correction = torch.autograd.grad(x1_t, x_t, grad_outputs, retain_graph=False)[0]
```

`v_t` has no graph back to `x_t`, so `∂x1_t/∂x_t` is the identity and `correction` equals `err`. The
code is the Jacobian-free approximation, plus a wasted autograd call. `scripts/check_rtc.py` runs
lerobot's RTC and both engine versions on held-out frames, with the same noise and the same previous
chunk (delay 4, new chunk every 10):

<!-- report:rtc -->
| comparison (raw joint units, same noise) | RMS |
|---|---|
| lerobot RTC vs engine, Jacobian-free | 0.07692 |
| lerobot RTC vs engine, VJP | 1.80316 |
| engine Jacobian-free vs engine VJP | 1.79503 |
| Jacobian-free guided vs unguided | 3.27927 |
| VJP guided vs unguided | 2.07607 |
| frozen prefix vs previous chunk, unguided | 3.07677 |
| frozen prefix vs previous chunk, Jacobian-free | 0.14894 |
| frozen prefix vs previous chunk, VJP | 1.69892 |
| guided engine with no previous chunk vs plain engine (max) | 0.074257 |
<!-- /report:rtc -->

- **lerobot matches the Jacobian-free engine** to the level that separates compiled and uncompiled
  runs of the engine itself (0.074).
- **The two versions behave differently.** The Jacobian-free version copies the previous chunk almost
  exactly over the frozen prefix (gap 0.15). The VJP version only closes about half the gap
  (3.08 → 1.70). My reading: the VJP can only move the chunk along directions the denoiser passes
  through, so it will not force actions the model finds unlikely given the new observation. The
  Jacobian-free version has no such brake.

The one-line fix, if the paper's behaviour is wanted, is to set `requires_grad` before computing
`v_t`. Whether lerobot should is a judgment call, and the next section and the companion repo
measure the consequences.

## Replaying held-out episodes with late chunks

![Smoothness against tracking](docs/figures/replay_tradeoff.png)

`smolvla-rt replay` plays each held-out episode at 30 Hz:

- **Requests:** every `replan` ticks, the policy gets that tick's recorded observation.
- **Delay:** the chunk becomes usable `delay` ticks later.
- **Sampler noise:** every strategy uses the same noise for the same request.

The replay is open loop, because the recorded observations do not react to the commands. It measures
two things:

- **Smoothness:** how the chunks join (Δ at switch: the per-tick command change at a switch).
- **Tracking:** how far the commands drift from what the teleoperator did.

It does not measure task success.

<!-- report:replay -->
| delay (ticks) | replan every | strategy | guidance horizon | Δ at switch | max Δ at switch | Δ elsewhere | RMS jerk | tracking RMSE | time paused |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | stop and wait | - | 0.109 | 1.44 | 0.032 | 0.181 | 0.197 | 9% |
| 1 | 10 | async, naive switch | - | 0.120 | 1.71 | 0.036 | 0.236 | 0.212 | 0% |
| 1 | 10 | RTC Jacobian-free | whole overlap | 0.029 | 0.45 | 0.030 | 0.051 | 0.548 | 0% |
| 1 | 10 | RTC Jacobian-free | 10 | 0.037 | 0.56 | 0.033 | 0.076 | 0.285 | 0% |
| 1 | 10 | RTC VJP | whole overlap | 0.097 | 1.42 | 0.043 | 0.237 | 0.300 | 0% |
| 1 | 10 | RTC VJP | 10 | 0.077 | 0.96 | 0.037 | 0.154 | 0.213 | 0% |
| 4 | 10 | stop and wait | - | 0.109 | 1.44 | 0.025 | 0.162 | 0.197 | 28% |
| 4 | 10 | async, naive switch | - | 0.131 | 1.63 | 0.038 | 0.229 | 0.245 | 0% |
| 4 | 10 | RTC Jacobian-free | whole overlap | 0.031 | 0.49 | 0.029 | 0.049 | 0.578 | 0% |
| 4 | 10 | RTC Jacobian-free | 10 | 0.037 | 0.40 | 0.035 | 0.083 | 0.317 | 0% |
| 4 | 10 | RTC VJP | whole overlap | 0.098 | 1.31 | 0.044 | 0.235 | 0.337 | 0% |
| 4 | 10 | RTC VJP | 10 | 0.088 | 0.97 | 0.038 | 0.164 | 0.246 | 0% |
<!-- /report:replay -->

Units are normalized by each joint's standard deviation over the held-out teleoperation. The
teleoperator's own mean step is 0.027. The *guidance horizon* is where the soft mask reaches zero:

- **10:** lerobot's default `execution_horizon`.
- **Whole overlap:** steer over everything the old chunk still has, as in the paper.

The full grid (requests every 5, 10 and 25 ticks) is in `results/replay.json`.

- **Switches are where async execution hurts.** At the naive switch the command jumps 3–4× more than
  it moves between other ticks. Stop-and-wait has the same jumps and also pauses the arm 28% of the
  time at a 4-tick delay.
- **Jacobian-free guidance hides the switch, at a price.** The command at a switch moves no more than
  anywhere else, but the stream follows old plans: tracking error rises from 0.25 to 0.32 at lerobot's
  default horizon, and to 0.58 when steering over the whole overlap. Successive chunks are pulled
  toward their predecessors, so the plan updates late. The trace below shows it on one joint.
- **VJP guidance is the conservative option:** switches 1.5× smoother than naive at horizon 10, with
  the same tracking error.

![One joint during a fast move](docs/figures/replay_trace.png)

## The control loop

`smolvla_rt.runtime` is the deployment loop:

- **`ChunkScheduler`:** decides, without any I/O, which command each tick sends, when to request the
  next chunk, and when a late chunk is dropped. It is unit-tested on CPU.
- **Inference thread:** runs the engine, so the 30 Hz loop never waits on the policy.
- **Delay estimate:** the expected delay passed to RTC is the 90th percentile of recent latencies,
  rounded up to whole ticks.

`smolvla-rt deploy --dry-run-episode 14` swaps the arm and cameras for a recorded held-out episode and
runs the real loop on the GPU:

![Tick intervals](docs/figures/dryrun_ticks.png)

<!-- report:dryrun -->
| strategy | replan every | achieved Hz | late ticks | max tick gap ms | inference p50 ms | delay estimate (ticks) | underruns |
|---|---|---|---|---|---|---|---|
| lerobot | 50 (queue) | 28.4 | 5 | 117.23 | 113.02 | - | 0 |
| sync | 10 | 30.0 | 0 | 33.83 | 11.68 | - | 0 |
| async | 10 | 30.0 | 0 | 34.33 | 11.79 | 1.0 | 0 |
| rtc | 10 | 30.0 | 0 | 33.88 | 11.93 | 1.0 | 0 |
| rtc-vjp | 10 | 30.0 | 0 | 33.77 | 40.89 | 2.0 | 0 |
<!-- /report:dryrun -->

- **lerobot:** so-101's deploy path, which calls `select_action` inline and recomputes a full chunk
  whenever the 50-action queue runs dry.
- **sync:** calls the engine inline every 10 ticks. At 11.7 ms it fits inside a tick, so nothing is
  late.
- **async / rtc / rtc-vjp:** run the engine on its own thread.

The VJP backward pass costs about 29 ms per chunk, which the loop absorbs as a 2-tick delay.

## On the arm

<!-- report:robot -->
_No trials recorded yet. Run the protocol below; this table is generated from `results/robot_trials.jsonl` by `smolvla-rt report --write-readme`._
<!-- /report:robot -->

The protocol, for the so-101 checkpoint and task:

```bash
pip install -e ".[robot]"
# 4 rounds x 5 trials per strategy = 20 each, the scene reset between trials
for round in 1 2 3 4; do
  for s in lerobot sync async rtc rtc-vjp; do
    smolvla-rt deploy --checkpoint outputs/main/final --strategy $s --trials 5 \
      --port /dev/ttyACM0 --camera up=0 --camera side=2 --max-relative-target 10
  done
done
smolvla-rt report --write-readme
```

Before the arm moves, `deploy` checks that the cameras are named as the checkpoint expects (`up`,
`side`). After each trial it asks for a success verdict and then logs:

- one line per trial in `results/robot_trials.jsonl`, and
- every tick's command, joint state and timing in `results/robot_logs/`.

The summary gives each strategy's success rate with a 95% Wilson interval, its time to success and
its late ticks.

The checkpoint was fine-tuned on the public `svla_so101_pickplace` recordings, which were made on
someone else's arm, cameras and table. On a different setup the absolute success rate says as much
about that gap as about the runtime, so the protocol is built for comparisons between strategies:

- the same scene and checkpoint for every strategy;
- strategies interleaved in rounds, so drift in lighting, battery or calibration hits them all (each
  `deploy` call rebuilds the engine, about a minute with compile);
- the same number of trials for each.

## How the engine works

`smolvla_rt/engine.py` (about 500 lines) loads a lerobot SmolVLA checkpoint and keeps only what
sampling needs:

- **Static shapes.** Prompt tokens, attention masks, RoPE tables and every denoising step's timestep
  embedding are computed once, at construction. The prefix is 139 tokens with padding dropped: 2 × 64
  image tokens, 10 language tokens, 1 state token.
- **No host round trips.** lerobot builds `torch.tensor(t)` and the suffix mask from Python lists at
  every step. Each of those is a pageable host-to-device copy that synchronizes the stream. Here
  everything lives in preallocated device buffers.
- **A static KV cache.** The VLM prefix is encoded once into per-layer K/V tensors, and the expert's
  cross-attention projections of that prefix are hoisted out of the loop.
- **One graph.** The whole path is one function: uint8 images → resize and pad → SigLIP → connector
  → 16 VLM layers → 10 expert steps → unnormalize. It is compiled with
  `torch.compile(mode="max-autotune-no-cudagraphs", fullgraph=True)` and captured as a single
  `torch.cuda.CUDAGraph`, so a call is three buffer copies and one graph replay.
- **RTC in the graph.** The previous chunk and the mask weights are graph inputs too, so guided
  sampling replays the same way. The VJP version runs autograd inside the captured graph, with no
  compile.

## Reproduce

These steps assume an NVIDIA GPU with CUDA 12.8 or newer and a so-101 checkpoint
(`save_pretrained` directory).

```bash
pip install -e ".[lerobot,plots,dev]"
make bench     CKPT=path/to/checkpoint   # ~30 min, mostly torch.compile autotuning
make quality   CKPT=...                  # ~13 min
make rtc-check CKPT=...
make replay    CKPT=...                  # ~5 min
make dryrun    CKPT=...
make plot report
```

`pytest` runs the CPU tests: the building blocks against lerobot's formulas, the RTC schedule, the
scheduler, the replay strategies and the report. CI runs them with ruff.

Software: torch 2.11.0+cu130, lerobot 0.6.1, transformers 5.5.4, driver 595.58, Python 3.12. Each
results file records its environment.

## Limitations

- **One GPU.** Every timing is from one RTX 5090. Other GPUs will differ.
- **Batch 1 only.** The engine is specialized to SmolVLA at batch 1, with the camera count, image
  size and prompt fixed at construction. Changing any of them means building a new engine (about a
  minute with compile).
- **Open-loop replay.** The replay measures how chunks join, not whether the task succeeds.
  Closed-loop effects, where a late or stale chunk changes what the camera sees next, need the arm or
  a simulator.
- **One RTC configuration.** RTC uses lerobot's linear schedule and its default maximum guidance
  weight (10). Other weights would move the trade-off.
- **No arm results yet.** The arm has not been run with this code, so there are no hardware results.

## Layout

```
smolvla_rt/engine.py    static-shape sampler, RTC guidance, CUDA-graph capture
smolvla_rt/load.py      checkpoint, prompt tokens and normalization stats from lerobot
smolvla_rt/bench.py     latency ladder
smolvla_rt/quality.py   parity and held-out error per step count
smolvla_rt/replay.py    latency-aware replay of execution strategies
smolvla_rt/runtime.py   scheduler, inference thread, fixed-rate loops
smolvla_rt/deploy.py    arm trials and dry runs
smolvla_rt/report.py    README tables from results/
smolvla_rt/plots.py     figures
scripts/check_rtc.py    lerobot RTC vs the engine's two guidance versions
```

Apache-2.0. Built on [lerobot](https://github.com/huggingface/lerobot) and SmolVLA
([Shukor et al., 2025](https://arxiv.org/abs/2506.01844)).
