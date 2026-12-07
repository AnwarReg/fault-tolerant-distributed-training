# The ML side of fault-tolerant distributed training

Taha Sabir · CS453, Gettysburg College · December 2026

Anwar built the coordinator, the workers' networking, and the Google Cloud infrastructure. I built everything that decides what gets trained and how the pieces are combined: the model, the data split, the training loop each worker runs, the way the coordinator merges updates, the checks that throw out bad updates, and a simulator that runs the whole protocol in one process so we could test it before the cloud existed. This document covers why I picked the model and training method, which numbers we had to pin down, how I measured them, what came out, and what is still missing.

## 1. The problem from the ML point of view

The coordinator hands out a numbered model version. Each worker downloads it, trains on its own slice of the data for a while, and sends back how far its weights moved. The coordinator merges those updates into the next version. The distributed systems question is what happens when a worker dies, stalls, or sends garbage. The ML question is what that does to the model, and how often the workers need to talk to each other at all.

Our workers are laptops and small cloud VMs talking to the coordinator over HTTPS, so syncing costs real time. Fewer syncs would make every failure cheaper, as long as accuracy holds up.

## 2. Model and training method

### The model

`SmallCNN` (`model.py`) has three convolution blocks (32, 64 and 128 channels, each with ReLU and 2×2 max pooling) followed by a 128-unit hidden layer and a 10-way output. It has about 360K parameters, which is 1.4 MB as float32. It trains on CIFAR-10.

I picked it for four reasons.

1. It has no BatchNorm. BatchNorm keeps running mean and variance buffers that are statistics of each worker's own data, and averaging those across workers does not give you the statistics of the combined data. Without BatchNorm every entry in the model file is a trainable weight, so merging updates is plain arithmetic. That also let the coordinator merge with Python's standard library alone, because the VM has no torch or numpy.
2. It is small enough to ship every round. 1.4 MB down and 1.4 MB up per worker per round is nothing even over a slow connection, so the network cost we study comes from how often we sync rather than from how big the model is.
3. It trains on a CPU. The cloud workers are CPU-only VMs and the laptops vary, so a model that needs a GPU would have meant we could only demo on my machine.
4. It learns enough to show a difference. A single machine gets to 78.6% test accuracy in 8,000 steps, so a few points of damage from failures shows up clearly. A model already near 99% would hide it.

CIFAR-10 has the same appeal: the dataset is standard, ten balanced classes, 50,000 training images, and every worker downloads it itself and computes its own slice from `(num_shards, shard_index, seed)`, so no training data crosses the network.

### The training method: DiLoCo

Each worker runs AdamW (learning rate 0.001, batch size 64, flip and crop augmentation) for H local steps, then sends a pseudo-gradient: the global weights minus its trained weights. The coordinator has two ways to merge those (`aggregate.py`):

- FedAvg (`outer="avg"`): take the sample-weighted mean of the workers' models. With H=1 this is ordinary synchronous data-parallel training.
- DiLoCo (`outer="nesterov"`): treat the averaged pseudo-gradient as a gradient and apply SGD with Nesterov momentum to the global model (learning rate 0.7, momentum 0.9, the paper's defaults).

DiLoCo was designed for workers that sync rarely over slow links, which is our setting. Its outer momentum carries information across rounds, so when a worker drops out for a round the global model keeps moving in the direction it was already going. I implemented both so we could check whether the momentum is worth it.

Because updates are weighted by sample count and the weights are divided by what actually arrived, a round with three workers out of four is still an unbiased step, only a noisier one. That fact is what makes the "drop a dead worker's slice for this round" policy safe. `node-failure-policy.md` has the longer argument.

### Guardrails

Before an update touches the global model, `guardrails.py` rejects it if:

- it contains NaN or Inf,
- its norm is more than 10× the median norm (the median of this round if there are at least three updates, otherwise of the last 50 accepted ones),
- it was trained from an old model version (maximum staleness 0).

After merging, if the round's training loss is non-finite or more than 1.5× the lowest of the last five rounds, the coordinator rolls back to the previous version.

I used a median because a few bad updates cannot drag it upward the way they would drag a mean.

## 3. The numbers we needed

Before the real system could be configured, we needed answers to these:

| Question | Setting it decides | Why it matters |
| --- | --- | --- |
| How many local steps between syncs (H)? | `local_steps` | Sets how many network round trips a run needs and how long each round is exposed to failures |
| FedAvg or DiLoCo? | `outer` | Decides whether the coordinator keeps a momentum file |
| How much accuracy does a given failure rate cost? | `failure_policy = "drop"` | Tells us whether dropping a slice is acceptable or we need same-round reassignment |
| Wait for slow workers or skip them? | straggler deadline | Trade between accuracy and round time |
| Do we need the guardrails at all? | `screen_updates`, `rollback` | They add code to the coordinator; we wanted proof they earn it |
| What does one machine get on its own? | baseline | Without it, the distributed numbers mean nothing |

The norm threshold (10× median) and DiLoCo's outer learning rate and momentum came from the DiLoCo paper and a few quick checks. I did not sweep them.

## 4. How I measured them

The cloud deployment was not ready when the ML code was, so I wrote `simulate.py`: N workers and a coordinator in one process, running the same round logic the real system uses (same `local_train`, same merge, same guardrails, same checkpoint). A seeded schedule (`schedule.py`) decides, for each worker in each round, whether it is fine, down (for 3 rounds), slow (4× slower), or sends a corrupted update (one NaN, or every value multiplied by 1,000). It can also crash the coordinator, which then reloads from its checkpoint.

Every comparison follows the same rules:

- 4 workers, IID data shards, 2,000 local optimizer steps per worker. The per-worker budget is fixed across a sweep, so H=1 and H=500 do exactly the same compute and differ only in how many times they sync.
- 3 seeds per setting (0, 1, 2). Tables report mean ± standard deviation of final test accuracy on the full 10,000-image test set.
- Simulated time charges 0.05 s per local step and 1.0 s per sync. These are assumed values, not measured ones; section 6 covers replacing them.
- Two single-machine references from `baseline.py`: 2,000 steps (same wall-clock as one worker) and 8,000 steps (same total compute as four workers).

`sweep.py all` runs every grid. The full sweep ran on 3 December 2026 on my laptop's RTX 4060, one process per seed, in about 75 minutes. Result files are in `ml/results/`, charts in `ml/figures/`, and `plot.py` regenerates the charts from the result files.

## 5. Results

### Sync interval and merge method

| H (local steps per sync) | Syncs per run | FedAvg | DiLoCo | Simulated time |
| --- | ---: | --- | --- | ---: |
| 1 | 2,000 | 0.735 ± 0.005 | 0.317 ± 0.188 | 2,100 s |
| 10 | 200 | 0.748 ± 0.012 | 0.767 ± 0.005 | 300 s |
| 50 | 40 | 0.742 ± 0.005 | 0.760 ± 0.003 | 140 s |
| 200 | 10 | 0.739 ± 0.002 | 0.734 ± 0.005 | 110 s |
| 500 | 4 | 0.734 ± 0.002 | 0.718 ± 0.003 | 104 s |

Syncing every step is the worst trade on the board. DiLoCo at H=50 syncs 40 times instead of 2,000, finishes in 140 simulated seconds instead of 2,100 (one fifteenth), and ends 2.5 points more accurate than every-step averaging (76.0% vs 73.5%).

DiLoCo is unstable at H=1: one seed fell to 10%, which is chance for ten classes, and the other two stopped near 41-44%. Its outer learning rate and momentum were tuned for large, infrequent updates; at H=1 it stacks a second momentum on top of AdamW's every single step, and that is the likely cause. H=1 should be compared against FedAvg, which is why the coordinator switches to `avg` automatically when `local_steps` is 1. DiLoCo's edge over FedAvg also disappears by H=200.

H=10 is the most accurate setting (76.7%), but it syncs five times as often as H=50 for 0.7 points. I picked H=50 for every remaining experiment and as the coordinator's default.

### Worker failures

DiLoCo, H=50. The failure rate is the chance per worker per round of going down for 3 rounds; the worker then rejoins and pulls the latest model.

| Failure rate | Test accuracy | Average workers per round | Rejoins (3 seeds) |
| --- | --- | ---: | ---: |
| 0% | 0.759 ± 0.005 | 4.00 | 0 |
| 5% | 0.752 ± 0.005 | 3.26 | 27 |
| 10% | 0.736 ± 0.018 | 3.00 | 32 |
| 20% | 0.709 ± 0.013 | 2.55 | 44 |
| 30% | 0.697 ± 0.004 | 2.09 | 48 |

Accuracy drops steadily, about 2 points per 10 percentage points of failure rate, with no cliff. At 30%, half the work is lost on an average round, and the model still beats a single machine given the same 2,000 steps (69.7% vs 69.4%). This is the result that let us keep `failure_policy = "drop"` as the default: losing a slice for a round costs little, and the coordinator does not have to wait for anyone to redo it.

### Stragglers

DiLoCo, H=50, slow workers run 4× slower. Under "skip", the coordinator closes the round at 1.5× the normal round time and leaves the slow worker out.

| Slow rate | Wait: accuracy | Wait: sim time | Skip: accuracy | Skip: sim time | Updates skipped |
| --- | --- | ---: | --- | ---: | ---: |
| 10% | 0.760 ± 0.002 | 243 s | 0.754 ± 0.004 | 157 s | 12-20 of 160 |
| 30% | 0.761 ± 0.005 | 348 s | 0.736 ± 0.009 | 175 s | 42-51 of 160 |

With no stragglers a run takes 140 s. Waiting keeps accuracy flat and costs 73% more time at 10% slow, 148% more at 30%. Skipping costs 0.6 points at 10% and 2.5 points at 30%, and the run stays close to normal length. Neither policy wins outright; it depends on whether you care more about the clock or the last couple of points.

### Guardrails

DiLoCo, H=50, 5% of updates corrupted.

| Screening and rollback | Test accuracy | Corrupt updates | Rejected |
| --- | --- | ---: | ---: |
| On | 0.756 ± 0.004 | 35 (8, 16, 11 per seed) | all 35 |
| Off | 0.100 ± 0.000 | 35 (same schedule) | none |

This is the starkest result in the project. With screening off, all three seeds hit chance accuracy and never recover. Each one collapses in the first round a corrupted update reaches the merge (rounds 2, 5 and 8, counting from 0 as in the demo table below). A single NaN spreads to every weight through the average, and a 1,000× update throws the weights so far that training cannot come back. With screening on, every corrupted update was caught, rollback never had to fire, and accuracy matched the clean run (75.6% vs 75.9%).

### Against one machine

| Setup | Test accuracy |
| --- | --- |
| 1 machine, 2,000 steps (same wall-clock) | 0.694 ± 0.007 |
| 4 workers, DiLoCo H=50, 2,000 steps each | 0.760 ± 0.003 |
| 4 workers, DiLoCo H=10, 2,000 steps each | 0.767 ± 0.005 |
| 1 machine, 8,000 steps (same total compute) | 0.786 ± 0.009 |

Given the same wall-clock time, four workers beat one machine by 6.5 points. Given the same total compute, one machine is 2.6 points ahead of H=50 and 1.9 ahead of H=10. That gap is what splitting the work costs: four workers each running 2,000 steps on a quarter of the data do not add up to one model running 8,000 steps on all of it. You pay it in exchange for finishing four times sooner.

### Everything at once: the simulator demo

`results/demo.json` is a short run with every failure type turned on: 4 workers, 500 steps each, H=50 (10 rounds), 10% failure rate, 10% slow, 10% corrupt, and a coordinator crash before round 5.

| Round | Workers merged | What happened | Accuracy |
| ---: | ---: | --- | ---: |
| 0 | 3 | Worker 3 sent a NaN, rejected | 0.285 |
| 1 | 4 | clean | 0.405 |
| 2 | 4 | clean | 0.444 |
| 3 | 2 | Worker 0 sent a NaN, worker 3 sent an update 925× the median norm, both rejected | 0.466 |
| 4 | 4 | clean | 0.512 |
| 5 | 4 | Coordinator crashed and restarted from its checkpoint | 0.526 |
| 6 | 3 | Worker 1 was slow and got skipped | 0.553 |
| 7 | 4 | clean | 0.579 |
| 8 | 2 | Worker 3 went down; worker 0 sent an update 978× the median, rejected | 0.565 |
| 9 | 3 | Worker 3 still down | 0.601 |

Final test accuracy was 59.4% after 500 steps per worker. The model improved in nine of ten rounds through four rejected updates, a skipped straggler, a dead worker and a coordinator restart. The one dip (round 8) was the round where only two workers made it into the merge.

## 6. Live runs on the real system

The simulator numbers above are complete. Two runs use the real coordinator. The cloud run was a one-round smoke test of the pipeline. The two-laptop run is the training run, with the settings the sweep picked. The procedure is in `ml/LIVE_RUN.md`. I score the saved model versions on my laptop with `ml/evaluate.py`, since the coordinator does not compute test accuracy.

### 6a. Training run: two laptops on the cloud coordinator

The coordinator runs on the private GCP VM behind the HTTPS load balancer. Anwar's laptop and mine are enrolled as workers with mTLS, and each laptop has one of the 2 IID data slices. The run uses H=50 and DiLoCo, the best setting in the sweep. Nothing was killed: this run measures training on real hardware, and the failure behavior is covered by the simulator results in section 5 and the local rehearsal in `ml/LIVE_RUN.md`.

We ran it in two parts. The first 20 rounds took about 1 minute 36 seconds, roughly 5 s per round. Since that was fast, we continued from v20 to v40, so each laptop trained 2,000 steps, the same per-worker budget as the sweep. Restarting the workers between the two parts reset each laptop's inner AdamW state at round 21. The model and the outer momentum carried over, since the coordinator stores them.

| Measurement | Value |
| --- | --- |
| Workers | 2 laptops (one trains on a GPU, one on CPU) |
| Local steps per round (H) | 50 |
| Rounds completed | 20, then continued to `[PLACEHOLDER: 40]` |
| Median step time, Taha / Anwar | `[PLACEHOLDER]` / `[PLACEHOLDER]` |
| Median round time | `[PLACEHOLDER]` (about 5 s from the first 20 rounds) |
| Model download + update upload per round | about 2.9 MB (1.4 MB each way) |
| Test accuracy at v20 (1,000 steps per laptop) | 65.26% |
| Test accuracy at v40 (2,000 steps per laptop) | `[PLACEHOLDER]` |

To check the real system against the simulator, I ran the simulator with the same settings (2 workers, H=50, DiLoCo, seed 0):

| Setup | Steps per worker | Test accuracy |
| --- | --- | --- |
| Real run, two laptops | 1,000 | 65.26% |
| Simulator, 2 workers | 1,000 | 65.54% |
| Real run, two laptops | 2,000 | `[PLACEHOLDER]` |
| Simulator, 2 workers | 2,000 | 72.03% |
| Simulator sweep, 4 workers (3 seeds) | 2,000 | 76.0% |
| One machine (3 seeds) | 2,000 | 69.4% |

At 1,000 steps the real run came within 0.3 points of the simulator. The coordinator, the network and the mTLS layer change how long a round takes, not what the model learns, so the simulator's accuracy results should carry over to the deployed system. The 4-worker sweep number is higher because each round covers twice as much data.

### 6b. Pipeline smoke test: full cloud

The setup is the same private coordinator VM with two private CPU worker VMs (`training-worker-a`, `training-worker-b`), both enrolled automatically, with state in Cloud Storage. This run checked that every piece connects. It was not a training run: each worker took one optimizer step, so the model saw 128 images.

| Measurement | Value |
| --- | --- |
| Workers | 2 cloud CPU VMs (e2-standard-4), 2 IID slices |
| Local steps per round (H) | 1 (FedAvg) |
| Rounds completed | 1 |
| Both slices merged, `v1.safetensors` saved | yes |
| Time from first task request to final result | about 10 s |
| Test accuracy of v1 | `[PLACEHOLDER]` (expected near 10%, chance level, after one step) |
| Worker stopped / coordinator restarted | not part of this run |

The measured round time matters beyond the demo. Every simulated time in section 5 assumes 1 second per sync and 0.05 s per step. With the real values from the two-laptop run, I can rerun the sync sweep with `--comm-time` and `--step-time` set to them and see whether H=50 is still the right choice on actual hardware.

## 7. Discussion

The main finding is that rare syncing costs almost nothing in accuracy and saves almost all of the communication. DiLoCo at H=50 does 40 syncs where synchronous training does 2,000, and it ends more accurate. That matters for fault tolerance as much as speed: with fewer rounds there are fewer chances for a failure to land mid-round, and a lost round throws away 50 steps of one worker's work rather than forcing everyone to stop.

Losing workers costs less than I expected. Weighting by the updates that actually arrived keeps every merge an unbiased step, so a dropped worker makes training noisier without pushing it in a wrong direction. At a 30% failure rate, when the average round merges only about two of the four updates, the model still finishes ahead of a single machine run for the same time. That gave Anwar and me a data-backed answer to the policy argument in `node-failure-policy.md`: drop the slice and keep going.

Bad data is the opposite. A single corrupted update, out of the 160 a run produces, destroyed the model in every seed. In this system, losing a worker costs a couple of points while letting one bad update through costs the whole run. The screening class is about 40 lines of code on the coordinator and it caught all 35 corrupted updates. I think it is the most useful piece of the ML side.

Stragglers do not have a single right answer. Waiting keeps accuracy and costs time; skipping keeps time and costs accuracy once stragglers get common. In the real system Anwar's progress timeout plays the role of the deadline, and it should be set from measured step times, which is one more reason the live numbers matter.

There are limits to all of this.

- The simulator's timing model is an assumption. Real step times on CPU VMs will be much slower than 0.05 s, and real sync time includes TLS handshakes and file transfers. The accuracy results do not depend on timing, but the time comparisons do.
- The data is IID. Each worker's slice looks like the whole dataset. With skewed slices (the code supports Dirichlet splits) a dropped worker removes some classes from that round, and the cost of failures would probably go up. I did not run that grid.
- Four workers and a 360K-parameter model on CIFAR-10 is small. DiLoCo's paper works at language-model scale; I am showing the same behavior holds in miniature, not that our numbers carry over.
- The norm threshold, rollback threshold and DiLoCo's outer settings were not tuned. They worked, but I cannot say they are the best values.
- Three seeds is enough to see the large effects (guardrails, H=1 vs H=50, failure trend) and too few to rank close settings like H=10 against H=50 with confidence.

If there were another month, I would fill the live tables, rerun the sync sweep with measured timing, run the failure grid with non-IID data, and compare against PyTorch DDP or torchft as a reference for what a production framework gets on the same hardware.

## Reproducing

From `ml/`:

    python -m unittest test_ml.py            # unit tests, ~15 s, no download
    python baseline.py --steps 2000          # single-machine reference
    python sweep.py all                      # every grid, 3 seeds
    python plot.py                           # charts into figures/
    python simulate.py --workers 4 --total-steps 500 --local-steps 50 --fail-rate 0.1 --slow-rate 0.1 --corrupt-rate 0.1 --coordinator-crashes 5 --eval-every 1 --checkpoint-path results/demo_ckpt.pt --out results/demo.json
