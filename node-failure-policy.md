# Handling a Dead Worker: Drop-and-Requeue vs. Same-Cycle Reassignment

**Recommendation:** drop the dead worker for that cycle and put its shard back in the queue (Taha's approach). Anwar's reassignment idea can work too, but only in a modified form.

## Does it matter how many workers contribute in a cycle?

For correctness, not really. Each worker's gradient is an estimate of the true gradient on its slice of data. Averaging 3 of them instead of 4 still gives an unbiased estimate. The batch is smaller for that one step, so the estimate is a bit noisier, and one slightly noisier step won't hurt SGD.

The one thing to get right: **divide by the number of gradients actually received, not by 4.** Summing 3 gradients and dividing by 4 makes that step about 25% too small. If shards can differ in size, weight each gradient by its sample count instead.

There's published support for this. Chen et al., *Revisiting Distributed Synchronous SGD* (2016), runs extra "backup" workers on purpose and throws away the slowest gradients every step. Training is fine. Elastic training tools like TorchElastic and Horovod Elastic also let the worker count change between steps.

## The problem with reassigning in the same cycle

If one survivor redoes the whole dead shard after the others finish, the step takes about twice as long. The coordinator also has to wait out the failure-detection timeout first. Meanwhile the other two workers sit idle. That's a lot of latency just to keep the batch size at exactly 4 shards.

There is a better version of the idea: **split the dead shard across all survivors**, so each does about 1/3 extra. Nobody sits idle and the step takes about 1.33× as long instead of 2×. What that buys is a fixed batch size and an update identical to a run with no failure, which helps with reproducibility. The timeout still has to be paid.

## Proposed design

1. Tag every assignment with `(step_id, shard_id)`.
2. When a worker times out, the coordinator averages whatever arrived and moves the dead worker's `shard_id` back into the pending queue for a later step. Nothing in the dataset gets forgotten, so each epoch still sees every sample once.
3. **Reject stale gradients.** A worker that was only slow, not dead, might report late. If its `step_id` doesn't match the current step, discard it. Otherwise that shard gets counted twice and the gradient is computed against old weights.
4. When a worker comes back, it pulls the latest weights before it gets any work. It rejoins at the next step boundary, never in the middle of a step.

## Experiment for the reflection

Implement both policies (drop-and-requeue and split-across-survivors), kill a worker partway through training, and compare step time and the loss curve. The expectation is that the loss curves look almost the same while the step times differ, which would answer the question with data.
