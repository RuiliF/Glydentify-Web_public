# Using Glydentify-Web

How to run a prediction and an evidence verification, and how to read the
results. File formats are in [Outputs](outputs.md).

**Out-of-distribution warning.** As soon as a sequence is entered, the input
panel shows its highest identity to the selected fold's training set. It is a
caution, not a gate: a prediction is still produced.

- ≥ 95%: near-identical to a training example; closer to recall than generalisation.
- ≥ 70%: a close relative is in the training set.
- ≥ 40%: a moderate homolog.
- Lower, or no hit: out of distribution, and possibly not a glycosyltransferase.

**Evidence keys.** Each evidence verification has a key, shown in the panel.
Runs are queued (one at a time by default), and a key can be used before the run
finishes: paste it into the panel, open the page with `?evidence=<key>`, or call
`GET /api/evidence/<key>` and `GET /api/evidence/<key>/download/<artifact>`.

**GPU memory.** No CUDA context is created until the first prediction. A loaded
model is released after `GLYDENTIFY_MODEL_IDLE_TIMEOUT` seconds unused (default
900); reloading takes a few seconds. An idle server keeps about 0.5 GB for the
CUDA context.

**Stored data.** Jobs and evidence results are written to `data/` (or
`GLYDENTIFY_DATA_DIR`). Everything there is a cache and safe to delete. Evidence
results are reused for the same query unless `force_refresh` is requested.

---

[Documentation index](README.md) · [Repository root](../README.md)
