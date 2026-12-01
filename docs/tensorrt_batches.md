# TensorRT batches

TTA can use a fixed-spatial segmentation engine whose batch dimension varies
within an exported optimization profile. For example, a profile with minimum
1, optimum 8 and maximum 16 admits configured batches 1, 3, 8, 11 or 16.
The network's channels and spatial size must still match the input contract.

The local validation exporter accepts `--max-batch` and `--opt-batch`:

```text
python -B tools/export_local_trt_engine.py --model ../Scratch/Data/TTA/best.pt --output-dir ../Scratch/Experiments/batch-validation/engine --imgsz 256 --max-batch 16 --opt-batch 8
```

The helper writes a new engine and ONNX graph and refuses to overwrite existing
artifacts. TensorRT 10 uses FP16 builder tactics. TensorRT 11 uses the optional
NVIDIA ModelOpt ONNX package (`nvidia-modelopt[onnx]>=0.44`) through the
Ultralytics mixed-precision converter. The converted graph keeps FP32 input,
head and prototype bindings and records the graph digest in the engine receipt.
Add `--also-static-batch 8 --also-static-batch 1` to a dynamic export to
build fixed-B8 and fixed-B1 engines from the identical precision graph.
Each requested size must be distinct and within the profile. Export the production spatial size
on the intended GPU/runtime and verify its memory requirements.
The helper expects a non-end-to-end instance-segmentation head and prototype
pair; it does not convert a semantic checkpoint into an instance checkpoint.

Use the engine with the existing `--batch gpu:N` option. `--max-batch 1`
re-exports a static batch-one engine using the previous filename convention;
run it with `--batch gpu:1`. Existing static batch-one engines remain supported.
Higher batches can select different floating-point kernels. Compare the
resulting masks for the intended dataset when choosing a batch size.
The existing Azimuthal seam-extension inventory also depends on the configured
batch and task window. The accelerated route preserves that inventory at the
same batch; this does not establish identical observations between batch one
and batch eight.

A fixed batch-eight engine requires `--batch gpu:8`; the ordinary CLI default
does not infer a larger batch from the engine. Moving between Cartesian, tilted,
Azimuthal, Radial and Spherical views does not change that requested batch to
one. An unavailable fast path changes the processing route while retaining the
configured detector batch. Channel count and network spatial dimensions must
also match the engine.

Short source chunks are valid. With three real slices and a static batch-eight
engine, inference still executes eight rows, then excludes ordinary filler from
published results. A dynamic engine can execute the smaller batch if its profile
admits it. Real Azimuthal seam observations retain their separate destinations.
Backprojection's voxel/slab chunk sizes are independent of the inference batch;
their being smaller than eight is not an error. These cases are handled without
depending on GPU memory exhaustion. Larger batches still require more inference
workspace, so choose a batch that fits the intended GPU and full workload.

Batch support does not imply a whole-run speedup. Compare the intended spatial
size and all selected views, including confidence-sweep assembly. The legacy
Cartesian D1 bundle still requires batch one; larger batches can produce reduced
Cartesian stores. Mixed cutoff assembly keeps source-grid physical groups packed
and restores the remaining groups with their existing resize rules, then counts
the completed union. Its telemetry records `mixed_packed_union_count`; an all-native
packed union retains `packed_union_expansion`. Changing the engine export, source
snapshot or scheduling overrides at the same time prevents attributing the entire
timing difference to batch size alone.

For admitted resident inputs, two fixed-address private contexts can capture
the configured full batch. A shorter dynamic tail uses the already-existing
backend context after outstanding readers are fenced, with checked shapes,
bindings, storage and execution status. A profile minimum or a static engine
can require filler rows. Real wrapped or mirrored Azimuthal observations are
always retained; synthetic repeats outside the observation inventory are not
published. The contexts and their buffers retire only after their consumers
finish. Unsupported graph or layout cases retain the compatible eager route.

The native batch decoder keeps separate mask, confidence and prediction-count
results for each observation. Eligible confidence sweeps use those shared raw
outputs for each cutoff, including full-frame seam ordinals. Unsupported tiled
seams, cleanup, augmentation, replay and backend combinations keep their existing
fallbacks. Radial batch ownership is independent from the legacy Cartesian
batch-one topology defaults. See [confidence sweeps](confidence_sweeps.md).

On older binding-index adapters, dynamically growing outputs can invalidate
cached addresses. The exporter therefore reserves the supported maximum at
the optimization batch for those adapters. Externally supplied dynamic engines
are checked against their actual storage before execution. An unverified
profile/layout receives a diagnostic instead of an unsafe enqueue.

Existing ring, graph, native-family and persistence environment overrides still
apply. Runtime `trt_batch` telemetry distinguishes rendered observations,
executed rows, full-batch graph forwards and short-tail forwards; do not count
padded rows as extra observations or add overlapping stage times as savings.
