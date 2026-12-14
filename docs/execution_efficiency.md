# Admission, worker lifetime and publication

The runtime admits work using both its remaining allocation bound and the
objects that still own data. A completed computation does not necessarily
release a mapping, a queued result, or a GPU input. These rules preserve current
scientific processing while reducing unnecessary retained capacity and work.

## PTA phases and submission

`--pipeline_depth` caps prepared/rendering volume overlap. Raw lookahead is
admitted separately, including at depth one. The host ledger uses one initial
physical/cgroup headroom sample and a 70% overlap allowance. It replaces raw
decode estimates with preparation bounds and then unique prepared backings.
Unknown or oversized phases run without another volume rather than permanently
reducing the entire run's depth. Input options, decoder buffers, phase payloads,
overlay buffers and reachable spherical direction caches contribute to bounds.
This is an admission ledger, not a measurement of RSS or a promise that arbitrary
inputs fit physical RAM.

The previous depth decision remains the numerical preprocessing policy: changing
overlap alone must not silently switch a volume between CPU and GPU preprocessing.
Volume order and augmentation seed identities remain fixed. Worker mapping fences
acknowledge retirement even on idle ranks; closing a parent handle alone does not
return credit while a child still maps the backing.

Input futures and render/classification submission use bounded windows. Large
render phases use a temporary ordering index rather than constructing all task
objects at once. The original candidate records and an indivisible source-frame
envelope can still be large. Completions return submission credit through the
result pump, and failures settle active workers before input backing is removed.
Automatic JPEG fallback restores frame zero to the selected OpenCV result after
a partially completed device decode.

## TTA retained memory and detector outputs

Sealed packed products can return capacity they can no longer consume while
retaining the pages required by active readers. Redistribution uses an exact
registered backing identity and preparation-generation checks. Independent tile
backings can retire separately. Proven-empty or already-encoded D1 blocks use
their actual growth bound, and CPU input prefetch is capped by reachable queued
packets and builders. Unverifiable or detached ownership remains conservatively
charged. Workers do not wait for a speculative future grant.

OpenVINO installs one callback per runner and reuses a bounded output-consumer
pool across an augmentation task. Each pass retains a completion fence, copied
request-owned tensors and inverse-replay owners. Delayed callbacks cannot write
into another pass's targets.

Private TensorRT slots may lend their head and prototype buffers to Retina
decoding. Slot reuse waits for all registered reader streams, including late
sibling processing and early generator close. Generic mutable bindings keep
their snapshots. A generic fixed-shape batch can postprocess a contiguous prefix
of mapped observations together, including valid Azimuthal seams; model input
shape and filler ordinals are unchanged.

PTA unlabeled identity masks retain private scalar-zero backing through
asynchronous publication. Mutable external policy output still gets an owned
snapshot. A later operation requiring dense storage funds that materialization.

## Review publication

For eligible mixed projected unions, native contributions stay packed while
reduced groups with center-nearest restoration are gathered into the same
packed source grid. A group with area filtering, incompatible backing, high
projected crop cost or insufficient workspace uses the existing grouped
restore. That path keeps its original OR-before-resize order and recounts
after the last restore. The `tta.preprojected_union.restore_groups` gauge
records the choice. Cropped terminal packing separately uses bounded,
verified metadata where the producer can still prove foreground support.
Unknown or invalidated planes are scanned in full.

On Linux with disk-backed scratch the publication planner charges whole
memory pages while keeping exact file growth limits. Only unreachable future
growth returns to the pool on seal. The unrecoverable part still belongs to
readers. The planner can reserve a bounded remainder for waiting layers when
it does not compete with tile journals. An unfunded claim takes the disk
path immediately. Memory-backed scratch bypasses this plan.

Packed sibling writers submit adjacent records under both a byte budget and
a record limit. Small or oversized records can go straight to the writer.
`rank_commit_appends`, `rank_commit_batched_appends` and
`rank_commit_batched_records` describe the actual append workload.
Job-private handoffs use close and atomic replacement before publication.
Only the complete stored ZIP authorizes adoption of projected siblings.
The old per-cutoff JSON sidecars are no longer used. Output manifests, final
archives and other requested artifacts retain their durability guarantees.

Sweep children seal their existing packed CVOL layer stores. The family writer
authenticates each accepted contribution and builds the final SQLite archive
directly, in bounded background work, without first creating a complete private
SQLite archive for every cutoff. Private seals and CVOLs live under ephemeral
work storage. Final archives retain exclusive durable publication and the current
reader/editing format. Already published outputs survive later failures.

The archive writer retile-packs borrowed rows directly, masking unused tail bits
before shifting, counting and forming overview data. Crop origins, absent versus
empty layers, extents and native overview semantics remain explicit. Streaming
reads hash the bytes actually consumed and keep owned buffers alive through
compression. Native overview contents are validated before final promotion.

## Independent work and completion

LTA drains ready completion receipts before applying outstanding-work timeouts.
Within a sealed frontier wave, a measured extra-artifact allowance can permit a
worker to receive another independent task while the prior result is reduced.
Other retained files remain charged until wave cleanup. Dependent frontiers keep
their barrier. Tiled graph expansion can overlap worker startup only after the
required input and seed checks.

After PTA's deterministic retention/trim decisions, independent binary-video
groups can encode concurrently under aggregate CPU and mask-buffer limits.
Video and sequence staging are flushed before installation, and handled failure
of the sequence replacement restores the previous video. Two flat filenames do
not constitute one atomic snapshot under concurrent observation or sudden power
loss. Run completion still waits for every requested group to settle.

These mechanisms do not select a different detector batch or engine. Batch-size
throughput and scientific-output comparisons are separate from admission and
ownership changes.
