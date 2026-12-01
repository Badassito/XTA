# PTA curved planar reformation

`--enable_cpr` adds straightened cross-section views from a fully labeled PTA
volume. Each output frame is perpendicular to the local centerline tangent: a
tube produces a circular foreground cross-section. The centerline passes through
the geometric center of each square parent patch: the central pixel for odd
sizes, or between the four central pixels for even sizes. Ordinary PTA tiles
crop that parent and do not recenter it.

```text
python -m XTA --mode pta --input DATASET --enable_cpr --imgsz 2048 --save images labels
```

CPR runs after native-mask preprocessing and cubic resizing. The refined
centerline seeds form a polyline that is smoothed with a Gaussian of half the
median seed spacing (endpoints fixed) and resampled at approximately one
processing voxel of smoothed arc length, so planes turn gradually instead of at
seed vertices; seeds already at most one voxel apart are used unsmoothed. The
parent plane samples one processing voxel per pixel in both directions. For CPR,
`--imgsz 2048` directly samples a 2048-by-2048 patch centered on the centerline;
there is no oversized full-volume parent to downsample. Samples outside the
processing volume are zero. The patch is allowed to omit distant parts of the
volume. With `--imgsz 0`, its side defaults to the largest processing-volume
dimension, still at one voxel per pixel. Explicit tile output resizing keeps
the usual PTA behavior and can change tile pixel spacing. Intensities use
trilinear sampling and categorical labels use nearest sampling; oblique planes
therefore interpolate between voxel centers while preserving the sampling pitch.

CPR applies a categorical fold guard by default. It removes label
pixels whose minimum signed Jacobian is at most 0.05 in either adjacent
interpolated pair of CPR planes. The guard checks the entire interval between
planes, including an interior minimum, using the distance between adjacent
sampled centerline points for spacing. It also clears annotation coverage when a separate
coverage mask is present. Intensities and the requested patch size are unchanged.
The view manifest records the selected rule and its geometry digest.

Use `--no-cpr_mask_folds` only when the legacy unmasked labels are needed for a
comparison. CPU and CUDA numerical checks cover adjacent-plane folds;
representative labeled-scan quality remains to be qualified. Distant
parts of a centerline can still overlap even when every adjacent interval has
positive orientation, so this option does not establish global injectivity.

The implementation reuses TTA's current embedded exact-EDT medial-ridge
centerline extraction, separately for connected objects and their returned
branches. It does not require VMTK. Extraction uses a block-maximum raster bounded
to 256 voxels per axis, preserving foreground that simple striding would miss.
Parallel transport keeps the perpendicular plane axes continuous along curves.
Coarse centerline seeds are refined against bounded perpendicular planes from
the original processing mask so block pooling does not shift a thin tube away
from the parent image center. Temporary geometry planes fill enclosed holes for
centering; the original mask and rendered categorical holes are preserved.
Branch ends are trimmed to the first and last seeds whose perpendicular plane
meets foreground, seeds closer than one voxel are merged, and seeds that would
turn the centerline by more than 90 degrees are dropped.
One plane is rendered at a time, without allocating a dense straightened volume.

Centerline extraction remains a CPU preparation step after requested 3D void
filling, Gaussian preprocessing and cubic resizing. The parent first plans and
enumerates the other views. When their originals are classified on the CUDA
owners (GPU offline execution), extraction runs on a background thread while
the parent waits for that classification; otherwise it runs inline, because
beside other parent work the mostly GIL-bound extraction gains nothing. CPR
plans are then appended after every other plan, as before, so plan order,
fraction selection, candidate identities and outputs are unchanged; only CPR
jobs are classified after extraction. An extraction error still fails the
volume, and an extraction that already failed is reported ahead of a GPU
classification error. Any other error stops a running extraction at its next
block, component or branch and joins its thread before the volume's arrays are
released.

Telemetry: `pta.prepare.cpr_extract` times the extraction and
`pta.prepare.cpr_wait` the part left exposed after the overlap; both sit outside
`pta.prepare` on every route, so `pta.prepare` alone is no longer comparable with
runs before this change. A CPR volume classified on the CUDA owners makes two
classification calls (the other views, then CPR), so the last-value
`pta.classification.gpu` gauge shows only the CPR call; use the
`pta.classify.originals.dispatch` gauge for per-volume totals. For GPU offline execution, CPR intensity, categorical
masks and annotation coverage use a resident CUDA sampler when the source volumes
are admitted. CPR reuses the ordinary view renderer's source allocation and the
categorical volume owner; it does not upload another cube for each branch or frame.
Outputs stay on the GPU through policy and publication. Native parents and affine
address maps are bounded caches, retired with their source volume.

The CUDA sampler uses the CPU coordinate and zero-border rules. Categorical
samples preserve nearest-neighbor labels. Native-T intensity follows the existing
GPU renderer's virtual gray8 processing grid: integer processing voxels are
interpolated and quantized before CPR's trilinear sampling. This can introduce
small intensity rounding differences from an OpenCV-materialized CPU cube; masks
use the actual processing-grid raster. Nonidentity categorical affine transforms
use cached OpenCV-derived address maps to preserve backend-specific tie behavior.
Native 2048-pixel parents use the identity path and need no affine-map setup.

`YOLO_TTA_PTA_GPU_CPR_RENDER=0` disables CPR CUDA rendering. Unavailable CUDA or
insufficient resident-source capacity retains CPU reslicing with a diagnostic.
CPR tasks remain distributed among ordinary view tasks, so CPU fallback can
overlap other GPU work. Each selected GPU has its own rendering owner; GPUs do
not pool VRAM. Runtime logs and telemetry report actual CPR CUDA use or fallback.
Frame ownership, candidate identities and within-family ordering are preserved.
Centerline extraction is not overlapped with the same volume's rendering.

When `--enable_2D_hole_fill` is requested, the native orthogonal-plane closure
runs before 3D void filling and CPR extraction. Foreground-anchor preservation
only restores a mapped slice that has become entirely empty; it no longer
expands a square around an already surviving boundary pixel.

`--fraction` applies to CPR through the same deterministic frame/tile candidate
selection as other views, before classification and rendering. It does not reduce
input loading, preprocessing, or centerline extraction. A small fraction can
select no full parent from a short branch. A selected tile still uses its parent
frame's render, shared with other selected items from that frame.

Unlabeled volumes, source sequences with numeric gaps, and partial volumes
without `--force` cannot establish a complete labeled centerline and skip CPR
with a diagnostic. Empty masks produce no CPR views. Components without a usable
tubular centerline are reported and omitted. Very thin structures below the
coarse extraction resolution and broad sheets may not yield usable branches.
Per-view manifest records include the extraction backend, centerline geometry
hash, sample spacing, centering, and sampling policy.
