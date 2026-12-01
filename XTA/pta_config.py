"""Dependency-light configuration for the unified PTA mode.

Geometry token validation reuses the current TTA grammar, while mode-specific
defaults and output semantics remain here.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

from .config import (
    ChannelFormat,
    AzimuthalViewRequest,
    RadialViewRequest,
    SphericalViewRequest,
    TiltedViewGroup,
    resolve_cartesian_views,
    resolve_channel_format,
    resolve_azimuthal_view_requests,
    resolve_radial_view_requests,
    parse_radial_min_radius,
    resolve_spherical_view_requests,
    parse_spherical_min_radius,
    resolve_tilted_view_groups,
)
from .unification.tiles import TileConfig, resolve_tile_groups


PTA_SAVE_OPTION_TOKENS: Tuple[str, ...] = (
    "images",
    "labels",
    "binary",
    "semantic",
    "nrrd",
    "overlay",
    "voxel_volume",
    "summary",
)


@dataclass(frozen=True)
class PtaSaveRequest:
    """Resolved PTA publication and diagnostic outputs."""

    tokens: Tuple[str, ...] = ()

    def enabled(self, token: str) -> bool:
        return str(token) in self.tokens


@dataclass(frozen=True)
class PreprocessingRequest:
    """Resolved PTA operations that run before physical view generation."""

    gaussian_smoothing_enabled: bool = False
    gaussian_sigma: float = 3.0
    gaussian_passes: int = 1
    enable_3d_void_fill: bool = False
    enable_2d_hole_fill: bool = False


TileRequest = TileConfig


@dataclass(frozen=True)
class PtaConfig:
    """Strict, fully resolved PTA configuration."""

    args: argparse.Namespace
    channel_format: ChannelFormat
    preprocessing: PreprocessingRequest
    save: PtaSaveRequest
    cartesian_views: Tuple[str, ...]
    azimuthal_requests: Tuple[AzimuthalViewRequest, ...]
    tilted_groups: Tuple[TiltedViewGroup, ...]
    tiles: Tuple[TileRequest, ...]
    device_ids: Optional[Tuple[int, ...]]
    requested_output_format: str
    effective_output_format: str
    radial_requests: Tuple[RadialViewRequest, ...] = ()
    spherical_requests: Tuple[SphericalViewRequest, ...] = ()
    enable_cpr: bool = False

    @property
    def has_physical_views(self) -> bool:
        if self.cartesian_views or self.tilted_groups or self.enable_cpr:
            return True
        tilted_bases = {
            str(view)
            for group in self.tilted_groups
            for view in group.views
        }
        return any(
            not str(request.view).startswith("tilted_")
            or str(request.view)[len("tilted_") :] in tilted_bases
            for request in (*self.azimuthal_requests, *self.radial_requests, *self.spherical_requests)
        )


def parse_output_image_format(value: str) -> str:
    """Normalize ordinary formats and explicit GPU encoder selectors."""

    token = str(value).strip().lower().lstrip(".")
    aliases = {
        "png": "png",
        "jpg": "jpg",
        "jpeg": "jpg",
        "tif": "tif",
        "tiff": "tif",
        "nvjpeg": "nvjpeg",
        "nvtiff": "nvtiff",
    }
    try:
        return aliases[token]
    except KeyError as exc:
        raise argparse.ArgumentTypeError(
            "--output_format must be one of png, jpg/jpeg, tif/tiff, nvjpeg, or nvtiff"
        ) from exc


class _SingleOccurrenceAction(argparse.Action):
    """Reject repeated scalar flags instead of silently accepting the last one."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:  # type: ignore[no-untyped-def]
        seen = getattr(namespace, "_single_occurrence_options", None)
        if seen is None:
            seen = namespace._single_occurrence_options = set()
        if self.dest in seen:
            raise argparse.ArgumentError(
                self,
                f"{option_string or self.option_strings[0]} may be provided only once",
            )
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


def _token_list(values: Sequence[str] | str | None) -> list[str]:
    if values is None:
        return []
    raw_values = [values] if isinstance(values, str) else list(values)
    tokens: list[str] = []
    for raw in raw_values:
        tokens.extend(part for part in re.split(r"[,\s]+", str(raw).strip()) if part)
    return tokens


def resolve_pta_save_request(values: Sequence[str] | str | None) -> PtaSaveRequest:
    tokens: list[str] = []
    valid = set(PTA_SAVE_OPTION_TOKENS)
    for raw in _token_list(values):
        token = str(raw).lower()
        if token not in valid:
            expected = ", ".join(PTA_SAVE_OPTION_TOKENS)
            raise ValueError(
                f"--save values for PTA must be one or more of: {expected}; got {raw!r}"
            )
        if token in tokens:
            raise ValueError(f"--save contains duplicate PTA output {token!r}")
        tokens.append(token)
    return PtaSaveRequest(tokens=tuple(tokens))


def resolve_preprocessing_options(
    values: Sequence[str] | str | None,
) -> PreprocessingRequest:
    """Resolve optional native-mask void filling and Gaussian smoothing.

    Absence disables smoothing. Once selected, omitted slots use the current
    TTA defaults of sigma 3 and one pass.
    """

    tokens = _token_list(values)
    if not tokens:
        return PreprocessingRequest()
    seen: set[str] = set()
    gaussian_token: Optional[str] = None
    for raw in tokens:
        operation = raw.split(":", 1)[0].lower()
        if operation not in {"3d_void_fill", "gaussian_smoothing"}:
            raise ValueError(
                "--preprocessing accepts only 3d_void_fill and "
                "gaussian_smoothing[:STANDARD_DEVIATION][:SMOOTHING_PASSES]"
            )
        if operation in seen:
            raise ValueError(f"--preprocessing accepts {operation} at most once")
        seen.add(operation)
        if operation == "3d_void_fill":
            if ":" in raw:
                raise ValueError("--preprocessing 3d_void_fill does not accept parameters")
        else:
            gaussian_token = raw

    if gaussian_token is None:
        return PreprocessingRequest(enable_3d_void_fill=True)

    raw = gaussian_token
    slots = [part.strip() for part in str(raw).split(":")]
    if slots[0].lower() != "gaussian_smoothing":
        raise ValueError(
            "--preprocessing accepts only "
            "gaussian_smoothing[:STANDARD_DEVIATION][:SMOOTHING_PASSES]"
        )
    if len(slots) > 3:
        raise ValueError(
            f"--preprocessing {raw!r} must use "
            "gaussian_smoothing[:STANDARD_DEVIATION][:SMOOTHING_PASSES]"
        )
    try:
        sigma = float(slots[1]) if len(slots) >= 2 and slots[1] else 3.0
        passes = int(slots[2]) if len(slots) >= 3 and slots[2] else 1
    except Exception as exc:
        raise ValueError(f"--preprocessing {raw!r} has invalid Gaussian parameters") from exc
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(
            "--preprocessing gaussian_smoothing requires STANDARD_DEVIATION > 0"
        )
    if passes < 1:
        raise ValueError(
            "--preprocessing gaussian_smoothing requires SMOOTHING_PASSES >= 1"
        )
    return PreprocessingRequest(
        gaussian_smoothing_enabled=True,
        gaussian_sigma=float(sigma),
        gaussian_passes=int(passes),
        enable_3d_void_fill="3d_void_fill" in seen,
    )


def resolve_tile_requests(values: Sequence[str] | str | None) -> Tuple[TileRequest, ...]:
    """Resolve the exact TTA TILE_SIZE:TILE_STRIDE grammar."""
    return tuple(resolve_tile_groups(values))


def resolve_pta_device_ids(
    values: Sequence[str] | str | None,
) -> Optional[Tuple[int, ...]]:
    """Resolve optional logical CUDA indexes without inventing a default.

    ``None`` deliberately means every CUDA-visible device, preserving PTA's
    existing behavior when ``--device`` is omitted.  An explicit value selects
    a stable, de-duplicated subset of the inherited logical CUDA indexes.
    """

    if values is None:
        return None
    resolved: list[int] = []
    for raw in _token_list(values):
        token = str(raw).strip().lower()
        if token.startswith("gpu:") or token.startswith("cuda:"):
            token = token.split(":", 1)[1].strip()
        if not token.isdigit():
            raise ValueError(
                "--device accepts non-negative logical CUDA indexes, for example "
                "--device 0 or --device 0,2"
            )
        device_id = int(token)
        if device_id not in resolved:
            resolved.append(device_id)
    if not resolved:
        raise ValueError("--device must select at least one logical CUDA index")
    return tuple(resolved)


def build_pta_argparser(*, prog: Optional[str] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Unified pretraining augmentation and dataset generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--input", required=True, nargs="+",
        metavar="DIR", help="One or more PTA input directories, processed in argument order",
    )
    parser.add_argument("--output", default=None, help="Output directory")
    parser.add_argument(
        "--device",
        nargs="+",
        default=None,
        metavar="GPU_INDEXES",
        help=(
            "Logical CUDA indexes into CUDA_VISIBLE_DEVICES. Omit this option to use "
            "all visible GPUs; use values such as 0, 0,2, or cuda:0 cuda:2 to select a subset"
        ),
    )
    parser.add_argument(
        "--imgsz",
        default=0,
        type=int,
        help=("Square emitted raster size; CPR directly samples a same-sized patch at one "
              "processing voxel per pixel. 0 preserves native view size; for CPR, "
              "0 uses the largest processing-volume dimension"),
    )
    parser.add_argument(
        "--output_format",
        default="png",
        type=parse_output_image_format,
        metavar="{png,jpg,jpeg,tif,tiff,nvjpeg,nvtiff}",
        help=(
            "JPEG/TIFF use CPU encoding; nvJPEG/nvTIFF select strict GPU encoding "
            "with a GPU augmentation policy and --augmentation_execution offline"
        ),
    )
    parser.add_argument(
        "--channel_format",
        default="gray",
        action=_SingleOccurrenceAction,
        metavar="{gray,RGB,CxSy}",
        help=(
            "Exactly one channel layout. PTA emits ascending and reversed custom "
            "channel orders when those layouts are distinct"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Apply full-volume eligibility rules to partial inputs and allow NRRD "
            "label resizing within 3 voxels per axis, inclusive. Contiguous volumes "
            "use nearest-neighbor XYZ resizing. 2D inputs resize XY while preserving "
            "known slice correspondence. Resized axes must cover the same field of view"
        ),
    )
    parser.add_argument(
        "--nrrd_z_start_index",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "With --force, assert that NRRD plane 0 maps to this encoded image "
            "slice index or zero-based video frame, with consecutive planes one "
            "slice apart. Applies to every paired NRRD in the run and limits "
            "processing to matched transverse slices"
        ),
    )
    parser.add_argument(
        "--task", default="segment", choices=("segment", "semantic"),
        help="YOLO segmentation task used for dataset publication",
    )
    parser.add_argument(
        "--enable_2D_hole_fill", action="store_true",
        help=("Fill holes in orthogonal native-mask slices, backproject the closure, "
              "then fill 3D voids before normal PTA view generation"),
    )
    parser.add_argument(
        "--cpr_mask_folds", action=argparse.BooleanOptionalAction, default=True,
        help="Exclude categorical pixels where either adjacent interpolated CPR segment has a minimum signed Jacobian at or below 0.05.",
    )
    parser.add_argument(
        "--enable_cpr", action="store_true",
        help=("Generate curved planar reformations centered on extracted centerlines, "
              "sampled at approximately one post-cubic-resize voxel per pixel; "
              "an input directory's pta_input_options.json may override it"),
    )
    parser.add_argument(
        "--preprocessing",
        nargs="+",
        default=None,
        metavar="OPERATION[:PARAMETERS]",
        help=(
            "Native-mask operations before geometry: 3d_void_fill, then "
            "gaussian_smoothing[:STANDARD_DEVIATION][:SMOOTHING_PASSES]; "
            "each may appear once"
        ),
    )
    parser.add_argument(
        "--save",
        nargs="+",
        default=None,
        metavar="OUTPUT",
        help=(
            "PTA outputs: images, labels, semantic (class-index PNG masks), "
            "binary (mask TIFFs and lossless MKVs), "
            "nrrd, overlay, voxel_volume, summary. "
            "The normal dataset publication is --save images labels"
        ),
    )
    parser.add_argument("--train_split", default=None, type=float)
    parser.add_argument(
        "--split_method",
        default=None,
        choices=("volume", "view", "slice"),
    )
    parser.add_argument("--background_percent", default=1.0, type=float)
    parser.add_argument(
        "--fraction", default=1.0, type=float,
        help=("Deterministic fraction of original frame/tile candidates selected before classification "
              "and rendering (0 < fraction <= 1); an input directory's pta_input_options.json may override it"),
    )

    from .tta_augmentation_config import add_augmentation_arguments
    add_augmentation_arguments(parser)
    parser.add_argument(
        "--augmentation_execution",
        default="deferred",
        choices=("deferred", "offline"),
    )
    parser.add_argument(
        "--gpu_batch_size",
        default=32,
        type=int,
        help="Maximum offline GPU-policy candidate batch; runtime may lower it to fit free VRAM",
    )

    parser.add_argument(
        "--enable_cartesian",
        nargs="+",
        default=None,
        metavar="VIEW",
    )
    parser.add_argument(
        "--enable_azimuthal",
        nargs="+",
        default=None,
        metavar="VIEWS[:AZIMUTH_ANGLE]",
    )
    parser.add_argument(
        "--enable_radial", nargs="+", default=None, metavar="VIEW",
        help="Dense cylindrical-shell (azimuth,height) views; requires --imgsz > 0",
    )
    parser.add_argument(
        "--radial_min_radius", default=None, type=parse_radial_min_radius,
        metavar="RADIUS|auto",
        help="Minimum shell radius; auto selects imgsz/(4*pi), two wraps per patch",
    )
    parser.add_argument(
        "--enable_spherical", nargs="+", default=None, metavar="VIEW",
        help=(
            "Dense QSC spherical-shell views; accepts the six Radial view tokens. "
            "Upright aliases share one cube; tilted aliases share each direction/angle "
            "rotation. Requires --imgsz > 0"
        ),
    )
    parser.add_argument(
        "--spherical_min_radius", default=None, type=parse_spherical_min_radius,
        metavar="RADIUS|auto",
        help=(
            "Minimum spherical radius; auto independently selects imgsz/(4*pi). "
            "Dense shells end at (min(T,H,W)-1)/2 and exclude the central core"
        ),
    )
    parser.add_argument(
        "--enable_tilted",
        nargs="+",
        default=None,
        metavar="VIEW[:TILT_ANGLE[:TILT_DIRECTION]]",
    )
    parser.add_argument(
        "--enable_tile",
        nargs="+",
        default=None,
        metavar="TILE_SIZE:TILE_STRIDE",
    )

    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument(
        "--frame_workers",
        default=0,
        type=int,
        help=(
            "CPU render-worker budget; with offline GPU augmentation, one CUDA-owner process "
            "is used per visible device and this value controls its bounded CPU preparation threads"
        ),
    )
    parser.add_argument("--png_compression", default=1, type=int)
    parser.add_argument("--overlay_tile_writer_limit", default=64, type=int)
    parser.add_argument("--overlay_workers", default=0, type=int)
    parser.add_argument("--overlay_pending_frames", default=0, type=int)
    parser.add_argument(
        "--worker_backend",
        default="auto",
        choices=("auto", "process", "thread"),
    )
    parser.add_argument(
        "--pipeline_depth",
        default=2,
        type=int,
        choices=(1, 2),
    )
    parser.add_argument(
        "--jpeg_decode_backend",
        default="auto",
        choices=("auto", "nvjpeg", "opencv"),
    )
    parser.add_argument("--jpeg_batch_size", default=64, type=int)
    parser.add_argument("--jpeg_quality", default=95, type=int)
    parser.add_argument(
        "--topology_aware",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def resolve_pta_config(args: argparse.Namespace) -> PtaConfig:
    vars(args).pop("_single_occurrence_options", None)
    if isinstance(args.input, list) and len(args.input) == 1:
        args.input = args.input[0]
    if getattr(args, "nrrd_z_start_index", None) is not None and not bool(args.force):
        raise ValueError("--nrrd_z_start_index requires --force")
    if int(args.imgsz) < 0:
        raise ValueError("--imgsz must be >= 0 in PTA mode")
    radial_requests = tuple(resolve_radial_view_requests(args.enable_radial))
    if radial_requests and int(args.imgsz) <= 0:
        raise ValueError("--enable_radial requires --imgsz > 0 to define its periodic patches")
    spherical_requests = tuple(resolve_spherical_view_requests(args.enable_spherical))
    if spherical_requests and int(args.imgsz) <= 0:
        raise ValueError("--enable_spherical requires --imgsz > 0 to define its QSC face patches")
    if not (0.0 <= float(args.background_percent) <= 1.0):
        raise ValueError("--background_percent must be in [0,1]")
    if not (0.0 < float(args.fraction) <= 1.0):
        raise ValueError("--fraction must be in (0,1]")
    if args.train_split is not None and not (0.0 <= float(args.train_split) <= 1.0):
        raise ValueError("--train_split must be in [0,1]")
    if not math.isfinite(float(args.augmentation_ratio)) or float(args.augmentation_ratio) < 1.0:
        raise ValueError("--augmentation_ratio must be finite and >= 1")
    if float(args.augmentation_ratio) > 1.0 and not args.augmentation:
        raise ValueError("--augmentation_ratio > 1 requires --augmentation")
    if int(args.gpu_batch_size) <= 0:
        raise ValueError("--gpu_batch_size must be > 0")
    if int(args.workers) < 0 or int(args.frame_workers) < 0:
        raise ValueError("--workers and --frame_workers must be >= 0")
    if not 1 <= int(args.jpeg_quality) <= 100:
        raise ValueError("--jpeg_quality must be between 1 and 100")
    if int(args.jpeg_batch_size) <= 0:
        raise ValueError("--jpeg_batch_size must be > 0")
    if int(args.overlay_tile_writer_limit) <= 0:
        raise ValueError("--overlay_tile_writer_limit must be > 0")
    if int(args.overlay_workers) < 0 or int(args.overlay_pending_frames) < 0:
        raise ValueError("overlay worker settings must be >= 0")

    channel_format = resolve_channel_format(args.channel_format)
    requested_output_format = parse_output_image_format(args.output_format)
    gpu_format = requested_output_format in {"nvjpeg", "nvtiff"}
    if gpu_format and str(args.augmentation_execution) != "offline":
        raise ValueError(
            f"--output_format {requested_output_format} requires --augmentation_execution offline"
        )
    # Keep execution fields private to the resolved namespace. The policy's
    # export selects augmentation placement; the output token selects encoding.
    args.offline_augmentation_backend = "auto"
    if args.augmentation:
        from .augmentation_policy import resolve_augmentation_definitions
        definitions = resolve_augmentation_definitions(args.augmentation)
        if len(definitions) > 1:
            raise ValueError("PTA --augmentation accepts one policy")
        definition = next(iter(definitions.values()))
        args.augmentation = str(definition.path)
        if str(args.augmentation_execution) == "offline":
            args.offline_augmentation_backend = (
                "gpu" if definition.export_name == "build_gpu_augmentation" else "cpu"
            )
    if gpu_format and args.offline_augmentation_backend != "gpu":
        raise ValueError(
            f"--output_format {requested_output_format} requires --augmentation gpu:GPU_POLICY.py "
            "exporting build_gpu_augmentation"
        )
    if requested_output_format == "nvjpeg" and str(channel_format.kind) == "custom":
        raise ValueError(
            "--output_format nvjpeg supports gray or RGB channels; use nvtiff for custom channel stacks"
        )
    args.jpeg_encode_backend = "nvjpeg" if requested_output_format == "nvjpeg" else "opencv"
    args.tiff_encode_backend = "nvtiff" if requested_output_format == "nvtiff" else "opencv"
    canonical_output_format = {"nvjpeg": "jpg", "nvtiff": "tif"}.get(
        requested_output_format, requested_output_format
    )
    args.output_format = canonical_output_format
    effective_output_format = (
        "tif" if str(channel_format.kind) == "custom" else canonical_output_format
    )
    if not 0 <= int(args.png_compression) <= 9:
        raise ValueError("--png_compression must be between 0 and 9")
    preprocessing = resolve_preprocessing_options(args.preprocessing)
    if bool(getattr(args, "enable_2D_hole_fill", False)):
        preprocessing = replace(preprocessing, enable_2d_hole_fill=True, enable_3d_void_fill=True)
    return PtaConfig(
        args=args,
        channel_format=channel_format,
        preprocessing=preprocessing,
        save=resolve_pta_save_request(args.save),
        cartesian_views=tuple(resolve_cartesian_views(args.enable_cartesian)),
        azimuthal_requests=tuple(resolve_azimuthal_view_requests(args.enable_azimuthal)),
        radial_requests=radial_requests,
        spherical_requests=spherical_requests,
        enable_cpr=bool(getattr(args, "enable_cpr", False)),
        tilted_groups=tuple(resolve_tilted_view_groups(args.enable_tilted)),
        tiles=resolve_tile_requests(args.enable_tile),
        device_ids=resolve_pta_device_ids(args.device),
        requested_output_format=str(requested_output_format),
        effective_output_format=str(effective_output_format),
    )


def parse_pta_args(
    argv: Optional[Sequence[str]] = None,
    *,
    prog: Optional[str] = None,
) -> PtaConfig:
    parser = build_pta_argparser(prog=prog)
    args = parser.parse_args(None if argv is None else list(argv))
    try:
        return resolve_pta_config(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        raise AssertionError("argparse.error must terminate") from exc


__all__ = (
    "PTA_SAVE_OPTION_TOKENS",
    "PreprocessingRequest",
    "PtaConfig",
    "PtaSaveRequest",
    "TileRequest",
    "build_pta_argparser",
    "parse_output_image_format",
    "parse_pta_args",
    "resolve_preprocessing_options",
    "resolve_pta_device_ids",
    "resolve_pta_config",
    "resolve_pta_save_request",
    "resolve_tile_requests",
)
