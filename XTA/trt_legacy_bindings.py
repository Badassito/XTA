"""Read-only startup and dispatch checks for legacy dynamic TensorRT buffers."""
from math import prod


def _guard_legacy_dynamic_trt_forward(backend, image_shape):
    """Protect the generic legacy AutoBackend's OPT-sized binding allocations."""
    if not getattr(backend, 'dynamic', False) or getattr(backend, 'is_trt10', False):
        return
    from .backprojection import _trt_engine_from_autobackend

    engine = _trt_engine_from_autobackend(backend)
    # Ultralytics loads a legacy binding table at OPT, while its named I/O path
    # allocates at MAX. Legacy resize_ can grow past the original address.
    if engine is None or not hasattr(engine, 'num_bindings'):
        return

    def reject(reason):
        raise RuntimeError(
            f'Unsafe legacy dynamic TensorRT generic forward: {reason}. '
            'Use --batch 1 within the profile or re-export the engine for this input.'
        )

    profile = int(getattr(getattr(backend, 'context', None), 'active_optimization_profile', 0))
    if profile != 0:
        reject(f'legacy AutoBackend binding storage was allocated for profile 0, got profile {profile}')
    requested = tuple(map(int, image_shape))
    input_name = 'images'  # Both legacy AutoBackend resize and execute use this name.
    try:
        index = int(engine.get_binding_index(input_name))
        if index < 0:
            reject(f'no {input_name!r} input binding')
        minimum, optimum, _ = (
            tuple(map(int, shape)) for shape in engine.get_profile_shape(profile, index)
        )
    except (AttributeError, TypeError, ValueError, IndexError) as error:
        reject(f'cannot inspect legacy profile storage ({error})')
    if (len(requested) != 4 or len(minimum) != 4 or len(optimum) != 4
            or any(not 0 < lower <= size <= limit
                   for lower, size, limit in zip(minimum, requested, optimum))):
        reject(f'input {requested} is outside the allocated profile range {minimum} through OPT {optimum}')

    def require_linear_device(name, index):
        try:
            layout = str(engine.get_binding_format(index)).rsplit('.', 1)[-1]
            location = str(engine.get_location(index)).rsplit('.', 1)[-1]
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as error:
            reject(f'cannot inspect physical layout for {name!r} ({error})')
        if layout != 'LINEAR' or location != 'DEVICE':
            reject(f'binding {name!r} requires linear device storage, got {layout} / {location}')

    require_linear_device(input_name, index)
    output_names = tuple(getattr(backend, 'output_names', ()) or ())
    if not output_names:
        reject('the backend does not expose its allocated output bindings')
    for name in output_names:
        try:
            tensor = backend.bindings[name].data
            address = int(tensor.data_ptr())
            bound = int(backend.binding_addrs[name])
            index = int(engine.get_binding_index(name))
            if index < 0:
                reject(f'no output binding {name!r}')
            require_linear_device(name, index)
            extent = tuple(map(int, engine.get_binding_shape(index)))
            # Legacy raw YOLO segmentation and semantic outputs only need the
            # dynamic leading batch. Unknown trailing extents cannot be proved.
            if extent and extent[0] == -1:
                extent = (requested[0], *extent[1:])
            item_bytes = int(tensor.element_size())
            available = int(tensor.untyped_storage().nbytes()) - int(tensor.storage_offset()) * item_bytes
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            reject(f'cannot inspect output buffer {name!r} ({error})')
        if address <= 0 or address != bound:
            reject(f'output {name!r} has a stale TensorRT binding address')
        if not extent or min(extent) <= 0 or item_bytes <= 0:
            reject(f'cannot prove capacity for output {name!r} shape {extent}')
        needed = prod(extent) * item_bytes
        if needed > available:
            reject(f'output {name!r} needs {needed} bytes, only {available} bytes allocated')


def _guard_legacy_trt_stock_results(results, model, cfg, out_size):
    """Validate XTA's fixed batch and canvas after stock predictor setup."""
    predictor = getattr(model, 'predictor', None)
    _guard_legacy_dynamic_trt_forward(
        getattr(predictor, 'model', None),
        (max(1, int(cfg.batch)), int(cfg.input_channels), int(out_size), int(out_size)),
    )
    return results
