"""Exercise store-backed 3D cutoff changes in Slicer's MRML and VTK runtime.

Run with the installed Slicer's PythonSlicer executable (no GUI required):

    PythonSlicer -B tests/slicer_store_surface_probe.py

Optionally pass --toolbar to check another copy of xta_slicerrc.py.
"""

import argparse
import ast
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import slicer
import vtk
import vtkSegmentationCorePython as segmentation_core
from vtk.util import numpy_support


TOOLBAR = Path(__file__).resolve().parents[1] / "tools" / "slicer" / "xta_slicerrc.py"
BINARY = slicer.vtkSegmentationConverter.GetSegmentationBinaryLabelmapRepresentationName()
CLOSED = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()


def _vtk_matrix(array):
    matrix = vtk.vtkMatrix4x4()
    for row, column in np.ndindex((4, 4)):
        matrix.SetElement(row, column, array[row, column])
    return matrix


def _load_review_class(toolbar):
    # Load the actual implementation, skipping only toolbar installation and GUI objects.
    tree = ast.parse(toolbar.read_bytes(), filename=str(toolbar))
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "XTAStoreReview"]
    namespace = dict(
        np=np, vtk=vtk, numpy_support=numpy_support,
        slicer=SimpleNamespace(
            vtkSegmentationConverter=slicer.vtkSegmentationConverter,
            util=SimpleNamespace(RenderBlocker=contextlib.nullcontext),
        ),
        _xta_working_contextlib=contextlib, _xta_alignment_vtk_matrix=_vtk_matrix,
    )
    exec(compile(tree, str(toolbar), "exec"), namespace)
    return namespace["XTAStoreReview"]


def _add_segmentation_node(scene, name, segment_id):
    node = scene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    node.CreateDefaultDisplayNodes()
    image = slicer.vtkOrientedImageData()
    image.SetExtent(0, 15, 0, 15, 0, 15)
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    image.GetPointData().GetScalars().Fill(0)
    segment = slicer.vtkSegment()
    segment.SetName(segment_id)
    segment.AddRepresentation(BINARY, image)
    segment.SetLabelValue(1)
    assert node.GetSegmentation().AddSegment(segment, segment_id)
    return node


def _surface_state(node, segment_id):
    segment = node.GetSegmentation().GetSegment(segment_id)
    image = segment.GetRepresentation(BINARY)
    scalars = image.GetPointData().GetScalars()
    surface = segment.GetRepresentation(CLOSED)
    display = node.GetDisplayNode()
    return {
        "voxels": int(np.count_nonzero(numpy_support.vtk_to_numpy(scalars))),
        "scalar_range": list(scalars.GetRange()),
        "mesh_points": None if surface is None else surface.GetNumberOfPoints(),
        "mesh_bounds": None if surface is None or not surface.GetNumberOfPoints() else list(surface.GetBounds()),
        "display_representation": display.GetDisplayRepresentationName3D(),
        "visible_3d": bool(display.GetSegmentVisibility3D(segment_id)),
    }


def _exercise_cutoffs(review_class, joint_smoothing):
    scene = slicer.vtkMRMLScene()
    level = np.zeros((16, 16, 16), np.uint8)
    level[2:13, 2:13, 2:13] = 1
    level[5:10, 5:10, 5:10] = 2
    layer = SimpleNamespace(data=level, storage="level", origin=np.zeros(3, int), hi=np.full(3, 16, int))
    store = SimpleNamespace(layers={"global": layer, "direct": layer}, shape=level.shape)
    plan = SimpleNamespace(cutoffs=(50, 70, 95), global_lid="global", sweep_id="fixture", grid_id="preview",
                           manifest_path=Path("preview.xtareview"), affine=np.eye(4), manifest={})
    global_node = _add_segmentation_node(scene, "XTA Review Global", "global")
    layers_node = _add_segmentation_node(scene, "XTA Review Layers", "direct")
    if joint_smoothing:
        rule = segmentation_core.vtkBinaryLabelmapToClosedSurfaceConversionRule
        global_node.GetSegmentation().SetConversionParameter(rule.GetJointSmoothingParameterName(), "1")
    review = review_class(plan=plan, store=store, global_node=global_node, layers_node=layers_node)
    review.write_cutoff(0)
    assert global_node.CreateClosedSurfaceRepresentation()
    states = {"initial": _surface_state(global_node, "global")}
    # Slice overlay rendering and Segment Editor aren't needed for the mesh check.
    display = SimpleNamespace(
        selected_cutoff=50, source_nodes=review.nodes, _bind=lambda: None,
        _visible_identities=lambda node: set(), own_edits=contextlib.nullcontext,
        _persist=lambda: None, enabled=False, _depth=0,
    )
    review.display = display
    review.sync = lambda: None
    for name, cutoff in (("stricter", 70), ("empty", 95), ("restored", 50)):
        assert review.swap_cutoff(display, cutoff) == cutoff
        states[name] = _surface_state(global_node, "global")
    global_node.GetDisplayNode().SetSegmentVisibility3D("global", False)
    assert review.swap_cutoff(display, 70) == 70
    states["hidden"] = _surface_state(global_node, "global")
    global_node.RemoveClosedSurfaceRepresentation()
    assert review.swap_cutoff(display, 50) == 50
    states["restored_missing_surface"] = _surface_state(global_node, "global")
    level[2:4, :, :] = 0
    review.write_layer("global", 0, (np.array([2, 0, 0]), np.array([4, 16, 16])))
    states["partial_edit"] = _surface_state(global_node, "global")
    return states, bool(layers_node.GetSegmentation().ContainsRepresentation(CLOSED))


def _check(states, layers_has_surface):
    initial, stricter, empty, restored = (states[name] for name in ("initial", "stricter", "empty", "restored"))
    assert [state["voxels"] for state in (initial, stricter, empty, restored)] == [1331, 125, 0, 1331]
    assert all(state["display_representation"] == CLOSED for state in states.values())
    assert 0 < stricter["mesh_points"] < initial["mesh_points"]
    assert stricter["mesh_bounds"][0] > initial["mesh_bounds"][0]
    assert empty["mesh_points"] == 0 and empty["scalar_range"] == [0.0, 0.0]
    assert restored["mesh_points"] == initial["mesh_points"] and restored["scalar_range"] == [0.0, 1.0]
    assert restored["mesh_bounds"] == initial["mesh_bounds"]
    assert not states["hidden"]["visible_3d"] and states["hidden"]["mesh_points"] == stricter["mesh_points"]
    missing = states["restored_missing_surface"]
    assert not missing["visible_3d"] and missing["mesh_points"] == initial["mesh_points"]
    edited = states["partial_edit"]
    assert edited["voxels"] == 1089 and edited["mesh_bounds"][4] > initial["mesh_bounds"][4]
    assert not layers_has_surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolbar", type=Path, default=TOOLBAR)
    args = parser.parse_args()
    rule_factory = segmentation_core.vtkSegmentationConverterFactory.GetInstance()
    rule_factory.RegisterConverterRule(segmentation_core.vtkBinaryLabelmapToClosedSurfaceConversionRule())
    review_class = _load_review_class(args.toolbar.resolve())
    results = {name: _exercise_cutoffs(review_class, joint_smoothing) for name, joint_smoothing in
               (("default", False), ("joint_smoothing", True))}
    print(json.dumps({name: states for name, (states, _) in results.items()}, indent=2))
    for states, layers_has_surface in results.values():
        _check(states, layers_has_surface)


if __name__ == "__main__":
    main()
