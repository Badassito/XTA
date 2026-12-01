"""SAM policy retirement and current contact semantics."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from XTA.sam_evidence import SamEvidenceWriter
from XTA.sam_policy import select_sam_proposals, resolve_sam_bridge_policy


def _family(identity="family", *, flaw="shallow", censor=False):
    shape=(128,320)
    body=np.zeros(shape,bool); body[48:80,60:160]=True
    acceptance=ndi.binary_dilation(body,structure=np.ones((3,3),bool),iterations=16)
    contract=ndi.binary_dilation(body,structure=np.ones((3,3),bool),iterations=8)
    a,b=f"{identity}:A",f"{identity}:B"
    group=dict(group_id=identity,context_bbox_yx=(0,0,*shape),frame_indices=list(range(5)),
        endpoints=[dict(observation_id=a,frame_index=0,canonical_label=1),dict(observation_id=b,frame_index=4,canonical_label=1)],
        edges=[dict(edge_id=f"{identity}:edge",source_id=a,target_id=b)],complete=True,interpolation_min_radius=3.,
        crop_contract={"observed_family_bbox_yx":[48,60,80,160],"acceptance_margin_px":16})
    masks={}
    for frame in range(5):
        write=contract & ~body if frame in (0,4) else contract
        for key,mask in (("acceptance",acceptance),("write",write),("known_foreground",body if frame in (0,4) else np.zeros(shape,bool)),
                         (f"edge_contract:{identity}:edge",contract),(f"edge_write:{identity}:edge",write),
                         ("unrelated",np.zeros(shape,bool))):
            masks[f"{key}:{frame}"]=mask
    for endpoint in (a,b):
        masks[f"endpoint:{endpoint}"]=body
        masks[f"evaluation:{endpoint}"]=acceptance
    raw={frame:body.copy() for frame in range(5)}
    if flaw=="shallow": raw[2][63:65,159:179]=True
    elif flaw=="detached": raw[2][3:12,3:12]=True
    elif flaw=="far": raw[2][63,159:300]=True
    elif flaw=="flood": raw[2]=acceptance.copy()
    if censor: raw[2][63:65,0:61]=True
    return group,masks,raw


def _run(group,identity,direction):
    a,b=[row["observation_id"] for row in group["endpoints"]]
    return dict(run_id=identity,group_id=group["group_id"],direction=direction,seed_ids=[a if direction==1 else b],
        held_out_ids=[b if direction==1 else a],edge_ids=[group["edges"][0]["edge_id"]],
        expected_frames=list(range(5)) if direction==1 else list(range(4,-1,-1)),injected_frames=[0 if direction==1 else 4],
        complete=True,pass_index=1)


def _bundle(tmp_path,*,flaw="shallow",censor=False,only_forward=False,bad_endpoint=False,disagree=False):
    group,masks,raw=_family(flaw=flaw,censor=censor)
    with SamEvidenceWriter(tmp_path/"evidence",{"shape_tyx":[5,128,320],"sam_crop_mode":"whole"}) as writer:
        writer.add_group(group,masks)
        writer.add_run(_run(group,"forward",1),raw)
        if not only_forward:
            other={frame:plane.copy() for frame,plane in raw.items()}
            if bad_endpoint: other[0][48:64,60:160]=False
            if disagree: other[2][48:80,60:95]=False
            writer.add_run(_run(group,"backward",-1),other)
        return writer.commit(),group,masks,raw


@pytest.mark.parametrize("version, mode", [(4, "whole"), (5, "tiled")])
def test_retired_rescue_policy_cannot_run(version, mode):
    with pytest.raises(ValueError, match="versions 4 and 5 have been retired"):
        resolve_sam_bridge_policy({"sam_bridge_policy": {"version": version}}, generation_mode=mode)


def test_legacy_rescue_flag_cannot_enable_rescue():
    assert resolve_sam_bridge_policy({"sam_bridge_policy": {"guarded_rescue": False}}) == resolve_sam_bridge_policy()
    with pytest.raises(ValueError, match="guarded rescue has been retired"):
        resolve_sam_bridge_policy({"sam_bridge_policy": {"guarded_rescue": True}})


def _cyclic_contact_bundle(frame_a,frame_b,*,same_root=False):
    from types import SimpleNamespace
    from XTA.sam_cyclic import build_cyclic_frame_addressing,address_for_unfolded_index
    shape=(128,320); header=dict(build_cyclic_frame_addressing((4,*shape),1))
    planes={}
    groups={}; runs={}
    for identity,frame,x in (("a",frame_a,250),("b",frame_b,69)):
        address=dict(address_for_unfolded_index(frame,4))
        groups[identity]=dict(group_id=identity,context_bbox_yx=(0,0,*shape),frame_indices=[frame],
            frame_addressing={**header,"addresses":{frame:address}},frame_addresses={frame:address},
            endpoints=[dict(observation_id=f"{identity}-observation",original_observation_id="shared-original" if same_root else identity,
                frame_index=frame,native_frame_index=address["native_index"],mirror_u=address["mirror_u"])])
        runs[identity]=dict(run_id=identity,group_id=identity,observed_frames=[frame])
        planes[(identity,frame)]=np.zeros(shape,bool); planes[(identity,frame)][64,x]=True
    return SimpleNamespace(scope={"frame_addressing":header},groups=groups,runs=runs,
        raw_mask=lambda identity,frame:planes[(identity,frame)],
        candidate_mask=lambda identity,frame:planes[(identity,frame)],
        group_mask=lambda group,name:np.zeros(shape,bool))


@pytest.mark.parametrize("frames",((3,0),(0,3),(4,0)))
def test_cyclic_joint_contact_uses_target_phase_and_negative_neighbor(frames):
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(*frames)
    assert _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_cyclic_aliases_with_same_original_observation_are_shared_attachments():
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(4,0,same_root=True)
    assert not _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_cyclic_missing_group_recipe_cannot_hide_a_contact():
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(4,0)
    bundle.groups["b"].pop("frame_addressing")
    with pytest.raises(ValueError,match="closure header"):
        _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_noncyclic_shared_original_metadata_does_not_change_old_contact_rule():
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(1,1,same_root=True)
    bundle.scope={}
    for group in bundle.groups.values():
        group.pop("frame_addressing"); group.pop("frame_addresses")
    bundle.candidate_mask("b",1)[:]=bundle.candidate_mask("a",1)
    assert _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_incompatible_cyclic_recipes_cannot_bypass_contact_by_shared_root():
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(4,0,same_root=True)
    bundle.scope={}
    bundle.groups["b"]["frame_addressing"]["period_degrees"]=360.
    with pytest.raises(ValueError,match="compatible saved frame recipes"):
        _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_disjoint_cyclic_crops_require_no_mask_reads():
    from XTA.sam_policy import _pair_contact
    bundle=_cyclic_contact_bundle(4,0)
    bundle.groups["a"]["context_bbox_yx"]=(0,0,128,20)
    bundle.groups["b"]["context_bbox_yx"]=(0,130,128,160)
    def forbid(*args): raise AssertionError("Disjoint cyclic crop decoded a mask")
    bundle.candidate_mask=bundle.raw_mask=bundle.group_mask=forbid
    assert not _pair_contact(bundle,bundle.groups["a"],["a"],bundle.groups["b"],["b"],26)


def test_policy_packed_replay_records_folded_native_bbox_and_unfolded_address(tmp_path):
    from tests.test_sam_cyclic_evidence_replay import bundle_at
    from XTA.sam_evidence import evidence_frame_geometry, iter_selected_native_crops
    bundle=bundle_at(tmp_path)
    receipt=select_sam_proposals(bundle,policy={"sam_bridge_policy":"permissive"})
    group_id,_,native_frame,bbox,mask=next(row for row in iter_selected_native_crops(bundle,receipt) if row[1]==4)
    assert native_frame==0 and bbox==(2,7,10,15)
    assert list(bundle.groups[group_id]["context_bbox_yx"])==[2,1,10,9]
    assert evidence_frame_geometry(bundle)["groups"][group_id]["addresses"][4]["mirror_u"] is True
    assert mask.shape==(8,8) and mask[3,6] and mask.sum()==1
