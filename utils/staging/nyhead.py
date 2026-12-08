#!/usr/bin/env python3
"""Build the New York Head pseudo-subjects' derivatives from their ICBM152 2009b twins.

The New York Head (Huang, Parra & Haufe 2016, parralab.org/nyhead) is a head model, not an
MRI: six tissue masks and a ScanIP FEM mesh on the ICBM152 2009b 0.5 mm grid, extended 121 mm
into the neck. Its MRI is the 2009b template, so every step Parrot derives from the T1
(FastSurfer, atlas, dipoles, ...) is copied from the twin, and only the head model replaces
charm's output:

  simnibscharm/  final_tissues.nii.gz (NY masks in charm numbering) + subject.msh (the NY mesh)
  surfaces/      charm_{white,gray,CSF,scalp}.ply, extracted from the NY mesh
  tissuelabels/  the pipeline's own writers, minus their atlas/cerebellum GM-WM overwrite

Air becomes background (a hole in both meshes). The steps left without a log (fiducials,
electrodes, tetmesh, forwardsolvers) then run normally with run_reconstruction.sh.

HArtMuT's artifact sources are defined in the NY frame, which is these subjects' frame, so the
`artifacts` mode places HArtMuT's own eye and muscle sources unwarped (minus those too close to
an electrode), with an identity MNI registration. nyhead_artifacts.sh runs it and the solve.

Usage: bin/stage.sh nyhead <src_root> <bids_root> [artifacts] [sub-NYheadSym sub-NYheadAsym]
  <src_root>   holds NewYorkHead/ (parralab.org/nyhead) and HArtMuT/HArtMuT_NYhead_small.mat
  <bids_root>  the templates dataset, with both twins already reconstructed

Runs INSIDE the parrot_mri_reconstruction image (needs nibabel and the baked /scripts).
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh

from common import manifest_producer

SRC = Path("/src/NewYorkHead")
HARTMUT = Path("/src/HArtMuT/HArtMuT_NYhead_small.mat")
DERIV = Path("/dst/derivatives")

# NY subject -> (twin it is copied from, file suffix of the NY variant)
TWINS = {"sub-NYheadSym": ("sub-MNI09bSym", ""), "sub-NYheadAsym": ("sub-MNI09b", "_asym")}

# NY tissue -> charm label (simnibs_labels.txt). Air is left out, so it becomes background.
CHARM_LABEL = {"white": 1, "gray": 2, "csf": 3, "bone": 4, "skin": 5}
# charm_<name>.ply = outer boundary of the union of these labels (charm's own convention).
SURFACES = {"white": [1], "gray": [1, 2], "CSF": [1, 2, 3], "scalp": [1, 2, 3, 4, 5]}

# Whole stage folders copied from the twin: none of them reads charm output.
COPIED_STAGES = ["raw", "fastsurfer", "hippunfold", "fslfirst", "synthstrip", "cerebellum",
                 "bigbrain", "atlas", "dipoles", "surfaces"]
COPIED_LOGS = ["ingest", "fastsurfer", "hippunfold", "mne", "schaefer", "freesurfersubcortical",
               "fslfirst", "synthstrip", "cerebellum", "bigbrain", "atlas",
               "dipoles-2.0mm", "dipoles-3.0mm", "dipoles-4.0mm"]
ELECTRODE_GAP_MM = 5.0  # run_reconstruction.sh's --artifact-electrode-gap default
COPIED_MANIFESTS = ["ingest", "fastsurfer", "recon-lut-fastsurfer", "synthstrip", "atlas",
                    "dipoles-2.0mm", "dipoles-3.0mm", "dipoles-4.0mm"]

# CGAL sizing for the NY label field, indexed like simnibs_itis.nii.gz (0 bg, 1 WM, 2 GM,
# 3 CSF, 4 Bone, 5 Scalp). Values are the pipeline defaults; bone takes compact bone's.
MESHER_PARAMETERS = """\
# CGAL mesh parameters for the New York Head label field (written by utils/staging/nyhead.py)
ANGLE       27.0
DIST        2.0
DEF_SURF    2.0
DEF_VOL     5.0
RATIO       3.0
SIGMA       3.5
OPT_TIME    3600

# Label  Surface(mm)  Volume(mm)
1        1.0          3.0    # White Matter
2        1.0          3.0    # Grey Matter
3        2.0          2.0    # CSF
4        0.6          1.0    # Bone (sized as charm's Compact_bone)
5        0.5          1.0    # Scalp
"""


# =============================================================================
# NY inputs
# =============================================================================

def read_masks(suffix: str) -> nib.Nifti1Image:
    """The NY masks as one label volume in charm numbering, on the NY (neck-extended) grid."""
    with zipfile.ZipFile(SRC / f"NYhead_segmentations{suffix}.zip") as zf:
        imgs = {t: nib.Nifti1Image.from_bytes(zf.read(f"{t}.nii")) for t in CHARM_LABEL}
    ref = imgs["skin"]
    labels = np.zeros(ref.shape, np.uint8)
    for tissue, label in CHARM_LABEL.items():
        assert np.allclose(imgs[tissue].affine, ref.affine), f"{tissue} is on another grid"
        labels[np.asarray(imgs[tissue].dataobj) > 0.5] = label
    return nib.Nifti1Image(labels, ref.affine)


def read_inp(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Abaqus .inp (ScanIP export) -> nodes (N, 3) and {ELSET: tets (M, 4), 0-based}."""
    blocks, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("**"):
                continue
            if line.startswith("*"):
                if name:
                    blocks[name] = buf
                head = line.strip().upper()
                name = "NODE" if head == "*NODE" else head.split("ELSET=")[1] if head.startswith("*ELEMENT") else None
                buf = []
            elif name:
                buf.append(line)
    if name:
        blocks[name] = buf
    parse = lambda rows, k: np.fromstring("".join(rows).replace(",", " "), sep=" ").reshape(-1, k)
    node = parse(blocks.pop("NODE"), 4)
    assert (node[:, 0] == np.arange(1, len(node) + 1)).all(), "node ids are not 1..N"
    tets = {k: parse(v, 5)[:, 1:].astype(np.int64) - 1 for k, v in blocks.items()}
    return node[:, 1:], tets


def ny_mesh(suffix: str, labels_img: nib.Nifti1Image):
    """The NY mesh in world mm with charm labels, air dropped, nodes compacted, tets positive."""
    nodes, sets = read_inp(SRC / f"NYhead_mesh{suffix}.inp")
    # ScanIP writes mm from the image corner; the grid's origin is the affine translation.
    nodes = nodes + labels_img.affine[:3, 3]
    tets, tags = [], []
    for elset, conn in sets.items():
        tissue = next((t for t in CHARM_LABEL if elset.startswith(f"PT_{t.upper()}")), None)
        print(f"  {elset:24s} {len(conn):>9d} tets -> {tissue or 'dropped'}")
        if tissue:
            tets.append(conn)
            tags.append(np.full(len(conn), CHARM_LABEL[tissue], np.int32))
    tets, tags = np.concatenate(tets), np.concatenate(tags)

    used, tets = np.unique(tets, return_inverse=True)  # drop air-only nodes (no orphans)
    nodes, tets = nodes[used], tets.reshape(-1, 4)
    p = nodes[tets]
    neg = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    tets[neg] = tets[neg][:, [0, 1, 3, 2]]
    print(f"  kept {len(tets)} tets, {len(nodes)} nodes; flipped {neg.sum()} to positive orientation")

    # Self-check of the frame: tet centroids must land on voxels of their own tissue.
    rng = np.random.default_rng(0)
    pick = rng.choice(len(tets), 200_000, replace=False)
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(labels_img.affine),
                                           nodes[tets[pick]].mean(1))).astype(int)
    agree = (np.asarray(labels_img.dataobj)[tuple(ijk.T)] == tags[pick]).mean()
    print(f"  tet centroid on a voxel of its own tissue: {agree:.1%}")
    if agree < 0.9:
        raise ValueError(f"mesh and masks disagree ({agree:.1%}); the node frame is wrong")
    return nodes, tets, tags


def boundary_faces(tets: np.ndarray, tags: np.ndarray) -> dict[str, np.ndarray]:
    """Outward triangles of each SURFACES union: faces with exactly one side inside it."""
    # Outward faces of a positively oriented tet (a, b, c, d).
    faces = np.concatenate([tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [1, 2, 3]], tets[:, [0, 3, 2]]])
    own = np.tile(tags, 4)
    key = np.sort(faces, axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    pair = np.flatnonzero((ks[1:] == ks[:-1]).all(1))  # an interior face appears exactly twice
    other = np.full(len(faces), -1, np.int32)
    other[order[pair]], other[order[pair + 1]] = own[order[pair + 1]], own[order[pair]]
    return {name: faces[np.isin(own, inside) & ~np.isin(other, inside)]
            for name, inside in SURFACES.items()}


def write_msh(path: Path, nodes, tets, tet_tags, tris, tri_tags) -> None:
    """gmsh 2.2 binary, triangles then tets: the layout charm writes and the solver reads."""
    with open(path, "wb") as fh:
        fh.write(b"$MeshFormat\n2.2 1 8\n" + np.int32(1).tobytes() + b"\n$EndMeshFormat\n")
        rec = np.zeros(len(nodes), [("id", "<i4"), ("xyz", "<f8", 3)])
        rec["id"], rec["xyz"] = np.arange(1, len(nodes) + 1), nodes
        fh.write(f"$Nodes\n{len(nodes)}\n".encode() + rec.tobytes() + b"\n$EndNodes\n")
        fh.write(f"$Elements\n{len(tris) + len(tets)}\n".encode())
        first = 1
        for etype, conn, tag in ((2, tris, tri_tags), (4, tets, tet_tags)):
            blk = np.empty((len(conn), 3 + conn.shape[1]), "<i4")
            blk[:, 0] = np.arange(first, first + len(conn))
            blk[:, 1] = blk[:, 2] = tag  # physical, elementary
            blk[:, 3:] = conn + 1
            fh.write(np.array([etype, len(conn), 2], "<i4").tobytes() + blk.tobytes())
            first += len(conn)
        fh.write(b"\n$EndElements\n")


# =============================================================================
# derivatives
# =============================================================================

def copy_from_twin(sub: str, twin: str) -> None:
    """Copy the charm-independent stages, renaming the twin's ID in every path."""
    old, new = twin.removeprefix("sub-"), sub.removeprefix("sub-")  # MNE names files without "sub-"
    for stage in COPIED_STAGES:
        src, dst = DERIV / stage / twin, DERIV / stage / sub
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=True)
        for path in sorted(dst.rglob(f"*{old}*"), key=lambda p: -len(p.parts)):  # deepest first
            path.rename(path.with_name(path.name.replace(old, new)))
        print(f"  {stage}/ copied")
    logs = DERIV / "logs"
    (logs / sub).mkdir(parents=True, exist_ok=True)
    for step in COPIED_LOGS:
        text = (logs / twin / f"{step}_log.txt").read_text()
        (logs / sub / f"{step}_log.txt").write_text(
            f"Copied from {twin} by utils/staging/nyhead.py; the original log follows.\n\n{text}")


def write_charm(sub: str, twin: str, labels_img, nodes, tets, tags, surfaces) -> None:
    out = DERIV / "simnibscharm" / sub
    if out.exists():
        shutil.rmtree(out)
    (out / "toMNI").mkdir(parents=True)
    twin_dir = DERIV / "simnibscharm" / twin
    # The T1 is the twin's, so are charm's T1<->MNI warps (the fiducials step needs them).
    for name in ["T1.nii.gz", "T2_reg.nii.gz", "final_tissues_LUT.txt", "labels.txt", "conductivities.txt",
                 "toMNI/Conform2MNI_nonl.nii.gz", "toMNI/MNI2Conform_nonl.nii.gz"]:
        shutil.copyfile(twin_dir / name, out / name)
    nib.save(labels_img, out / "final_tissues.nii.gz")
    tris = np.concatenate(list(surfaces.values()))
    tri_tags = np.concatenate([np.full(len(f), 1000 + max(SURFACES[n]), np.int32) for n, f in surfaces.items()])
    write_msh(out / "subject.msh", nodes, tets, tags, tris, tri_tags)
    (out / "README.txt").write_text(
        f"New York Head head model in place of charm's (utils/staging/nyhead.py).\n"
        f"final_tissues.nii.gz: NYhead_segmentations{TWINS[sub][1]}.zip in charm numbering, air -> 0.\n"
        f"subject.msh: NYhead_mesh{TWINS[sub][1]}.inp, air dropped, world mm. T1/T2/toMNI: {twin}'s.\n")
    print(f"  simnibscharm/ written ({len(tets)} tets)")


def write_surfaces(sub: str, nodes, surfaces) -> None:
    out = DERIV / "surfaces" / sub
    for old in out.glob("charm_*.ply"):
        old.unlink()
    for name, faces in surfaces.items():
        trimesh.Trimesh(nodes, faces, process=True).export(out / f"charm_{name}.ply")
        print(f"  surfaces/charm_{name}.ply ({len(faces)} faces)")


def write_tissuelabels(sub: str, twin: str) -> None:
    """Run the pipeline's own writers on the NY field, without the GM/WM overwrite."""
    sys.path.insert(0, "/scripts")
    import gather_acoustic_labelfields as acoustic
    import gather_electrical_labelfields as electrical

    out = DERIV / "tissuelabels" / sub
    if out.exists():
        shutil.rmtree(out)
    for kind in ("electrical", "acoustic"):
        (out / kind).mkdir(parents=True)
    for module in (electrical, acoustic):
        module.output_dir, module.subject = str(DERIV), sub.removeprefix("sub-")
        # pure NY: the overwrite masks come back empty, so no voxel is relabelled
        module.get_resampled_image = lambda src, tgt: np.zeros(nib.load(tgt).shape[:3], int)
    electrical.convert_simnibs_labelfields()
    acoustic.convert_simnibs_labelfield()
    twin_dir = DERIV / "tissuelabels" / twin
    for name in ["electrical/ITIS_conductivities.txt", "electrical/sim4life_mesher_parameters.txt",
                 *[f"acoustic/{p.name}" for p in (twin_dir / "acoustic").glob("ITIS_*.txt")]]:
        shutil.copyfile(twin_dir / name, out / name)
    for name in ("simnibs_mesher_parameters.txt", "simnibs_itis_mesher_parameters.txt"):
        (out / "electrical" / name).write_text(MESHER_PARAMETERS)
    print("  tissuelabels/ written (pure NY)")


def register(sub: str, twin: str) -> None:
    """Manifests: copied steps keep the twin's producer image; injected ones get this one."""
    write_manifest, tag = manifest_producer()
    manifests = DERIV / "manifests"
    for step in COPIED_MANIFESTS:
        twin_tag = json.loads((manifests / twin / f"{step}.json").read_text())["producer_tag"]
        spacing = float(step.split("-")[1].removesuffix("mm")) if step.startswith("dipoles-") else None
        write_manifest(DERIV, sub, step.split("-")[0] if spacing else step, twin_tag, spacing=spacing)
    for step in ("simnibscharm", "surfaces", "tissuelabels"):
        write_manifest(DERIV, sub, step, tag)
        (DERIV / "logs" / sub / f"{step}_log.txt").write_text(
            f"Not run: written by utils/staging/nyhead.py from {SRC.name}/ (New York Head) and {twin}.\n")
    print("  manifests + logs written")


def place_artifacts(sub: str) -> None:
    """HArtMuT's own eye and muscle sources as the artifact dipoles, in the pipeline's layout."""
    from scipy.io import loadmat
    from scipy.spatial import cKDTree

    art = loadmat(HARTMUT, struct_as_record=False, squeeze_me=True)["HArtMuT"].artefactmodel
    labels = np.array([str(x) for x in art.labels])
    pos, ori = np.asarray(art.pos, float), np.asarray(art.orientation, float)
    electrodes = np.loadtxt(DERIV / "electrodes" / sub / "landmarks_10-5-full.csv",
                            delimiter=",", usecols=(1, 2, 3))
    near = cKDTree(electrodes).query(pos)[0] < ELECTRODE_GAP_MM
    muscle = np.char.startswith(labels, "Muscle")
    # "leftright" eye sources are the left and right sources merged: keep the single-eye ones only
    eyes = np.char.startswith(labels, "Eye") & (np.char.find(labels, "leftright") < 0)

    out = DERIV / "artifacts" / "dipoles" / sub
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for name, group in (("eyes", eyes), ("muscle", muscle)):
        keep = group & ~near
        d = out / name
        d.mkdir(parents=True)
        np.save(d / "dipole_positions.npy", pos[keep])
        np.save(d / "dipole_volume.npy", np.ones(keep.sum()))  # geometry-only solve ignores it
        np.save(d / "dipole_preferential_direction.npy", ori[keep])
        np.save(d / "dipole_labels.npy", labels[keep])
        np.save(d / "orient_type.npy", np.repeat("A", keep.sum()))
        if name == "muscle":  # index into the HArtMuT cache's muscle arrays
            np.save(d / "template_index.npy", np.flatnonzero(keep[muscle]))
        counts[name] = (int(keep.sum()), int((group & near).sum()))
    (out / "artifactsources.json").write_text(json.dumps({
        "source": f"{HARTMUT.name} positions in the NY frame, unwarped (utils/staging/nyhead.py)",
        "eyes": {"n_dipoles": counts["eyes"][0], "n_dropped_near_electrode": counts["eyes"][1]},
        "muscle": {"n_total": int(muscle.sum()), "n_kept": counts["muscle"][0],
                   "n_dropped": counts["muscle"][1], "n_dropped_raycast": 0,
                   "n_dropped_near_electrode": counts["muscle"][1], "n_solved": counts["muscle"][0],
                   "n_template": 0, "n_below_fov": 0, "has_neck_fov": True, "solve_muscle": True,
                   "min_electrode_distance_mm": ELECTRODE_GAP_MM},
    }, indent=2))
    # Every tissue is valid: each source stays in the element that contains it, as in HArtMuT.
    tissues = [line.split(",", 1)[1].strip()
               for line in (DERIV / "tetmesh" / sub / "labels.txt").read_text().splitlines()[1:]]
    (out / "solve_groups.json").write_text(json.dumps(
        [{"name": g, "dipoles_dir": f"artifacts/dipoles/{sub}/{g}", "valid_tissues": tissues,
          "out_tag": f"_artifact-{g}-CGAL"} for g in ("eyes", "muscle")], indent=2))

    reg = DERIV / "artifacts" / "registration" / sub
    if reg.exists():
        shutil.rmtree(reg)
    reg.mkdir(parents=True)
    for name in ("mni_to_subject_affine.npy", "subject_to_mni_affine.npy"):
        np.save(reg / name, np.eye(4))
    (reg / "registration_qc.json").write_text(json.dumps(
        {"note": "identity: the New York Head is in the MNI152NLin2009 frame (utils/staging/nyhead.py)"}, indent=2))

    # A previous artifact solve no longer matches these dipoles.
    for folder, pattern in (("leadfields", "*_artifact-*"), ("forwardsolvers", "*_artifact-*"),
                            ("manifests", "artifacts-*.json"), ("logs", "artifacts-*_log.txt")):
        for path in (DERIV / folder / sub).glob(pattern):
            path.unlink()
    write_manifest, tag = manifest_producer()
    for step in ("artifacts-registration", "artifacts-dipoles"):
        write_manifest(DERIV, sub, step, tag)
        (DERIV / "logs" / sub / f"{step}_log.txt").write_text(
            f"Not run: written by utils/staging/nyhead.py from {HARTMUT.name}.\n")
    print(f"  {sub}: eyes {counts['eyes'][0]} (+{counts['eyes'][1]} dropped), "
          f"muscle {counts['muscle'][0]} (+{counts['muscle'][1]} dropped) within {ELECTRODE_GAP_MM} mm")


def build(sub: str) -> None:
    twin, suffix = TWINS[sub]
    print(f"\n=== {sub} from {twin} + New York Head{suffix or ' (symmetric)'} ===")
    copy_from_twin(sub, twin)
    labels_img = read_masks(suffix)
    nodes, tets, tags = ny_mesh(suffix, labels_img)
    surfaces = boundary_faces(tets, tags)
    write_charm(sub, twin, labels_img, nodes, tets, tags, surfaces)
    write_surfaces(sub, nodes, surfaces)
    write_tissuelabels(sub, twin)
    register(sub, twin)


def main() -> None:
    args = sys.argv[1:]
    artifacts = bool(args) and args[0] == "artifacts"
    selected = args[artifacts:] or list(TWINS)
    unknown = set(selected) - set(TWINS)
    if unknown:
        raise SystemExit(f"unknown subjects {sorted(unknown)}; choose from {list(TWINS)}")
    for sub in selected:
        place_artifacts(sub) if artifacts else build(sub)
    if not artifacts:
        print("\nDone. Run run_reconstruction.sh with --stages fiducials,electrodes,tetmesh,forwardsolvers,qc,"
              "\nthen utils/staging/nyhead_artifacts.sh.")


if __name__ == "__main__":
    main()
