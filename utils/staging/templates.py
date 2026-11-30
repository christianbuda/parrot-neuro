#!/usr/bin/env python3
"""Stage published brain *templates* as a Parrot-ready BIDS dataset.

Unlike the cohort stagers (``lemon.py``, ``hcp.py``) this one has no subject loop over a
directory tree: it stages fixed, hand-picked template heads as pseudo-subjects, so
Parrot can produce subject-independent reference / fallback forward models.

  sub-MNI09b       ICBM152 2009b nonlinear asymmetric, 0.5 mm  (T1w + T2w + PDw)
  sub-OMM1         Oxford-MM-1 v1, 1 mm                        (T1w + FLAIR, T1-only recon)
  sub-MNI152NLin6  FSL MNI152 6th gen, 1 mm                    (T1w; FSL HCP1065 DTI tensor)
  sub-HCP07        HCP average from Nicola, 0.7 mm             (T1w)
  sub-LEMONyoung   LEMON-MM young (N=152), MMORF, 1 mm         (T1w + T2w; LEMON DTI tensor)
  sub-LEMONold     LEMON-MM old (N=72), MMORF, 1 mm            (T1w + T2w; LEMON DTI tensor)

A third candidate, the IIT Human Brain Atlas, was **dropped**: its ``IITmean_t1`` is
skull-stripped (brain only), and charm / BEM / electrode placement / the leadfield all
need an intact head, so it cannot yield a forward model. Its tensor lives on FSL's
MNI152 grid, so it would pair with sub-MNI152NLin6; FSL's own HCP1065 tensor (same grid,
1065 subjects) was preferred.

Neither template ships raw DWI (OMM and FSL HCP1065 have only *fitted* tensors; IIT's "HARDI"
file is 28 spherical-harmonic ODF coefficients), and there is no ``.bval``/``.bvec``
anywhere, so QSIPrep/QSIRecon cannot run. No ``dwi/`` folder is staged. Instead, WM
anisotropy is obtained by **injecting the fitted tensor straight into the derivatives
tree** at the path the orchestrator's ``anisotropy`` stage gates on -- see
``inject_tensor`` below. That stage is gated purely on the file existing (there is no
``HAS_DWI`` check), so writing it before launching is all that is needed.

Copies here are **byte-faithful**: MNI's ``.nii``
is gzipped and the ``.nii.gz`` files copied verbatim, with no nibabel round-trip. The cohort stagers use ``common.clean_voxel_size``
to snap a float32 voxel-size artifact, but both templates already have exact voxel sizes
(0.5 and 1.0), so cleaning would be a pure no-op on the geometry while needlessly
rewriting MNI's int16 + ``scl_slope``/``scl_inter`` intensity scaling. ``assert_clean_
geometry`` asserts the precondition that lets us skip it.

Runs INSIDE the parrot_mri_reconstruction image (the host has no nibabel), with the
template source root mounted read-only at /src and the target BIDS root read-write at
/dst. Launch via bin/stage.sh.
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

from common import write_dataset_description, write_participants_tsv

SRC_ROOT = Path("/src")  # dir holding the *_DIR folders below
DST_ROOT = Path("/dst")  # BIDS root; Parrot's derivatives/ is nested underneath

MNI_DIR = "mni_icbm152_nlin_asym_09b"
OMM_DIR = "Oxford-MM-1"
FSL_DIR = "FSL_standard"      # copied from $FSLDIR/data/standard (FSL 6.0.6.5); not in the image
HCP_DIR = "HCP_T1w_averaged"
LEMON_DIR = "LEMON_templates/templates"  # in-house MMORF build, see LEMON_templates/README.md

MNI_URL = "https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/"
OMM_URL = "https://git.fmrib.ox.ac.uk/fsl/oxford-mm-templates"
FSL_URL = "https://fsl.fmrib.ox.ac.uk/fsl/"
HCP_DESCRIPTION = "HCP template from Nicola"  # unpublished lab average: no URL
LEMON_COHORTS = {"young": 152, "old": 72}       # cohort -> number of subjects

SUBJECTS = ["sub-MNI09b", "sub-OMM1", "sub-MNI152NLin6", "sub-HCP07", "sub-LEMONyoung", "sub-LEMONold"]

# Orchestrator override columns, IN POSITIONAL ORDER (parsed by position:
# col4=skip-T2-registration, col5=no-neck, col6=mp2rage).
OVERRIDE_COLS = ["skip_t2_registration", "no_neck", "mp2rage"]
# The published templates bottom out at z = -72 mm, i.e. no usable neck coverage, so charm
# must get --noneck. No staged T1 is a raw MP2RAGE UNI (LEMON's is already MPRAGEised).
DEFAULT_OVERRIDE = {"skip_t2_registration": False, "no_neck": True, "mp2rage": False}
# LEMON tissue reaches the FOV floor at z = -109 mm, like the LEMON subjects (no_neck=false),
# and its T2 template already shares the T1's voxel grid, so charm need not register it.
SUBJECT_OVERRIDES: dict[str, dict[str, bool]] = {
    f"sub-LEMON{c}": {**DEFAULT_OVERRIDE, "no_neck": False, "skip_t2_registration": True}
    for c in LEMON_COHORTS
}


# =============================================================================
# byte-faithful copying
# =============================================================================

def assert_clean_geometry(path: Path) -> nib.Nifti1Image:
    """Assert a source volume needs no header hygiene, so a byte copy is safe.

    The cohort stagers snap float32 voxel-size noise (1.0000009 -> 1.0) because
    FastSurfer's surf-stage conform rejects vox_size > 1.0. Templates are published on
    exact grids, so instead of rewriting the file we *check* the precondition -- and fail
    loudly if a future source ever violates it, rather than silently shipping a header
    FastSurfer will choke on.
    """
    img = nib.load(path)
    # Compare in float32 (the header's type): 0.7 mm is stored as 0.69999999, which is exact.
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)
    if not np.array_equal(zooms, np.round(zooms, 4).astype(np.float32)):
        raise ValueError(f"{path.name}: voxel sizes {zooms} are not exact; needs cleaning")
    if zooms.max() > 1.0:
        raise ValueError(f"{path.name}: voxel size {zooms.max()} > 1.0 breaks FastSurfer conform")
    if img.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3D anatomical, got shape {img.shape}")
    return img


def copy_nii(src: Path, dst: Path) -> None:
    """Copy a NIfTI byte-faithfully, gzipping a bare ``.nii`` on the way.

    No nibabel round-trip: the header (including MNI's int16 ``scl_slope``/``scl_inter``
    intensity scaling) reaches the destination bit-for-bit.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".gz":
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as fh_in, gzip.open(dst, "wb") as fh_out:
            shutil.copyfileobj(fh_in, fh_out, length=16 << 20)


def write_sidecar(dst_nii: Path, source: Path, url: str | None, description: str) -> None:
    """Write the BIDS .json sidecar recording provenance for a staged volume."""
    meta = {
        "Sources": [str(source)],
        **({"SourceDatasetURL": url} if url else {}),
        "Description": description,
        "GeneratedBy": [{"Name": "parrot stage.sh templates", "Description": __doc__.splitlines()[0]}],
    }
    dst_nii.with_name(dst_nii.name.replace(".nii.gz", ".json")).write_text(json.dumps(meta, indent=2))


def stage_volume(src: Path, dst: Path, url: str, description: str) -> None:
    assert_clean_geometry(src)
    copy_nii(src, dst)
    write_sidecar(dst, src, url, description)
    print(f"  {dst.name:32s} <- {src.name}")


# =============================================================================
# subjects
# =============================================================================

def stage_mni09b() -> None:
    """ICBM152 2009b hires: T1w + T2w (charm) + PDw (archival)."""
    sub, src, out = "sub-MNI09b", SRC_ROOT / MNI_DIR, DST_ROOT / "sub-MNI09b" / "anat"
    print(f"\n=== staging {sub} (ICBM152 2009b, 0.5 mm) ===")
    stage_volume(src / "mni_icbm152_t1_tal_nlin_asym_09b_hires.nii",
                 out / f"{sub}_T1w.nii.gz", MNI_URL, "ICBM152 2009b nonlinear asymmetric T1w template, 0.5 mm")
    stage_volume(src / "mni_icbm152_t2_tal_nlin_asym_09b_hires.nii",
                 out / f"{sub}_T2w.nii.gz", MNI_URL, "ICBM152 2009b nonlinear asymmetric T2w template, 0.5 mm")
    # PDw is archival: Parrot auto-discovers only T1w/T2w, so this is never consumed.
    stage_volume(src / "mni_icbm152_pd_tal_nlin_asym_09b_hires.nii",
                 out / f"{sub}_PDw.nii.gz", MNI_URL, "ICBM152 2009b nonlinear asymmetric PDw template, 0.5 mm (archival)")


def stage_omm1() -> None:
    """Oxford-MM-1: T1w (whole head) + FLAIR (archival) + DTI sourcedata.

    The second OMM contrast is a T2-FLAIR, not a T2. charm keys on CSF signal, which
    FLAIR nulls by construction, so feeding it would actively mislead the segmentation.
    Naming it ``_FLAIR`` keeps the recon T1-only: Parrot auto-discovers T1w/T2w only and
    no longer consults FLAIR at all.
    """
    sub, src, out = "sub-OMM1", SRC_ROOT / OMM_DIR, DST_ROOT / "sub-OMM1" / "anat"
    print(f"\n=== staging {sub} (Oxford-MM-1, 1 mm) ===")
    stage_volume(src / "OMM-1_T1_head.nii.gz",
                 out / f"{sub}_T1w.nii.gz", OMM_URL, "Oxford-MM-1 whole-head T1 template, 1 mm")
    stage_volume(src / "OMM-1_T2_FLAIR_head.nii.gz",
                 out / f"{sub}_FLAIR.nii.gz", OMM_URL,
                 "Oxford-MM-1 whole-head T2-FLAIR template, 1 mm (archival; NOT a T2 -- FLAIR nulls CSF, which charm needs)")

    copy_dti_sourcedata(src, OMM_DTI, OMM_URL, "Oxford-MM-1", "sub-OMM1")


def stage_mni152nlin6() -> None:
    """FSL MNI152 6th-generation head + FSL's HCP1065 DTI tensor (same 1 mm grid)."""
    sub, src, out = "sub-MNI152NLin6", SRC_ROOT / FSL_DIR, DST_ROOT / "sub-MNI152NLin6" / "anat"
    print(f"\n=== staging {sub} (FSL MNI152 6th gen, 1 mm) ===")
    stage_volume(src / "MNI152_T1_1mm.nii.gz", out / f"{sub}_T1w.nii.gz", FSL_URL,
                 "FSL MNI152 6th-generation nonlinear T1 template (whole head), 1 mm")
    copy_dti_sourcedata(src, HCP1065_DTI, FSL_URL, "FSL HCP1065", sub)


def stage_hcp07() -> None:
    """HCP T1w average, 0.7 mm (the copy with the empty space above the head cropped)."""
    sub, src, out = "sub-HCP07", SRC_ROOT / HCP_DIR, DST_ROOT / "sub-HCP07" / "anat"
    print(f"\n=== staging {sub} (HCP average, 0.7 mm) ===")
    stage_volume(src / "HCP_07template0_cropped.nii.gz", out / f"{sub}_T1w.nii.gz", None,
                 f"{HCP_DESCRIPTION}: T1w average, 0.7 mm")


def stage_lemon(cohort: str) -> None:
    """LEMON-MM template (in-house MMORF build from LEMON MP2RAGE + T2 + DTI).

    T1w is the template's own MPRAGEised T1 (tuned at p85 for an averaged image), so
    mp2rage stays false and ingest does not MPRAGEise it a second time.
    """
    sub, n = f"sub-LEMON{cohort}", LEMON_COHORTS[cohort]
    name = f"LEMON-MM-{cohort}"
    src, out = SRC_ROOT / LEMON_DIR / name, DST_ROOT / sub / "anat"
    print(f"\n=== staging {sub} ({name}, N={n}, 1 mm) ===")
    label = f"{name} template (MMORF, N={n} LEMON subjects, built in-house)"
    stage_volume(src / f"{name}_T1_MPRAGEised.nii.gz", out / f"{sub}_T1w.nii.gz", None,
                 f"{label}: MPRAGEised T1 (UNI x INV2 weight), 1 mm")
    stage_volume(src / f"{name}_T2_head.nii.gz", out / f"{sub}_T2w.nii.gz", None,
                 f"{label}: T2w whole head, 1 mm")
    copy_dti_sourcedata(src, LEMON_DTI[cohort], "", label, sub)


def copy_dti_sourcedata(src: Path, dti: dict, url: str, label: str, sub: str) -> None:
    """Copy a template's fitted tensor + its shipped validation maps into sourcedata."""
    sd = DST_ROOT / "sourcedata" / dti["dir"]
    sd.mkdir(parents=True, exist_ok=True)
    names = [dti[k] for k in ("tensor", "FA", "L1", "L2", "L3", "V1", "mask") if dti.get(k)]
    for name in names:
        shutil.copyfile(src / name, sd / name)
    (sd / "README.md").write_text(
        f"# {label} fitted DTI (sourcedata)\n\n"
        f"Copied verbatim from `{src}`{f' ({url})' if url else ''}.\n\n"
        f"`{dti['tensor']}` is a *fitted* tensor -- there is no raw DWI for this\n"
        "template, so QSIPrep/QSIRecon cannot run. It is converted (FSL -> MRtrix component\n"
        "order, image -> scanner-RAS frame) and injected into\n"
        f"`derivatives/dwitensor/{sub}/` by `utils/staging/templates.py`, which is where the\n"
        "orchestrator's `anisotropy` stage picks it up. The other files are shipped\n"
        "references (brain mask, and eigenvalue/FA maps where available) for that conversion.\n"
    )
    print(f"  sourcedata/{dti['dir']}/  <- tensor + validation references")


# =============================================================================
# OMM DTI tensor -> injected derivatives/dwitensor
# =============================================================================

# File names of each template's fitted tensor and its shipped validation maps.
# mask=None -> the brain mask is the tensor's nonzero voxels.
OMM_DTI = {"dir": "omm1_dti", "tensor": "OMM-1_DTI_tensor.nii.gz", "FA": "OMM-1_DTI_FA.nii.gz",
           "L1": "OMM-1_DTI_L1.nii.gz", "L2": "OMM-1_DTI_L2.nii.gz", "L3": "OMM-1_DTI_L3.nii.gz",
           "V1": "OMM-1_DTI_V1.nii.gz", "mask": "OMM-1_DTI_mask_average.nii.gz", "fa_min": 0.35}
HCP1065_DTI = {"dir": "mni152nlin6_hcp1065_dti", "tensor": "FSL_HCP1065_tensor_1mm.nii.gz",
               "FA": "FSL_HCP1065_FA_1mm.nii.gz", "L1": "FSL_HCP1065_L1_1mm.nii.gz",
               "L2": "FSL_HCP1065_L2_1mm.nii.gz", "L3": "FSL_HCP1065_L3_1mm.nii.gz",
               "V1": "FSL_HCP1065_V1_1mm.nii.gz", "mask": None,
               # averaging 1065 subjects caps FA at ~0.54, so 0.35 leaves too few WM voxels
               "fa_min": 0.20}
# No shipped eigenvalue/FA maps: order is checked by positive-definiteness, FA is recomputed.
LEMON_DTI = {c: {"dir": f"lemon_{c}_dti", "tensor": f"LEMON-MM-{c}_DTI_head.nii.gz",
                 "mask": f"LEMON-MM-{c}_DTI_brain_mask.nii.gz", "fa_min": 0.25}
             for c in LEMON_COHORTS}

# FSL stores the lower triangle in the order (xx, xy, xz, yy, yz, zz); the Parrot
# consumer (containers/parrot_forward_solvers/dti_to_conductivity_tensors.py) wants
# MRtrix order (xx, yy, zz, xy, xz, yz). This index maps the former onto the latter.
FSL_TO_MRTRIX = [0, 3, 5, 1, 2, 4]

# --- structure-tensor frame test, tuning constants (see decide_tensor_frame) ---
ST_ERODE_ITER = 3         # stay off the brain edge, where FA gradients are meaningless
ST_GRAD_SIGMA = 1.5       # voxels; pre-smoothing before the FA gradient
ST_TENSOR_SIGMA = 2.0     # voxels; the structure tensor's averaging window
ST_TUBE_PERP = 0.40       # lam1/lam0: both perpendicular directions must be sampled (tube, not sheet)
ST_TUBE_AXIS = 0.40       # lam2/lam1: the axis eigenvalue must be clearly the smallest
ST_OBLIQUE = 0.35         # |axis_x| and |axis_z| must BOTH exceed this (see below)
ST_MIN_VOXELS = 2000      # too few oblique tube voxels -> the test has no power
ST_MIN_MARGIN = 0.02      # absolute mean |V1.axis| difference required
ST_MIN_TSTAT = 10.0       # and it must be this many standard errors from zero


def fsl6_to_mrtrix6(d6: np.ndarray) -> np.ndarray:
    """(..., 6) FSL tensor components -> (..., 6) MRtrix component order."""
    return d6[..., FSL_TO_MRTRIX]


def mrtrix6_to_mat(d6: np.ndarray) -> np.ndarray:
    """(..., 6) MRtrix components (xx, yy, zz, xy, xz, yz) -> (..., 3, 3) symmetric."""
    M = np.zeros(d6.shape[:-1] + (3, 3), dtype=np.float64)
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        M[..., i, j] = d6[..., k]
        M[..., j, i] = d6[..., k]
    return M


def mat_to_mrtrix6(M: np.ndarray) -> np.ndarray:
    """(..., 3, 3) symmetric -> (..., 6) MRtrix components."""
    return np.stack([M[..., i, j] for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]], axis=-1)


def fa_from_mat(M: np.ndarray) -> np.ndarray:
    """Fractional anisotropy of a batch of symmetric 3x3 tensors (frame-invariant)."""
    ev = np.linalg.eigvalsh(M)
    md = ev.mean(-1, keepdims=True)
    num = np.sqrt((3.0 / 2.0) * ((ev - md) ** 2).sum(-1))
    den = np.sqrt((ev ** 2).sum(-1))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def verify_component_order(d6_fsl: np.ndarray, src: Path, dti: dict, mask: np.ndarray) -> None:
    """Assert the FSL->MRtrix reindex reproduces the shipped eigenvalue maps.

    Eigenvalues are invariant under the frame question below, so this isolates and
    validates the *component order* on its own. Without shipped maps, fall back to
    positive-definiteness: a wrong order puts off-diagonals on the diagonal, and almost
    no voxel stays positive-definite (LEMON: 100% vs 0%).
    """
    d6 = fsl6_to_mrtrix6(d6_fsl)
    ev = np.linalg.eigvalsh(mrtrix6_to_mat(d6))  # ascending
    if "L1" not in dti:
        nz = mask & (np.abs(d6).sum(-1) > 0)
        frac = float((ev[nz][:, 0] > 0).mean())
        print(f"    no shipped eigenvalue maps; positive-definite fraction in mask = {frac:.4f}")
        if frac < 0.95:
            raise ValueError(f"only {frac:.1%} of voxels positive-definite; component order is wrong")
        return
    for shipped_name, ours in (("L1", ev[..., 2]), ("L2", ev[..., 1]), ("L3", ev[..., 0])):
        shipped = np.asarray(nib.load(src / dti[shipped_name]).dataobj, dtype=np.float64)
        # FSL zeroes the shipped maps where the fit is non-positive (19 HCP1065 voxels);
        # skip those -- the anisotropy consumer treats them as isotropic anyway.
        keep = (shipped != 0) | (ours == 0)
        err = np.abs(shipped - ours)[keep].max()
        print(f"    {shipped_name}: max|shipped - reordered| = {err:.3e}  ({int((~keep).sum())} zeroed voxels skipped)")
        if err > 1e-8:
            raise ValueError(
                f"FSL->MRtrix reindex {FSL_TO_MRTRIX} does not reproduce {shipped_name} "
                f"(max err {err:.3e}); the source component order is not what we assume."
            )


def decide_tensor_frame(mats: np.ndarray, fa: np.ndarray, mask: np.ndarray, affine: np.ndarray,
                        fa_min: float) -> bool:
    """Decide whether the tensor components need a frame change, and return True if so.

    FSL expresses tensor components in the **image** frame; the Parrot consumer reads
    them in **scanner-RAS**. OMM's (and FSL MNI152's) affine direction matrix is diag(-1, 1, 1), so if the
    image-frame reading holds, the RAS tensor is ``R S R^T`` with ``R = diag(-1, 1, 1)``
    -- i.e. ``xy`` and ``xz`` flip sign.

    Getting this wrong is *silent*: a reflection preserves every eigenvalue, so FA/MD/L1
    checks pass either way, and it even preserves axis-aligned tracts, so the usual
    corpus-callosum (L-R) and corticospinal (S-I) sanity checks pass too. Left-right
    symmetry tests are degenerate here as well -- the ambiguity **is** the mirror.

    So we decide it against a reference whose frame is unambiguous: the local geometry of
    the FA map itself. Fibre bundles are tubular, so FA is near-constant along the bundle
    axis and falls off across it; the FA gradient is therefore perpendicular to the axis,
    and the axis is the *smallest*-eigenvalue eigenvector of the FA structure tensor
    ``G_sigma * (grad FA)(grad FA)^T``. That comes purely from spatial derivatives mapped
    through the affine, so its frame is fixed by definition.

    We then score both hypotheses by mean ``|V1 . axis|`` over voxels where the axis is
    well defined (tubular, not sheet-like) *and* clearly oblique -- ``|axis_x|`` and
    ``|axis_z|`` both substantial, because an axis-aligned voxel is invariant under the
    flip and carries no information.
    """
    print("\n  --- component-frame test (structure tensor of FA) ---")
    A = affine[:3, :3]

    # 1. FA structure tensor, with gradients expressed in WORLD axes:
    #    grad_world = A^-T grad_voxel  ->  (g_vox @ inv(A)) row-wise.
    fa_s = ndimage.gaussian_filter(np.where(mask, fa, 0.0), ST_GRAD_SIGMA)
    g_vox = np.stack(np.gradient(fa_s), axis=-1)
    g = g_vox @ np.linalg.inv(A)
    S = np.empty(fa.shape + (3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(i, 3):
            Sij = ndimage.gaussian_filter(g[..., i] * g[..., j], ST_TENSOR_SIGMA)
            S[..., i, j] = Sij
            S[..., j, i] = Sij

    # 2. Candidate voxels: WM core, safely inside the brain (edge gradients are artefact).
    interior = ndimage.binary_erosion(mask, iterations=ST_ERODE_ITER)
    cand = interior & (fa > fa_min)  # white-matter core only
    idx = np.nonzero(cand)
    lam, vec = np.linalg.eigh(S[idx])          # ascending eigenvalues
    lam0, lam1, lam2 = lam[:, 2], lam[:, 1], lam[:, 0]   # largest -> smallest
    axis = vec[:, :, 0]                         # eigenvector of the SMALLEST eigenvalue

    with np.errstate(divide="ignore", invalid="ignore"):
        tube = (np.nan_to_num(lam1 / lam0) > ST_TUBE_PERP) & (np.nan_to_num(lam2 / lam1) < ST_TUBE_AXIS)
    oblique = (np.abs(axis[:, 0]) > ST_OBLIQUE) & (np.abs(axis[:, 2]) > ST_OBLIQUE)
    sel = tube & oblique
    n = int(sel.sum())
    print(f"    candidate WM voxels {cand.sum()} -> tubular {int(tube.sum())} -> oblique {n}")
    if n < ST_MIN_VOXELS:
        raise ValueError(f"only {n} oblique tubular voxels (< {ST_MIN_VOXELS}); frame test has no power")

    # 3. Score both hypotheses. The flipped V1 is exactly diag(-1,1,1) @ V1, so the two
    #    scores are a paired comparison on the same voxels.
    axis_s = axis[sel]
    v1 = np.linalg.eigh(mats[idx[0][sel], idx[1][sel], idx[2][sel]])[1][:, :, 2]
    dot_plain = np.abs((v1 * axis_s).sum(-1))
    v1_flip = v1 * np.array([-1.0, 1.0, 1.0])
    dot_flip = np.abs((v1_flip * axis_s).sum(-1))

    d = dot_flip - dot_plain
    margin, sem = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    tstat = margin / sem if sem > 0 else np.inf
    print(f"    mean |V1.axis|  as-is (scanner-RAS) = {dot_plain.mean():.4f}")
    print(f"    mean |V1.axis|  flipped (xy,xz)     = {dot_flip.mean():.4f}")
    print(f"    paired margin (flipped - as-is)     = {margin:+.4f}  (SEM {sem:.4f}, t = {tstat:+.1f}, n = {n})")

    if abs(margin) < ST_MIN_MARGIN or abs(tstat) < ST_MIN_TSTAT:
        raise ValueError(
            f"frame test INCONCLUSIVE: margin {margin:+.4f} (need |margin| >= {ST_MIN_MARGIN} "
            f"and |t| >= {ST_MIN_TSTAT}). Refusing to guess -- investigate before injecting."
        )
    flip = margin > 0
    print(f"    DECISION: {'FLIP xy/xz (components were in the image frame)' if flip else 'NO FLIP (components already scanner-RAS)'}")

    # Secondary, more general read of the same data: the strict discriminability
    # condition is |axis_x| large AND the axis not purely x-aligned. Reported only as a
    # consistency check on the (narrower) |x| & |z| criterion actually used above.
    gen = (np.abs(axis[:, 0]) > ST_OBLIQUE) & (np.hypot(axis[:, 1], axis[:, 2]) > ST_OBLIQUE) & tube
    if gen.sum() >= ST_MIN_VOXELS:
        a2 = axis[gen]
        w = np.linalg.eigh(mats[idx[0][gen], idx[1][gen], idx[2][gen]])[1][:, :, 2]
        m2 = float((np.abs(((w * np.array([-1.0, 1.0, 1.0])) * a2).sum(-1)) - np.abs((w * a2).sum(-1))).mean())
        print(f"    cross-check on the general oblique set (n = {int(gen.sum())}): margin {m2:+.4f}"
              f" -> {'FLIP' if m2 > 0 else 'NO FLIP'} ({'agrees' if (m2 > 0) == flip else 'DISAGREES'})")
        if (m2 > 0) != flip:
            raise ValueError("the two oblique-voxel criteria disagree on the frame; refusing to guess")
    return flip


def inject_tensor(sub: str, dti: dict, url: str, label: str) -> None:
    """Convert a template's fitted DTI tensor and write it where ``anisotropy`` looks for it.

    Space is the easy half: the tensor shares its affine exactly with the template T1,
    which we stage byte-faithfully as the BIDS T1w, and which ``ingest.py`` copies
    unchanged into ``raw/<sub>/T1.nii.gz``. Mesh space *is* that
    world space, so the spatial transform is the identity -- the same situation as the
    HCP path, which likewise writes ``space-T1`` directly. What is left is the two
    *component* conventions: order (``verify_component_order``) and frame
    (``decide_tensor_frame``).
    """
    print(f"\n=== injecting {sub} DTI tensor into derivatives/dwitensor ===")
    src = DST_ROOT / "sourcedata" / dti["dir"]
    t1 = DST_ROOT / sub / "anat" / f"{sub}_T1w.nii.gz"

    timg = nib.load(src / dti["tensor"])
    t1img = nib.load(t1)
    if not np.allclose(timg.affine, t1img.affine, atol=0, rtol=0):
        raise ValueError(f"{sub} tensor affine differs from the staged T1w affine; identity assumption broken")
    if timg.shape != t1img.shape + (6,):
        raise ValueError(f"unexpected tensor shape {timg.shape} (expected {t1img.shape + (6,)})")

    d6_fsl = np.asarray(timg.dataobj, dtype=np.float64)
    if dti["mask"]:
        mask = np.asarray(nib.load(src / dti["mask"]).dataobj) > 0.5
    else:
        mask = np.abs(d6_fsl).sum(-1) > 0
    print("  component ORDER: assuming FSL (xx,xy,xz,yy,yz,zz) -> MRtrix via", FSL_TO_MRTRIX)
    verify_component_order(d6_fsl, src, dti, mask)

    d6 = fsl6_to_mrtrix6(d6_fsl)
    mats = mrtrix6_to_mat(d6)

    shipped_fa = "FA" in dti
    fa = (np.asarray(nib.load(src / dti["FA"]).dataobj, dtype=np.float64) if shipped_fa
          else fa_from_mat(mats))
    if decide_tensor_frame(mats, fa, mask, timg.affine, dti["fa_min"]):
        # R S R^T with R = diag(-1, 1, 1): only the off-diagonals touching x change sign.
        d6[..., 3] *= -1.0   # xy
        d6[..., 4] *= -1.0   # xz
        mats = mrtrix6_to_mat(d6)

    # Sanitize exactly as bin/make_dwitensor.sh does: a single non-finite component would
    # poison the batched eigh downstream, so zero the whole voxel.
    bad = ~np.isfinite(d6).all(axis=-1)
    if bad.any():
        d6[bad] = 0.0
        mats[bad] = 0.0
    print(f"  non-finite voxels zeroed: {int(bad.sum())}")

    # FA recomputed from what we are about to write must match the shipped map.
    if shipped_fa:
        fa_ours = fa_from_mat(mats)
        keep = mask & (fa != 0)  # FSL zeroes FA at a few mask-edge voxels (9 in HCP1065)
        fa_err = float(np.abs(fa_ours - fa)[keep].max())
        print(f"  FA check skips {int((mask & (fa == 0)).sum())} voxels zeroed in the shipped map")
        print(f"  max|FA(recomputed) - FA(shipped)| inside mask = {fa_err:.3e}")
        if fa_err > 1e-5:
            raise ValueError(f"recomputed FA disagrees with the shipped map (max err {fa_err:.3e})")

    out = DST_ROOT / "derivatives" / "dwitensor" / sub
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{sub}_space-T1_model-dti_tensor.nii.gz"
    nib.save(nib.Nifti1Image(d6.astype(np.float32), timg.affine, timg.header), dst)
    (out / f"{sub}_space-T1_model-dti_tensor.json").write_text(json.dumps({
        "Sources": [f"sourcedata/{dti['dir']}/{dti['tensor']}"],
        **({"SourceDatasetURL": url} if url else {}),
        "Description": (f"{label} fitted DTI tensor, injected in place of a dwitensor-stage fit "
                        "(the template ships no raw DWI, so QSIPrep/QSIRecon cannot run). Converted "
                        "from FSL component order to MRtrix (xx,yy,zz,xy,xz,yz) and into the "
                        "scanner-RAS frame; spatial transform is the identity because the tensor "
                        "shares its world frame with the T1 the mesh is built in."),
        "GeneratedBy": [{"Name": "parrot stage.sh templates", "Description": "utils/staging/templates.py"}],
    }, indent=2))
    print(f"  wrote {dst}")


# =============================================================================

STAGERS = {"sub-MNI09b": stage_mni09b, "sub-OMM1": stage_omm1,
           "sub-MNI152NLin6": stage_mni152nlin6, "sub-HCP07": stage_hcp07,
           **{f"sub-LEMON{c}": (lambda c=c: stage_lemon(c)) for c in LEMON_COHORTS}}
TENSORS = {"sub-OMM1": (OMM_DTI, OMM_URL, "Oxford-MM-1"),
           "sub-MNI152NLin6": (HCP1065_DTI, FSL_URL, "FSL HCP1065"),
           **{f"sub-LEMON{c}": (LEMON_DTI[c], "", f"LEMON-MM-{c}") for c in LEMON_COHORTS}}


def main() -> None:
    # Optional subject args stage only those, so adding a template never rewrites the
    # inputs (and injected tensors) of subjects that are already processed.
    selected = sys.argv[1:] or SUBJECTS
    unknown = set(selected) - set(SUBJECTS)
    if unknown:
        raise SystemExit(f"unknown subjects {sorted(unknown)}; choose from {SUBJECTS}")
    for sub in selected:
        STAGERS[sub]()
    write_dataset_description(
        DST_ROOT,
        "Brain templates (staged for Parrot)",
        source_url=[MNI_URL, OMM_URL, FSL_URL],
    )
    write_participants_tsv(
        DST_ROOT,
        SUBJECTS,
        override_cols=OVERRIDE_COLS,
        subject_overrides=SUBJECT_OVERRIDES,
        default_override=DEFAULT_OVERRIDE,
    )
    # Last, so a failed frame test leaves a complete, usable BIDS dataset behind and only
    # blocks the (optional) anisotropy extra.
    for sub in selected:
        if sub in TENSORS:
            inject_tensor(sub, *TENSORS[sub])
    print("\nDone.")


if __name__ == "__main__":
    main()
