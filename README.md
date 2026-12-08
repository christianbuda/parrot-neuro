<p align="center">
  <img src="assets/logo.png" alt="Parrot logo" width="280">
</p>

<h1 align="center">Parrot</h1>

<p align="center">
  <strong>Subject-specific brain modeling, from MRI to EEG forward models.</strong>
</p>

Parrot turns anatomical MRI into detailed head models and leadfields: matrices
that describe how electrical activity inside the brain appears at scalp
electrodes. It brings reconstruction, meshing, and forward solvers into one
container-based pipeline, with a Python interface for exploring the results.

The reconstruction pipeline currently ends at the forward model. JAX-based
neural-mass simulation and EEG/BOLD parameter fitting are being developed in
`parrot_neuro.optimization`, toward an integrated brain simulation workflow.

## What it produces

- **Subject anatomy:** cortical and deeper brain surfaces, tissue labels, and
  multi-resolution atlases, using tools including FastSurfer, FreeSurfer,
  SimNIBS, and HippUnfold.
- **EEG forward models:** electrode positions, sampled dipoles, head meshes,
  and leadfields computed with OpenMEEG and DUNEuro.
- **Structural connectivity:** when diffusion MRI is available, QSIPrep and
  QSIRecon feed tractography-based connectomes and diffusion tensor processing.
- **Artifact source models:** eye and muscle source geometry and leadfields
  for future EEG noise simulation.
- **Quality-control reports:** per-subject visual checks and a group overview
  to help inspect the outputs.

Heavy processing runs in containers. Outputs are organized as BIDS derivatives,
with manifests recording which files each stage produced and which image it used.

## Getting started

### Requirements

- Linux with Bash and a running Docker installation.
- A [BIDS](https://bids.neuroimaging.io/) dataset containing a T1-weighted MRI
  for each subject. T2, FLAIR, and diffusion MRI are optional.
- A free [FreeSurfer license](https://surfer.nmr.mgh.harvard.edu/registration.html),
  saved as `license.txt` at the dataset root.
- For GPU processing, an NVIDIA GPU with Docker GPU support. Use `--gpus none`
  for CPU-only execution.

Apptainer is also supported for HPC systems; see the
[LEONARDO guide](hpc/leonardo/README.md).

### Run the pipeline

```bash
git clone https://github.com/christianbuda/parrot-neuro.git
cd parrot-neuro

mkdir -p /path/to/bids/derivatives
./bin/run_reconstruction.sh /path/to/bids /path/to/bids/derivatives participant \
    --participant-label 010002 \
    --threads 16 \
    --gpus all \
    --dipole-seed 42
```

Replace the dataset path and subject ID with your own. Omit
`--participant-label` to process all subjects. Missing container images are
downloaded automatically on the first run; no local build is needed.

Completed stages are skipped on subsequent runs using their success logs under
`derivatives/logs/sub-<ID>/`. The final QC stage runs again to reflect the latest
outputs.

### Inspect the results

Open `derivatives/qc/sub-<ID>/index.html` for a subject's QC report, or
`derivatives/qc/index.html` for the group overview. The
[output directory guide](bin/legend_of_files.txt) describes the full derivatives
layout and is also copied into the output directory on each run.

## Reading a subject in Python

The Python API reads existing pipeline outputs. Install it from the repository
with Python 3.12 or newer:

```bash
python -m pip install -e .
```

```python
from parrot_neuro import Subject

s = Subject("/path/to/bids", "010002")
print(s.outputs)                         # Browse registered outputs
print(s.available_leadfields())

s.set_electrodes(["Cz", "Fz", "Pz"])
leadfield = s.load.leadfield("duneuroCGAL-2.0mm")
```

Pass the dataset root, containing `derivatives/`, rather than the derivatives
directory itself. You can also set `PARROT_BIDS_ROOT` and construct a subject
with `Subject(subject_id="010002")`.

- `s.path` locates original files; `s.load` reads them into Python.
- Loaded leadfields follow the selected electrode order and are
  average-referenced across those electrodes. `s.set_electrodes(None)` restores
  the default selection.
- Anatomy, dipoles, metadata, and leadfields are loaded lazily and cached.
  Copy cached objects before modifying them; `s.clear_cache()` releases them.
- File access requires output manifests under `derivatives/manifests/sub-<ID>/`.
  Older datasets need their manifests populated before using the API.

See [the Python walkthrough](examples/subject_usage.py) for anatomy,
connectivity, EEG/BOLD access, and further details.

## Reproducibility and containers

[bin/images.sh](bin/images.sh) is the shared source of image versions. External
images are pinned by digest, and Parrot images share a release version recorded
in the output manifests. For image compatibility and SIF cache migration, see
the [HPC image-version notes](hpc/leonardo/README.md#image-versions).

To rebuild Parrot's images after changing container code:

```bash
./bin/build.sh
```

## Acknowledgments

Parrot builds on the work of the neuroimaging community, including FastSurfer,
FreeSurfer, FSL, SimNIBS, HippUnfold, MNE-Python, OpenMEEG, DUNEuro, QSIPrep,
QSIRecon, and the [CBIG toolbox](https://github.com/ThomasYeoLab/CBIG).
