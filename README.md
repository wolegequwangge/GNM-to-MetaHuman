# GNM to MetaHuman · Face Motion

Fit a short monocular video to **one MetaHuman identity and editable facial animation** in Blender. The solver writes a face DNA file, head motion, and 251 raw control channels. Play the baked mesh, edit curves in the Graph Editor, then rebake.

[**Download Face Motion 0.2.1**](https://github.com/wolegequwangge/GNM-to-MetaHuman/raw/refs/heads/main/dist/face_motion-0.2.1.zip) · [SHA-256](dist/SHA256SUMS) · [中文说明](docs/zh.md) · [Test procedure](docs/testing.md)

![Synthetic input, GNM fit, fitted MetaHuman, control board and five synchronized raw curves](docs/preview.webp)

*Google Veo synthetic sample from Google LLC (GNM Team), resized and composited with our renders. The face board is an offline projection of Epic's MetaHuman Control Rig. The Blender extension displays a mesh and F-curves. [Sample and credits](#credits)*

## Acknowledgements

Thank you to the [Google GNM team](https://github.com/google/GNM) for sharing the head model, tracking tools and Video Fitter we use to reconstruct facial performances.

Thanks to [Epic Games](https://www.unrealengine.com/ue-on-github) for Unreal Engine, MetaHuman and [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic). Their work on facial rigs and DNA makes it possible to turn those performances into editable MetaHuman animation.

## What the solver does

1. **Track the video.** [Google GNM](https://github.com/google/GNM) GLR Small tracks 729 landmarks. GMR initializes five frames. Google's JAX Video Fitter estimates the shared identity, expression, camera and pose.
2. **Build the character.** We register the neutral GNM surface, fit regional MetaHuman PCA coefficients in PyTorch, update the bind pose and LOD meshes, and write a new face DNA using [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic).
3. **Recover the performance.** We solve MetaHuman raw controls against 3D geometry, projected landmarks and contours with temporal regularization. This path skips OpenXR blendshape conversion. A shared preset controls the objective. Some of the 251 output channels stay at zero by design.
4. **Edit in Blender.** The importer separates head motion from the animated mesh. Edits to raw curves take effect after a rebake. No live Control Rig, armature, hair, textures or audio are included.

## Before installing

This is an experimental **Linux x86-64 + NVIDIA CUDA** release. Tested on Blender 4.5.3 LTS and an RTX 2080. Windows, macOS and other GPUs are untested. Start with a constant-frame-rate, single-person clip, a clear face in frame one and no cuts. Use **5–100 frames**. The frame limit takes the beginning of the clip. A 384 × 480 video at 10 fps is a good first test.

- Set up [Epic's Unreal Engine GitHub access](https://www.unrealengine.com/ue-on-github) first. Git must already be able to fetch the authorized UE repository over HTTPS without prompts. Review and accept any required terms yourself. The installer does not request tokens or accept licenses.
- Install a CUDA 12 compatible NVIDIA driver, Git, curl, a C++ compiler, make, util-linux with `uclampset`, and system Python 3.11+ at `/usr/bin/python3` with venv support. Use Python 3.12 with development headers for the solver. The installer uses uv, bootstrapping it if needed. It can install CMake and SWIG if absent.
- Allow substantial disk space for two Python environments, compilation and model caches. The five Google model files alone total about 1.96 GB. A fresh setup needs access to GitHub, Epic's CDN, Python package indexes, PyTorch and Hugging Face.
- The included CPU guard needs a readable k10temp Tctl or coretemp Package id 0 sensor. It runs one job per runtime on one CPU with a conservative duty cycle. A job pauses at 68 °C, resumes at 64 °C, and exits at 74 °C. It refuses to run without a supported sensor. This slows setup and solving considerably.

## Install and solve

1. Download the **extension ZIP** above and leave it zipped. In Blender open **Edit → Preferences → Add-ons → ▾ → Install from Disk**. Select the ZIP and enable Face Motion.
2. In Preferences enable **Allow Online Access** for initial setup. Open **3D Viewport → N → Face Motion**. Click **Install / Verify**. Wait for **Setup verified**. The first run fetches pinned source revisions, stages the required Epic files, builds the Python bindings, downloads and checks Google weights, and tests both CUDA backends. Keep Blender open. **Open Job Log** shows progress.
3. Pick an existing writable **Output parent**, then a local **Video** (MP4, MOV, MKV or AVI). Set **Frame limit**, click **Solve Video**, and wait for **Ready**. Click **Import Performance**. Use the numpad period to frame the selected face and Space to play.
4. Select the mesh, open the Graph Editor and find a raw channel such as `jawOpen`. Edit its keys, **Export Raw CSV** to a new file, set **Edited CSV** to that file, keep **Result** on the original solve, then click **Rebake Edited CSV**. Import the new result to compare.

Setup and solving run in external processes. The default runtime is `~/.local/share/face-motion/v1`. Change it in the add-on preferences before installing if needed. Use a dedicated, trusted directory. Offline mode verifies existing files only. The extension does not install packages inside Blender Python. Each solve uses a new `face-*/result` folder. Video frames, weights and generated DNA stay local. Only load results and DNA you trust.

| Output | Contents |
| --- | --- |
| A_face.dna | Fitted character identity and rig data |
| direct.csv | Frame, seconds and 251 CTRL_expressions channels |
| direct.npy, bind.npz | Baked vertices and mesh registration |
| head_pose.csv | Rigid rotation and translation in metres |
| summary.json | Frame count, frame rate and DNA checksum |

## Troubleshooting

- **Epic checkout fails** — check your GitHub organization membership and noninteractive Git credentials. The installer uses a pinned Unreal Engine manifest. No user credentials belong in an issue.
- **Interrupted model download** — run **Install / Verify** again. A partial Google download can resume. Files are checked for length and SHA-256 before replacement.
- **Missing sensor or high temperature** — check the job log and runtime `motion_fit/temperature.csv`. Let the CPU cool before retrying.
- **Cold start** — native compilation and the first JAX run can take time. The full clean installation has not yet been validated on a second machine. See [test scope](docs/testing.md).

## Credits

This independent project is not affiliated with Google or Epic Games. The standalone solver, installer and project docs use [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). The Blender Python add-on remains [GPL-3.0-or-later](face_motion/LICENSE). See the [license map](LICENSING.md) for the exact scope and earlier releases. The extension archive contains our code and dependency specifications. Third-party software, models and assets remain subject to their respective terms. No Unreal Engine source, Epic PCA files, template DNA, model weights, or private captures are in the archive.

- [Google GNM](https://github.com/google/GNM), [GNM Head](https://huggingface.co/google/gnm-v4), [GLR](https://huggingface.co/google/glr-v4), [GMR](https://huggingface.co/google/gmr-v4).
- Preview input from [Google LLC (GNM Team), synthetic clip set 02](https://github.com/google/GNM/blob/7f9126625a6d22b625c8645f2a6a956ede1d5006/gnm/prediction/fitter/sample_data/README.md), [Apache 2.0](docs/GNM-LICENSE.txt). The face board uses an approximate reverse projection of GUI values for visualization.
- [Epic Games OpenRigLogic](https://github.com/EpicGames/OpenRigLogic) and MetaHuman. Unreal Engine access and applicable terms are managed by Epic.
