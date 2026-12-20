# Testing Face Motion

Run from the checkout with Python 3.11 or newer.

```sh
python3 build.py
(cd dist && sha256sum -c SHA256SUMS)
python3 -m unittest discover -s tests
```

The offline tests cover download resumption, cache reuse, failed checksum handling, a server refusing a range request and consistency between the ZIP and the source files.

## Blender integration

Use a trusted, prepared runtime and the original 100-frame Google GNM synthetic sample. This command uses a fresh Blender configuration, creates a new output directory and starts a GPU solve. The output path must not already exist. Blender's file selection property is set through bpy. The script calls the same operators as the panel and polls the background job while Blender is in batch mode.

```sh
export BLENDER_USER_RESOURCES="$(mktemp -d)"
sample="$HOME/.local/share/face-motion/v1/.gnm/gnm/prediction/fitter/sample_data/video/set_03/clip_01.mp4"
blender --background --factory-startup --offline-mode --threads 1 --python-exit-code 1 \
  --python tests/blender_video.py -- dist/face_motion-0.2.0.zip "$sample" ./face-motion-test
```

The script verifies 6,000 Google fitter steps, the generated DNA digest, 100 shape keys, 251 Raw curves, 7 pose channels, all world-space vertices on every frame and a CSV round trip. It saves a .blend file and verification.json. The thresholds of 0.001 mm for world positions and 1e-6 for exported control values test numerical transfer to Blender. They do not measure how closely the reconstructed person matches a real person.

## Scope

The development machine uses pre-existing Python environments, native bindings, model files and a JAX compilation cache. The Blender check runs from the video with a new result folder. Dependency resolution was tested separately for both Python environments. The installer downloaded GLR Small metadata and model data from Google and checked their SHA-256 hashes. A completely empty runtime including an independent Epic login, all downloads and a full native rebuild has not been tested end to end. No comparison to MetaHuman Animator or live UE playback is claimed.
