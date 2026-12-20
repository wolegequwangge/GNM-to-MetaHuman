# Licensing from Face Motion 0.2.1

This distribution contains two programs that communicate through command-line arguments and files. The Blender add-on can import and edit a performance without running the solver. The solver can run as a standalone program without Blender.

| Component | Repository path | Inside the Blender ZIP | License |
| --- | --- | --- | --- |
| Standalone solver, installer and weight downloader | backend/ | backend/ | LicenseRef-MITNC-1.0 |
| Blender interface, importer and CSV exporter | face_motion/ | Top-level Python files and manifest | GPL-3.0-or-later |
| Blender integration test | tests/blender_video.py | Not included | GPL-3.0-or-later |
| Build script, standalone tests and original documentation | Remaining project files, except third-party material | Not included | LicenseRef-MITNC-1.0 |

In the repository the MITNC text is in LICENSE and the GPL text is in face_motion/LICENSE. In the ZIP the add-on's GPL is in LICENSE and the solver's MITNC text is in backend/LICENSE. The extension manifest describes the Blender add-on only. The restrictions of MITNC do not apply to the GPL component.

[MITNC-1.0](https://github.com/the-shop/mitnc) means MIT + NO CLAUDE. Section 2 excludes Anthropic, PBC and the parties specified there. Commercial use is allowed for other licensees subject to its terms. This is a source-available license. See the complete license for conditions on redistribution, derived works and independent users.

[Version 0.2.0](https://github.com/wolegequwangge/GNM-to-MetaHuman/tree/9e4e4e59c1fb205a60c3aca592efa53a55064bba) was distributed under GPL-3.0-or-later. This change does not revoke those grants. See the [Blender FAQ](https://www.blender.org/support/faq/) for guidance on Blender Python scripts.

External libraries, model files, Google sample material and Epic assets retain their own terms. See the credits in the repository README and docs/GNM-LICENSE.txt for the sample license.
