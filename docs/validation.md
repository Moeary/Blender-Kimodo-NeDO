# 从动作到布料 · Integration tests

[中文首页](../README.md) · [English](README.en.md)

## Environment

The integration run used Blender 5.2.5 LTS on Windows, two private HTTP endpoints and two separate Ascend 910C devices. Each worker saw one device. Kimodo used the SOMA-RP v1.2 model and its text encoder. NeDO used the 2026-12-08 checkpoint, a learned update on Ascend and Warp physics on the CPU.

All meshes in these tests are procedural. The tests operate in new background scenes. Keep output paths separate from production caches. Do not run the test scripts inside a working scene. For these source tests use a Blender profile where this extension is not already enabled. Configure API URLs and tokens through the environment before starting Blender.

## Reproduce

Run from the repository root. Change `blender` to the path of your Blender executable if necessary. The first four commands need no GPU service.

```sh
python -B -m unittest discover -v -s tests
python -B scripts/build.py
blender -b --python-exit-code 1 --python tests/package_blender.py -- dist/kimodo_nedo-1.0.0.zip
blender -b --python-exit-code 1 --python tests/mesh_blender.py
blender -b --python-exit-code 1 --python tests/motion_blender.py
blender -b --python-exit-code 1 --python tests/cloth_blender.py -- dist/cloth-test
blender -b --python-exit-code 1 --python tests/bridge_blender.py -- dist/bridge-test
```

The last three commands require, respectively, Kimodo, NeDO and both services. The first run may load large model files. Allow several minutes for the encoder to initialize.

## Recorded observations

| Check | Result on the tested configuration |
| --- | --- |
| Motion | Text, start pose and two endpoint poses each imported as a 90-sample action over Blender frames 1–90 at 30 fps. |
| Cloth | Five scenes produced 7, 7, 19, 48 and 48 MDD samples. All 129 evaluated samples matched the saved solver coordinates in the test. |
| Earlier Ascend solver vs API | Positions matched element for element in the five scenes, as did the midpoints in the first three. The input arrays were also compared. |
| Motion drives cloth | 60 frames at 30 fps, 144 vertices, 12 pins. Maximum Chest displacement from its initial position was 1.2061 m. Maximum pin displacement error along any axis was 1.49 × 10⁻⁷ m. |

The bridge checks the world-space motion of every pinned vertex at each frame against the displacement of the generated Chest joint. The collider copies position only. This measures the transfer of motion through the constraint, solver and MDD player. It does not measure the visual fit of a garment on a character or guarantee cross-device bitwise equality.

The [offline scene and comparison script](demo.md) add a triangle intersection check. In the separate replay of this coarse mesh, 57 of 60 frames had intersecting triangles with the original 2 mm body contact radius despite every cloth vertex remaining outside the sphere. At 5.5 mm this count fell to zero. Only the demonstration uses the adjusted radius.

The [Kimodo](https://huggingface.co/Moear/Kimodo-Ascend) and [NeDO](https://huggingface.co/Moear/NeDO-Ascend) model cards describe numerical comparisons and separate performance measurements. Prompt generation, model startup and network latency are outside the cloth solver timing.
