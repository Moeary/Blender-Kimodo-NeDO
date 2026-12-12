# Kimodo + NeDO for Blender

[Get the Blender extension](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/latest/download/kimodo_nedo-1.0.0.zip) · [SHA-256](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/latest/download/kimodo_nedo-1.0.0.zip.sha256) · [中文](../README.md) · [Integration tests](validation.md)

Generate or in-between motion, retarget it to a rig and bake cloth against an animated mesh. The add-on uses the Python interpreter shipped with Blender. Run the two servers together or independently. Each has its own browser UI and API documentation.

**[Download the offline Blender scene](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/Kimodo-NeDO-demo.zip)** · [Playback and comparison guide](demo.md). Extract the ZIP and open `Kimodo-NeDO.blend` to inspect 60 frames without the extension or servers. The bundle includes the NeDO web input and an Ascend 910C reference result.

![A generated walk and a synchronized close-up of the pinned cloth](bridge.gif)

[Full 30 fps clip](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/bridge.mp4) · The left pane shows 30 sampled joints. The right pane follows a sphere constrained to the Chest joint and the simulated cloth. The replay uses the actual coordinates from all 60 source frames.

| Service | Default root URL | Output | Ascend results |
| --- | --- | --- | --- |
| [Kimodo-API](https://github.com/Moeary/Kimodo-API) | `http://127.0.0.1:18682` | SOMA motion | [Benchmarks and deployment](https://huggingface.co/Moear/Kimodo-Ascend) |
| [NeDO-API](https://github.com/Moeary/NeDO-API) | `http://127.0.0.1:19118` | Cloth vertex caches | [Benchmarks and deployment](https://huggingface.co/Moear/NeDO-Ascend) |

## Connect

1. Follow the service READMEs to install with Pixi on NVIDIA or run the ARM64 image on Ascend. Check each server in your browser. If you need only one workflow, start just that server.
2. Use Blender 5.2 or later. Enable online access in Preferences. Under **Get Extensions**, open the menu and choose **Install from Disk**. Select the release file `kimodo_nedo-1.0.0.zip`. The source archive has a different layout.
3. In a 3D Viewport, press **N** and open **Kimodo + NeDO → API · 服务连接**. Enter the two base URLs without `/v1`. For each authenticated server, enter its raw token. Click each connection check. The current panel labels are in Chinese.
4. Save the Blender file or set an absolute path for the cloth cache. Move the MDD files with the project if you relocate it.

For remote services, forward both loopback ports. Replace `your-server` with your SSH destination. Use separate commands for separate hosts.

```sh
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18682:127.0.0.1:18682 -L 127.0.0.1:19118:127.0.0.1:19118 your-server
```

## Work through a shot

1. Under **Kimodo · 动作生成**, choose **文本** for text only. Try `A person walks forward.` for two seconds. Click **生成 SOMA 预览**. Keep the same scene active in Object Mode while the result loads.
2. For **首帧续写**, pose a compatible SOMA or PMX source at the start frame. For **首尾补间**, pose it at both ends. At 30 fps, Blender frames 1 and 90 map to model indices 0 and 89. Output sampling density can change while scene fps stays fixed. **保留为动作源** keeps a preview rig for later use.
3. Bake to a PMX target or prepare a Remap setup for Auto-Rig Pro if installed. Inspect scale, orientation and foot placement on a copy of the project. Custom rigs may need changes to the [bone map](../kimodo_nedo/motion/soma-pmx.json).
4. Select an animated, constant-topology body mesh as the NeDO collider. **网格转布料** creates cloth panels from a mesh. The importer also supports selected Marvelous Designer project and PAC formats, plus OBJ. Check units, seams, pin groups and initial contact.
5. With the preview still active, choose **沿用动作帧段** to copy its frame range to NeDO. The collider needs its own rig binding or constraint to move. Test a short range, then bake the full simulation. Half-frame caching adds one intermediate sample between adjacent frames.

The [bridge test](../tests/bridge_blender.py) creates a procedural collider constrained to the generated Chest bone and a cloth grid with a pinned edge. It needs no character asset. In the advanced cloth settings, **导出求解输入 · NPZ** writes the numerical solver input locally for use with the NeDO web page. Leaving iterations blank in the browser preserves keyframed iterations. A number overrides the track for the entire simulation.

## Privacy and compatibility

- Motion prompts, parameters and optional poses go to Kimodo. Mesh, constraint and motion arrays go to NeDO. The Blender file stays local. Saved scenes may contain a prompt and replay parameters. Share any exported arrays only with trusted services.
- Tokens entered in the add-on are scoped to the service URL and the running session. Use HTTPS or a loopback SSH tunnel for authenticated access.
- Before launching Blender, batch users can set `KIMODO_API_URL`, `NEDO_API_URL`, `KIMODO_API_TOKEN` and `NEDO_API_TOKEN`. Saved URLs take precedence. Environment tokens are used only with their corresponding environment or default endpoint.
- PMX, VMD and retargeting features may require compatible third-party add-ons. Model files and third-party rigs are not bundled.

## Build

Run the following from the repository root with Python 3.11 or later.

```sh
python -B -m unittest discover -v -s tests
python -B scripts/build.py
```

Original code is distributed under [GPL-3.0-or-later](../LICENSE). See the [notices](../kimodo_nedo/NOTICE.txt) for SOMA references and third-party terms. The services and their weights have separate licenses. This is an independent integration.
