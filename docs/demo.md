# Kimodo + NeDO · 离线场景 / Offline scene

[下载示例 / Download](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/Kimodo-NeDO-demo.zip) · [SHA-256](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/Kimodo-NeDO-demo.zip.sha256) · [插件 / Extension](https://github.com/Moeary/Blender-Kimodo-NeDO) · [NeDO-API](https://github.com/Moeary/NeDO-API)

![第 39 帧的实际渲染，左侧为动作，右侧为碰撞球与布片特写 / Frame 39](demo-39.webp)

## 打开工程

1. 解压 `Kimodo-NeDO-demo.zip`，在 Blender 5.2 或更新版本中打开 `Kimodo-NeDO.blend`。工程停在第 39 帧。按 **Shift + ←** 回到第一帧，按空格播放。用 **F12** 渲染当前帧。
2. 左侧是从 Kimodo 动作采集的 30 个关节点，胸骨带动碰撞球与 12 个固定点。右侧把同一布片和球体转向镜头并放大 5.1 倍。金色圆点标记固定位置。
3. 60 帧、30 fps，全部关键帧和形态键都已保存在工程里。离线播放无需插件、API、模型、外部缓存或自动执行脚本。若要在自己的角色上重定向，请从插件获得完整 SOMA 动作。示例只保留关节位置，缺少 77 骨原始旋转。

## 用自己的设备复算

启动 [NeDO-API](https://github.com/Moeary/NeDO-API) 后，在[默认网页](http://127.0.0.1:19118/)上传 `bridge-input.npz`。迭代框留空，关闭半帧，运行并下载结果。若只验证布料，不用启动 Kimodo。

- `bridge-motion.json` 保存 Blender 世界坐标系中的关节点位置，单位为米，保留六位小数。动作由 Kimodo SOMA-RP v1.2 生成，提示词为 `A person walks forward.`，种子 123，30 步。
- `bridge-input.npz` 包含 144 个布点、242 个三角面、12 个固定点以及随胸骨平移的碰撞球。每帧 8 个子步，每子步迭代 8 次。
- `bridge-reference.npz` 是 Ascend 910C 上 [NeDO-API v1.0.0](https://github.com/Moeary/NeDO-API/releases/tag/v1.0.0) 的实测坐标。`positions` 形状为 `(60, 144, 3)`，单位为米，类型为 float32。该文件只供比对。
- `check_demo.py` 可选。在解压目录执行下方命令。第一条逐帧校验工程，第二条额外读取自己下载的结果。将 `result.npz` 替换成实际文件名，将 `blender` 换成可执行文件路径。只运行已核验来源的脚本。

```sh
blender -b --factory-startup --disable-autoexec Kimodo-NeDO.blend --python-exit-code 1 --python check_demo.py
blender -b --factory-startup --disable-autoexec Kimodo-NeDO.blend --python-exit-code 1 --python check_demo.py -- result.npz
```

脚本会报告逐顶点欧氏距离的平均值、最大值、固定点最大单轴误差和发生相交的帧号。跨硬件的误差只作观测，脚本不设统一合格线。

在一次 RTX 4070 Laptop GPU 网页复算中，固定点最大误差为 0，60 个整数帧均未检出布片与球体相交。与 910C 的参考轨迹相比，所有 8,640 个顶点样本（含固定点）的平均距离为 0.538 毫米，第 95 百分位为 2.268 毫米，最大值为 10.292 毫米，出现在第 25 帧。只统计自由顶点时平均为 0.587 毫米。CUDA 浮点归约顺序可能随运行改变，复算结果会有差异。

### 为什么另算一次布料

[原联动测试](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md)和 [MP4](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/bridge.mp4) 记录了固定点跟随效果。在这个低面数样例里，即使顶点都在碰撞球外，三角面仍可能穿过球面。用同一段记录复算，仅把 `body_contact_radius` 从 2 毫米增至 5.5 毫米，`cloth_contact_radius` 保持 2 毫米，阻尼不变。910C 上检测到相交的整数帧由 57/60 降至 0/60。工程重开后两处布片也均通过 60 帧检查。这个设置只针对本例，未改服务默认值。检测范围限于布片和球体的三角面，不含帧间运动、自碰撞或完整衣物。

## English

Extract the ZIP and open `Kimodo-NeDO.blend` in Blender 5.2 or later. The file opens at frame 39. Press **Shift + Left Arrow** to rewind, **Space** to play and **F12** to render. The two-second scene uses native keys at 30 fps. Playback needs no extensions, model files, servers, external caches or script execution.

The left view shows 30 sampled joint positions from Kimodo SOMA-RP v1.2. A sphere follows Chest translation and the gold markers show the 12 pins. The right view rotates the same mesh toward the camera and magnifies it 5.1 times. Use the extension for the full SOMA rotation data needed for retargeting.

To replay the solve, start [NeDO-API](https://github.com/Moeary/NeDO-API), upload `bridge-input.npz` on its [local page](http://127.0.0.1:19118/), leave iterations blank, disable half frames and download the result. Kimodo can remain offline.

| File | Contents |
| --- | --- |
| `bridge-motion.json` | World positions in metres, rounded to six decimals. Prompt `A person walks forward.`, seed 123, 30 steps. |
| `bridge-input.npz` | 144 cloth vertices, 242 triangles, 12 pins and an animated sphere. Eight substeps and eight iterations per substep. |
| `bridge-reference.npz` | Measured Ascend 910C output from NeDO-API v1.0.0. Float32 `positions` in metres with shape `(60, 144, 3)`. |
| `check_demo.py` | Optional Blender check. Inspect the script first and use the commands above in the extracted directory. Replace `blender` and `result.npz` with your executable and download paths. |

The second command also reports mean and peak vertex distances from the reference, maximum pin error per axis and frames with triangle intersections. Differences across devices are reported without prescribing an acceptance threshold.

One RTX 4070 Laptop GPU run through the web UI had zero pin error and zero intersecting whole frames. Across 8,640 vertex samples including pins, distances from the 910C result averaged 0.538 mm and reached 2.268 mm at the 95th percentile. The peak was 10.292 mm at frame 25. Excluding pinned vertices, the mean was 0.587 mm. CUDA reduction order can vary between runs.

The original MP4 illustrates motion transfer. Coarse triangles can cross a collider even with all vertices outside. The scene uses a new solve of the recorded motion. Changing only the body contact radius from 2 to 5.5 mm, with cloth radius at 2 mm and unchanged damping, reduced intersecting whole frames from 57/60 to 0/60 on this 910C example. The check covers the cloth and collider at saved frames, excluding subframes, self-collisions and other garments. Service defaults are unchanged.

Original demo and verification script © 2026 Moeary · [GPL-3.0-or-later](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/LICENSE). No weights are included.
