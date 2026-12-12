# Blender · Kimodo + NeDO

在 Blender 里生成或补间骨骼动作，让角色的动画网格驱动布料，再把结果烘焙到本地 MDD 缓存。插件只需要 Blender 自带的 Python。推理和模拟可以放在同一台机器，也可以各用一台。

**[下载插件 ZIP](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/latest/download/kimodo_nedo-1.0.0.zip)** · [校验和](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/latest/download/kimodo_nedo-1.0.0.zip.sha256) · [English](docs/README.en.md) · [复现实卡联动](docs/validation.md)

**[下载离线 Blender 示例](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/Kimodo-NeDO-demo.zip)** · [场景说明与复算方法](docs/demo.md)。解压后直接打开 `Kimodo-NeDO.blend`，可离线查看 60 帧动作与布料。包内也有可上传至 NeDO 网页的输入和 910C 参考结果。

![胸骨带动碰撞球及布料的同步回放](docs/bridge.gif)

[下载 30 fps 演示](https://github.com/Moeary/Blender-Kimodo-NeDO/releases/download/v1.0.0/bridge.mp4) · 左侧是生成动作的 30 骨简图，右侧放大了胸骨驱动的碰撞球与布片。这段回放由实际骨骼和布点坐标绘制，源动作共 60 帧。

| 独立服务 | Blender 默认地址 | 作用 | 实测与部署 |
| --- | --- | --- | --- |
| [Kimodo-API](https://github.com/Moeary/Kimodo-API) | `http://127.0.0.1:18682` | 文本、首帧续写、首尾补间，返回 SOMA 骨架动画 | [Kimodo-Ascend](https://huggingface.co/Moear/Kimodo-Ascend) |
| [NeDO-API](https://github.com/Moeary/NeDO-API) | `http://127.0.0.1:19118` | 处理衣片、固定点和动态碰撞体，返回顶点缓存 | [NeDO-Ascend](https://huggingface.co/Moear/NeDO-Ascend) |

## 安装与连接

1. 在服务仓库按显卡选择部署方式。NVIDIA 优先使用 Pixi，Ascend 优先使用对应的 ARM64 容器。只需要动作或布料时可以只开其中一项。浏览服务根地址可独立试用网页。
2. 在 Blender 5.2 或更高版本的偏好设置中允许网络访问。进入 **获取扩展 → 右上角菜单 → 从磁盘安装**，选择发布页的 `kimodo_nedo-1.0.0.zip`。GitHub 的 Source code ZIP 供开发使用。
3. 在 3D 视图按 **N**，打开 **Kimodo + NeDO → API · 服务连接**。填写两个服务的根地址，省略 `/v1`。若服务启用了 `API_TOKEN`，填入对应的原始令牌，分别点击检查按钮。地址留空会使用环境变量或上表默认值。
4. 建议先保存工程。布料缓存目录可用相对于工程的 `//` 路径，也可填绝对路径。移动工程时一起移动外部 MDD 文件。

服务在远端时，示例中的 `your-server` 换成自己的 SSH 主机。两项服务在不同主机时各开一条隧道。

```sh
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18682:127.0.0.1:18682 -L 127.0.0.1:19118:127.0.0.1:19118 your-server
```

## 串起动作与布料

1. 在 **Kimodo · 动作生成** 里选 **文本**。试用 `A person walks forward.`，设为 2 秒，点击 **生成 SOMA 预览**。任务在后台运行，完成前保持在同一场景和物体模式。
2. 需要控制姿态时，选择 SOMA 或兼容的 PMX 姿态骨架。**首帧续写** 取起始帧，**首尾补间** 取两个端点。30 fps 场景从第 1 到 90 帧对应模型的第 0 到 89 帧。输出 FPS 调整动作的采样密度，保留场景帧率。**保留为动作源** 可以把当前预览留在场景中用于下一次生成。
3. 若使用 PMX，选择目标骨架后烘焙并检查脚底、朝向与比例。也可以使用已安装的 Auto-Rig Pro 配置 Remap。按角色调整[骨名映射](kimodo_nedo/motion/soma-pmx.json)。请先在工程副本中试验重定向。
4. 为角色准备随动作变形且拓扑固定的身体网格。选择它作为 NeDO 碰撞体。用 **网格转布料** 制作衣片，或从 Marvelous Designer 项目、PAC 或 OBJ 导入。检查单位、固定点、缝线和初始穿插。
5. 在预览仍可用时点 **沿用动作帧段**。在 **NeDO · 布料烘焙** 先短段试算，再烘焙目标帧段。可选半帧缓存会在相邻整帧之间多保留一个样本。

**帧段同步只复制时间范围。** 角色需要完成绑定或重定向，碰撞体才会随骨架运动。仓库内的[联动测试](tests/bridge_blender.py)用约束将一个球形碰撞体绑定到 `Chest`，从零构建衣片，无需下载角色素材。

在布料高级设置中点 **导出求解输入 · NPZ**，可在本地保存当前采样输入，再上传到 NeDO 网页调整参数。网页留空迭代次数可保留逐帧设置，填写一个数值会覆盖整段。该文件包含网格和运动数据，请只传给可信的服务。

## 数据与权限

- 插件向 Kimodo 发送提示词、参数及可选骨骼姿态，向 NeDO 发送数值数组。接口不要求上传整个 `.blend`。本地工程可能保存提示词和重跑参数。
- 会话令牌只保存在当前进程中，不写入工程。带令牌的 HTTP 连接只接受本机回环地址，远程请使用 HTTPS 或 SSH 隧道。
- 批处理可在启动 Blender 前分别提供 `KIMODO_API_URL`、`NEDO_API_URL`、`KIMODO_API_TOKEN` 和 `NEDO_API_TOKEN`。已保存的地址优先，环境令牌只用于对应的环境地址或默认地址。
- PMX、VMD 和第三方重定向功能可能需要用户自行安装匹配的插件。映射并非对每个自定义骨架都适用。

## 开发与许可

Python 3.11+ 可运行客户端测试并生成扩展包。Blender 测试及复现条件见[验证说明](docs/validation.md)。

```sh
python -B -m unittest discover -v -s tests
python -B scripts/build.py
```

原创插件代码采用 [GPL-3.0-or-later](LICENSE)。SOMA 参考骨架、转换说明和第三方归属见 [NOTICE](kimodo_nedo/NOTICE.txt)。两个独立服务各有自己的代码及模型许可。本项目为社区集成，与模型作者无官方隶属关系。
