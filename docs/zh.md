# Face Motion · 从视频到 MetaHuman 面部动画

[下载唯一的完整版 ZIP](https://github.com/wolegequwangge/GNM-to-MetaHuman/raw/refs/heads/main/dist/face_motion-0.2.1.zip) · [校验值](../dist/SHA256SUMS) · [测试范围](testing.md) · [English](../README.md)

![输入、GNM 拟合、MetaHuman 结果、控制器投影和五条曲线](preview.webp)

演示输入为 Google LLC（GNM Team）使用 Veo 生成的[合成人物](https://github.com/google/GNM/blob/7f9126625a6d22b625c8645f2a6a956ede1d5006/gnm/prediction/fitter/sample_data/README.md)，已缩放并与渲染结果合成，适用 [Apache 2.0](GNM-LICENSE.txt)。最右侧是 Epic 控制板的离线投影。Blender 中提供的是烘焙网格和可编辑曲线。

## 致谢

感谢 [Google GNM 团队](https://github.com/google/GNM) 分享头部模型、面部追踪工具和 Video Fitter，让我们能从单目视频中重建面部表演。

感谢 [Epic Games](https://www.unrealengine.com/ue-on-github) 在 Unreal Engine、MetaHuman 和 [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic) 上的工作。借助他们的面部绑定系统和 DNA 工具，我们能将这段表演转成可编辑的 MetaHuman 动画。

## 能拿到什么

- Google GNM 提供单目视频追踪和时序几何。每段视频拟合一个中性身份。
- 项目将上游几何拟合到 MetaHuman 区域 PCA，更新绑定姿态和各级网格，用 OpenRigLogic 写出 `A_face.dna`。
- PyTorch 根据几何、投影、轮廓和时序约束反求表情。输出 `direct.csv` 的 251 条 Raw 通道，以及独立的头部姿态 `head_pose.csv`。部分通道固定为零。求解采用统一预设，未经过 OpenXR 表情映射。
- Blender 中导入 29,835 个顶点的面部网格。形态键用于播放。修改曲线后需要重新烘焙。没有实时控制面板、可操纵的完整骨架、材质、头发或音频。

## 首次安装

当前是 Linux x86-64 和 NVIDIA CUDA 的预览版，实测环境为 Blender 4.5.3 LTS 和 RTX 2080。首次安装请预留充足空间，Google 的模型及元数据约 1.96 GB，另外还有两套 Python 环境、编译文件和缓存。

1. 按 [Epic 的说明](https://www.unrealengine.com/ue-on-github)申请 Unreal Engine 源码访问权并完成 GitHub 授权。确保命令行 Git 可以通过 HTTPS 访问授权仓库且无需临时交互。许可和账号操作由你完成。
2. 准备支持 CUDA 12 的驱动、系统 Python 3.11 以上版本及 venv、Python 3.12 及开发头文件、Git、curl、C++ 编译器、make 和带 uclampset 的 util-linux。需要可读取 k10temp 的 Tctl 或 coretemp 的 Package id 0。
3. 在 Blender 的编辑 → 偏好设置 → 插件 → 右上角菜单 → 从磁盘安装，选上面的 ZIP 并启用。首次安装勾选允许联网。
4. 在 3D 视图按 N 打开 **Face Motion**，点击 **Install / Verify**。插件会准备独立环境，获取指定版本的源码和模型、编译绑定、校验文件并检测 CUDA。看到 **Setup verified** 后可以求解。离线时只校验已有环境。用 **Open Job Log** 查看进度。
5. 默认运行目录为 `~/.local/share/face-motion/v1`，可提前在插件偏好设置中修改。使用可信、独立的路径。插件不会改动 Blender 的 Python。安装包不包含任何 Epic 资产或 Google 权重。

## 跑一段视频

选择可写的 **Output parent** 和本地 **Video**，再设置 **Frame limit**。建议从 384 × 480、10 fps、单人无遮挡的短片开始。当前仅处理开头 5–100 帧，支持 MP4、MOV、AVI、MKV。点击 **Solve Video**，完成后点 **Import Performance**，选中模型按小键盘句号聚焦，空格播放。解算时保持 Blender 开启。

打开曲线编辑器，在 **Raw Controls** 里选 `jawOpen` 等曲线编辑。用 **Export Raw CSV** 另存文件。让 **Result** 指向原始结果，在 **Edited CSV** 里选修改后的文件。点击 **Rebake Edited CSV**，再导入新结果对比。每次都会创建新目录。

单个运行目录只允许一个后台任务。温控默认 68°C 暂停、降至 64°C 继续、74°C 中止。任务采用低占空比，首次编译和求解较慢。重新点安装可以重试 Google 权重下载。出现错误请提供脱敏日志、系统、显卡及 Blender 版本，勿上传个人视频、账号令牌或受限资产。

独立求解器、安装器和项目文档采用 [MIT + NO CLAUDE（MITNC-1.0）](../LICENSE)，排除 Anthropic 及条款列明的关联方，允许其他合规用户商用。调用 Blender API 的插件部分继续使用 [GPL-3.0-or-later](../face_motion/LICENSE)。详见[许可范围及旧版本说明](../LICENSING.md)。外部软件、模型和资产各自适用原有条款。完整来源见[英文说明](../README.md#credits)。
