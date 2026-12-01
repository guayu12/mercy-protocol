# avatar.vrm

`AvatarSample_B` by VRoid Project, (c) pixiv Inc. — https://vroid.pixiv.help/hc/ja/articles/4402394424089-AvatarSample-A-B-C

License: [VRM Public License 1.0](https://vrm.dev/licenses/1.0/) — per the model's embedded metadata:
redistribution allowed, modification and redistribution allowed, commercial use by corporations allowed, credit not required.

Modification: embedded textures re-encoded to cut file size (20.5 MB -> 13.6 MB): the 2048px thumbnail is a 512px JPEG,
opaque RGB textures are JPEG q92, the rest are re-optimized PNG. Geometry, materials, expressions and spring bones are unchanged.

To use your own character, export a VRM (e.g. from [VRoid Studio](https://vroid.com/en/studio)) and replace `avatar.vrm`.
VRM 0.x and 1.0 files both work.

## Quaternius 动作

`motions/ual_idle.vrma` 和 `motions/ual_talking.vrma` 分别来自 Quaternius Universal Animation Library Standard 的 `Idle_Loop` 和 `Idle_Talking_Loop`，许可为 CC0 1.0。[作者发布页](https://quaternius.com/packs/universalanimationlibrary.html) · [CC0 许可](https://creativecommons.org/publicdomain/zero/1.0/)

源文件为 `Unreal-Godot/UAL1_Standard.glb`，原 ZIP 的 SHA-256 为 `cc73fc4e495b82958207316596317a3f40b9fa38065bde1027937452da537724`。本仓库使用 `frontend/scripts/ual2vrma.mjs` 离线转换为每秒 30 帧的 VRMA。

### 登记同类公共片段

把转换后的 VRMA 放在 `frontend/public/vrm/motions/`，在 `backend/core/public_motions.json` 增加一个以动作 ID 为键的条目。沿用相邻条目的字段填写菜单名、发言语义、允许模式、文件名、原片段和专注取景（`hands` 或 `unchanged`）。前端读取这份目录绑定文件、生成菜单和请求白名单，后端读取同一文件过滤能力并构造提示。重新构建前端并让后端重新加载目录即可生效。

目录的 `bodyScope` 决定上半身（`upper`）或全身（`full`）。样本面向 VRM 1.0，采用 30 Hz、米制、+Z 朝前、标准中立轴上的局部四元数。目标需有双侧上臂、前臂和手。上半身片段只采样躯干、头颈和双臂；全身片段另需髋、双侧大腿、小腿和足，采样腿部旋转，以目标与源腿长比例迁移相对髋位移。表情、指姿、道具和足部 IK 由各自的专用通道处理。其他采样率、非标准骨架、需要硬接触约束的编舞，须先转换并校准。

`motions/dance.vrma` 来自本项目授权的 Mercy 工坊 `vrm-activity-v1/vrma/dance.vrma`，由该目录的 `export-vrma.py` 从小寻原有舞步采样导出。两位角色在陪伴模式共用动作 ID `dance`；小寻保留原始带身体轨的舞步数据作为加载回退。新增外部来源时请在本文件注明作者和授权。
