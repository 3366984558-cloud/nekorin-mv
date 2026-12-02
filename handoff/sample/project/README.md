# 样片工程：怎样在新检出的仓库里重新导出

整段样片都是脚本：Blender 里没有手摆的关键帧，每一帧都是时间 t 的函数（`scene.py`），所以换一台机器、换一个目录跑同样的命令，出来的是同一支片。

## 需要

- **Blender 4.5 LTS**（实测 4.5.13，macOS Apple M3／Metal）。Windows／Linux 上 Cycles 用 CUDA／OptiX／HIP 也行：把 `scene.py` 里 `setup_render()` 的 `compute_device_type = 'METAL'` 改成你的设备。
- **ffmpeg**，要带 libass 和 libx264（烧字幕用）。
- **Python 3** 带 numpy、Pillow（只在重新生成针织凹凸图时用）。

## 一条命令出样片

在仓库根目录：

```bash
# 1. 渲帧：一拍两帧的定格节奏，只渲需要换姿的帧（约 260 张，1920×1080）
blender -b --factory-startup -P handoff/sample/project/scene.py -- \
    --out handoff/sample/project/frames --twos --spp 48

# 2. 拼片：补齐定格停顿帧、截同一段 WAV、烧中文字幕
python3 handoff/sample/project/make_sample.py --frames handoff/sample/project/frames \
    --out handoff/sample/taki-sample.mp4
```

- 先看效果可以加 `--preview`（960×540、24 采样，一帧约 3–7 秒）。
- 只渲几帧：`--only 0,200,352,466`；断点续渲：`--skip-existing`。
- 本机（M3、10 核 GPU）正式渲染约 20–30 秒一帧。

## 文件

| 文件 | 管什么 |
|---|---|
| `scene.py` | 布景（桌布、卡、骨头、背景板、灯、相机）、动作时间表（`oscar_state`、`taki_state`、`strand_state`、`light_state`、`camera_state`）、渲染循环。顶部 docstring 写了这段讲什么 |
| `puppet.py` | 两只毛线手：metaball 手形、17 根骨头、numpy 蒙皮；`pose()` 带掌心压陷和绒毛压平 |
| `yarnkit.py` | 针织（`knit_legs`）、三股捻线（`ply_paths`）、扫管成网格（`tube_mesh`）、绒毛（`fuzz_curves`、`StrandFuzz`）、针织凹凸图（`knit_heightmap`） |
| `looks.py` | 材质：线（螺旋股纹＋绒光）、针织网格、绒毛、照片、「热」——接触点附近的暖光 |
| `make_sample.py` | 帧 → MP4：定格补帧、WAV 同区间、SRT 平移后用 libass 烧进画面 |
| `textures/knit_height.png` | 针织凹凸图；重做：`python3 -c "import sys;sys.path.insert(0,'handoff/sample/project');import yarnkit as y;y.knit_heightmap('handoff/sample/project/textures/knit_height.png')"`，再转置（`scene` 期望针柱沿 x） |
| `fonts/NekoRinSubs-Regular.ttf` | 字幕字体：霞鹜文楷子集，含整首 SRT 用到的字；按 OFL 改了字体名（`OFL.txt` 同目录） |
| `subs/taki-sample.srt`、`.ass` | 样片区间的字幕（时码已平移到样片内） |

## 引用的仓库素材（相对路径，检出即可解析）

- `taki/photos/78.jpg` — 卡面
- `taki/sound/venus-80s.wav`、`taki/sound/venus-zh.srt` — 声音与字幕
- `handoff/assets/B01-dawn-room-plate.png` — 远景背景板
