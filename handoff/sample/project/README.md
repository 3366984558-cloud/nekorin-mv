# 样片工程：在新检出的仓库里重新导出

样片是全片 59.00–80.00 这一段（504 帧，24 fps，1920×1080）。Blender 里没有手摆的关键帧，每一帧都是歌曲时间 t 的函数（`scene.py`），换台机器跑同样的命令，出来的是同一支片。

## 需要

- **Blender 4.5 LTS**（macOS Apple Silicon 用 Metal）。Windows／Linux 把 `scene.py` 里 `setup_render()` 的 `compute_device_type = 'METAL'` 改成 `OPTIX`／`CUDA`／`HIP`。
- **ffmpeg**，带 libass 和 libx264（烧字幕）。
- 只有重新提取笔画时才要 Python 3 + numpy + opencv-python（`prep/prep_strokes.py`，结果已经提交在 `prep/out/`）。

## 两条命令出样片

在仓库根目录：

```bash
# 1. 渲帧：一拍两帧，只渲换了姿势的帧（约 270 张）
blender -b --factory-startup -P handoff/sample/project/scene.py -- \
    --out handoff/sample/project/frames --twos --spp 48

# 2. 拼片：补齐定格停顿帧、截同一段 WAV（59.00–80.00）、平移并烧中文字幕
python3 handoff/sample/project/make_sample.py --frames handoff/sample/project/frames \
    --out handoff/sample/taki-sample.mp4
```

- 先看动作加 `--preview`（960×540、24 采样，M3 上一帧 3–5 秒）。
- 只渲几帧：`--only 0,200,380`；断点续渲：`--skip-existing`。
- 样片第 f 帧 = 歌曲第 59 + f/24 秒。

## 文件

| 文件 | 管什么 |
|---|---|
| `scene.py` | 布景（桌布、16 张卡、毛线闹钟、窗、月光和晨光、相机）和《天亮之前》最后 21 秒的动作：`Guest`（出门睡觉、跳回家变回颜料）、`pose_bubble`（67 的泡泡）、`pose_charm`（79 的蝴蝶结套索）、`DAWN_EDGE`（阳光边界扫过桌布的时间表）、`cam_state` 机位；`ONES` 是一拍一帧的几段 |
| `prep/prep_strokes.py` | 从原 JPG 读出她画的东西：轮廓或笔画（`prep/out/<n>.json`）、擦掉那几笔的版本（`<n>_clean.png`）、每一笔归属（`<n>_ids.png`，卡上的 `lift` 属性是还在外面的个数，回家一个就复原一个）；`check_<n>.jpg` 是对照图 |
| `yarnkit.py` | 针织、三股捻线、扫管成网格、绒毛（沿用上一版工程的同名模块） |
| `looks.py` | 毛线、绒毛、针织、照片材质（同上） |
| `make_sample.py` | 帧 → MP4：定格补帧、WAV 同区间、SRT 平移后用 libass 烧进画面 |
| `textures/knit_height.png` | 远处桌布用的针织凹凸图 |
| `fonts/NekoRinSubs-Regular.ttf` | 字幕字体：霞鹜文楷子集（OFL，见 `OFL.txt`） |

## 引用的仓库素材（相对路径）

- `taki/photos/*.jpg`：十六张卡面原片
- `taki/sound/venus-80s.wav`、`taki/sound/venus-zh.srt`：声音与字幕
- `handoff/assets/A01-knit-room-dawn.png`：窗和晨光小屋（本机 Codex 生图，提示词在同名 .md）
