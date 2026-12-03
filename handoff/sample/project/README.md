# 工程：在新检出的仓库里重新导出《天亮之前》

整支片是歌曲 0.00–80.00（1920 帧，24 fps，1920×1080）。Blender 里没有手摆的关键帧，每一帧都是歌曲时间 t 的函数（`scene.py`），换台机器跑同样的命令，出来的是同一支片。

## 需要

- **Blender 4.5 LTS**（macOS Apple Silicon 用 Metal）。Windows／Linux 把 `scene.py` 里 `setup_render()` 的 `compute_device_type = 'METAL'` 改成 `OPTIX`／`CUDA`／`HIP`。
- **ffmpeg**，带 libass 和 libx264（烧字幕）。
- 只有重新提取笔画、发光遮罩时才要 Python 3 + numpy + opencv-python（`prep/prep_strokes.py`、`prep/prep_glow.py`，结果已经提交在 `prep/out/` 和 `textures/`）。

## 两条命令出整支片

在仓库根目录：

```bash
# 1. 渲帧：一拍两帧，只渲换了姿势的帧（约 1000 张）
blender -b --factory-startup -P handoff/sample/project/scene.py -- \
    --out handoff/sample/project/frames --twos --spp 48

# 2. 拼片：补齐定格停顿帧、配上整段 WAV、烧中文字幕
python3 handoff/sample/project/make_sample.py --frames handoff/sample/project/frames \
    --out handoff/taki-mv.mp4 --in 0 --frames-total 1920
```

- 59–80 秒那段样片从同一批帧里截：`make_sample.py --frames handoff/sample/project/frames --out handoff/sample/taki-sample.mp4 --in 59 --frames-total 504 --first 1416`
- 先看动作加 `--preview`（960×540、最多 24 采样，M3 上一帧约 3 秒）。
- 只渲几帧：`--only 0,200,380`；一段：`--frames 1416-1919`；断点续渲：`--skip-existing`。
- 第 f 帧 = 歌曲第 f/24 秒。

## 文件

| 文件 | 管什么 |
|---|---|
| `scene.py` | 布景（桌布、16 张卡、毛线闹钟、台灯、窗、月光和晨光、相机）和整夜的动作：`choreograph`（每个画出来的小东西整夜在哪：出门、看报、決闘、滚成一团、骷髅舞、睡觉、天亮跳回家）、`Guest`（按关键时刻走位，离卡时相纸上那一笔擦掉，回家复原）、`glow_state`（每张卡什么时候亮、怎么亮）、`bubble_state`（67 的泡泡）、`pose_charm`（79 的蝴蝶结套索）、`SUNRISE`（太阳在泡泡到家后才升起）、`cam_state` 机位；`ONES` 是一拍一帧的几段 |
| `prep/prep_strokes.py` | 从原 JPG 读出要离开相纸的那几笔：轮廓或笔画（`prep/out/<n>.json`）、擦掉那几笔的版本（`<n>_clean.png`）、每一笔归属（`<n>_ids.png`，卡上的 `lift` 属性是还在外面的个数）；`check_<n>.jpg` 是对照图 |
| `prep/prep_glow.py` | 每张卡她画的笔画在哪、亮成什么颜色（`<n>_glow.png`）、按什么顺序亮（`<n>_order.png`：引线、跑马灯、左右轮流、闪烁）；`glow_check.jpg` 是十六张的总览。也生成 `textures/window_nosun.png`（窗图擦掉太阳）和 `textures/window_glass.png`（窗玻璃范围） |
| `yarnkit.py` | 针织、三股捻线、扫管成网格、绒毛 |
| `looks.py` | 毛线、绒毛、针织、照片材质 |
| `make_sample.py` | 帧 → MP4：定格补帧、WAV 同区间、SRT 平移后用 libass 烧进画面 |
| `textures/knit_height.png` | 远处桌布用的针织凹凸图 |
| `fonts/NekoRinSubs-Regular.ttf` | 字幕字体：霞鹜文楷子集（OFL，见 `OFL.txt`） |

## 引用的仓库素材（相对路径）

- `taki/photos/*.jpg`：十六张卡面原片
- `taki/sound/venus-80s.wav`、`taki/sound/venus-zh.srt`：声音与字幕
- `handoff/assets/A01-knit-room-dawn.png`：窗和晨光小屋（本机 Codex 生图，提示词在同名 .md）
