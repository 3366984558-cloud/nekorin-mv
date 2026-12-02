# 第一轮｜素材图单

全片的画面分三种来源，编号稳定，后面的工程、交付表和 Goal 都按这些编号说话：

- **P｜原 JPG**：16 张拍立得，直接用 `taki/photos/<号>.jpg` 整张贴卡，**不生成、不重画**。
- **Y｜程序生成的毛线部件**：会动、会被碰、要受力变形的东西，全部在 Blender 里用脚本做成真几何（针脚、三股捻线、绒毛），同一个函数反复用。脚本在 `handoff/sample/project/`，样片已经用过的标「✅ 样片已用」。
- **B｜生图背景板**：只放在最远处、被景深虚化的背景，以及一张平面纸样。用 Codex 内置生图，提示词可原样提交。

为什么这样分：毛线的张力、受力、松开后的余颤，以及侧光下随物体移动的接触影，只有真几何能做对；生图最擅长的是氛围浓、细节多、但不需要动的远景。

## P｜原 JPG（16 张，全部复用）

| 编号 | 文件 | 横竖 | 用在 | 怎么入片 |
|---|---|---|---|---|
| P78 | `taki/photos/78.jpg` | 竖 | S01–S04（样片） | ✅ 样片已用：`scene.py` 里的 `Set._card()`，卡宽 5.6 cm，长宽比 984:1534 |
| P69 P70 P72 P74 | 同目录 | 竖 | S05 报纸版面、S10 | 同一个卡片函数；插进 Y06 报纸上的线织卡套 |
| P76 P77 P82 P68 | 同目录 | 76 横，其余竖 | S06 翻页、S09–S10、S14（76） | 同上 |
| P81 | `81.jpg` | 横 | S07 | 立在桌上，被黑花手推一指 |
| P80 | `80.jpg` | 竖 | S08 | 立在桌上 |
| P75 | `75.jpg` | 横 | S09 | 平躺，线从卡角穿过 |
| P67 | `67.jpg` | 横 | S13 | 平放在湖边，泡泡从它上面浮起 |
| P79 | `79.jpg` | 竖 | S15 结尾 | 挂在线的最末端，蝴蝶结系在它上方 |
| P71 P73 | 同目录 | 71 竖、73 横 | S10–S11 卡串 | 挂在线上 |

单卡验收：取一帧和原 JPG 并排（样片已做：`handoff/sample/review/compare-78.jpg`），脸、手、衣服、日期、笔迹一致；横竖比例与 JPG 一致；需要读字的镜头里整卡入画至少停 1 秒。

## Y｜程序生成的毛线部件（Blender 4.5，`handoff/sample/project/`）

| 编号 | 部件 | 用在 | 做法（函数） | 动作与变体 | 单件验收（两眼能看出的） |
|---|---|---|---|---|---|
| Y01 | 蓝色毛线手（奥斯卡） | 全片 | ✅ 样片已用：`puppet.Hand`（metaball 生成手形 → 网格；17 根骨头；numpy 线性蒙皮；`looks.knit_mesh_material` 的针织凹凸贴在静止姿态坐标上，弯指时针脚不滑） | 翻掌、五指依次张开、抽动、托住、推、翻报纸、打结 | ①手指弯曲时针脚跟着走，不「游」；②掌心被压时凹下去、绒毛压平 |
| Y02 | 黑底白花毛线手（Taki） | 全片 | ✅ 样片已用：同上，`chunk=0.93`，白色印花点、红色袖口 | 落下、按、抬起、勾线、推卡、扶卡 | ①白花点在指背上清楚；②指尖接触时有一点暖光 |
| Y03 | 酒红针织桌布 | 全片 | ✅ 样片已用：`yarnkit.knit_legs` 真针脚（V 形两腿×每针）＋`fuzz_curves` 绒毛；远处用 `far_table` 贴图平面 | 静止；S14 整体抖动 | ①侧光下看得见每一针的 V；②桌布边缘不露出平面 |
| Y04 | 橘色三股线 | S03–S04、S09–S15 | ✅ 样片已用：`yarnkit.ply_paths`＋`tube_mesh`/`update_tube_mesh`，绒毛 `StrandFuzz` 随线走；`scene.strand_state` 有松垂、绷直、断开、甩回、落地、余颤六段 | 拉直、穿卡角、挂卡、被勒、打结 | ①三股捻向看得清；②绷直时变细、松开后先甩后停 |
| Y05 | 心形（Y04 的一种姿态） | S03–S04、S09 开头被拆开 | ✅ 样片已用：`scene.heart_path` | S09 被勾起、拆成直线 | 心形从相机看是正的 |
| Y06 | 线织卡套／卡角 | S05–S15 | 待做：`knit_legs` 截成三角形小片＋绒毛，四角包住卡，只盖角上 6 mm 以内，**不压字** | 被线穿过时收紧，卡被拽时变扁 | ①四角不遮笔迹和日期；②受力时针脚被拉开 |
| Y07 | 毛毡报纸「猫铃晨报」 | S05–S08 | 待做：一块可弯的细分平面（形变用 `scene` 里同样的时间函数）贴 B04 纸样；报头四个字用字体曲线转成线绣（Blender 文字→曲线→`tube_mesh`），**字不交给生图** | 推入、摊开、翻页、下降、翻面对折 | ①报头四字笔画清楚；②翻页时纸有弧度和回弹 |
| Y08 | 钩针小骷髅 | S10 彩蛋 | 待做：同 `_props` 里骨头的 metaball 做法，头＋肋＋四肢骨，骨白色 | 跳两拍：下巴开合、手骨互碰 | ①一眼认出是骷髅；②两拍内回到卡后 |
| Y09 | 骨白色钩针泡泡圈 | S13 | 待做：细圆环曲线＋`tube_mesh`＋少量绒毛 | 浮起、晃、碰线后「啵」地弹开成一段直线 | ①泡泡和 67 上画的白圈位置对得上；②弹开那一帧有形变 |
| Y10 | 湖面 | S12 | 待做：深蓝针织面＋上方一层清漆质感（高光滑、轻微水纹法线） | 卡脚碰到时一圈圈水纹 | ①倒影里认得出卡串；②水纹从接触点出发 |
| Y11 | 蝴蝶结 | S15 | 待做：Y04 的线按蝴蝶结路径摆，最后一段做「收紧」：两环缩小、结心被挤扁 | 打结、收紧、余颤 | ①叠在 79 画的蝴蝶结上方；②收紧时绒毛被挤 |
| Y12 | 骨头摆件 | S01–S04 背景、S10 | ✅ 样片已用：`Set._props` | 静止 | 骨白、毛茸 |
| Y13 | 字幕字体 | 全片 | ✅ 样片已用：`fonts/NekoRinSubs-Regular.ttf`，霞鹜文楷的子集（只含 SRT 用到的字），按 OFL 改了字体名，许可证同目录 | — | 字幕两行时不出框 |

## B｜生图背景板（Codex 内置生图，提示词可原样提交）

所有背景板都**只做远景**：放在相机后方 40 cm 以上，被景深虚化。提交时在提示词前加一句「直接调用内置图片生成工具，只保存图片」。

### B01｜黎明前的哥特毛线房间 ✅ 已生成、样片已用

- **用途**　S01–S04 远景；之后 S05–S08 也可沿用（白天色调由灯光改）。成品 `handoff/assets/B01-dawn-room-plate.png`。
- **提示词**
  > A real photograph of a handmade miniature stop-motion set, BACKGROUND PLATE ONLY, no characters, no hands, no people, no text. A tiny gothic room corner built entirely from knitted and crocheted wool yarn: dark wine-red and charcoal knitted curtains hanging in soft vertical folds on the right two thirds; on the far left edge a small knitted gothic arched window with pale blue pre-dawn light glowing through it; a dark knitted wall with bone-white crochet lace trim along the top. The whole plate is softly out of focus, as if it stands 40 cm behind a tabletop subject shot with a macro lens at f/2.8 — the yarn texture and fuzz are still recognisable as soft blurred knit. Low-key lighting, mostly deep shadow, a cool blue rim light from the left window catching the wool fuzz. The bottom fifth of the frame is an empty dark knitted tabletop edge, also out of focus. Muted palette: near-black, wine red, bone white, a little cold blue. Photographic, physical craft, cinematic, no CGI look.
- **构图**　3:2 横幅，1536×1024；窗在左（与主光同侧），窗帘占右三分之二；下方五分之一是桌沿。
- **图层与动作**　单层，放进 `Set._backdrop()`：自发光平面，颜色乘一个随黎明变化的色调（冷蓝→暖橙），亮度 0.55→0.95。
- **单图验收**　①左侧拱窗透蓝光、右侧酒红窗帘看得出针织；②没有人、手、文字。若出现人物或文字就补图。

### B02｜毛线吸血鬼古堡（S09–S11）

- **用途**　S09–S11 卡串背后的远景；后续全片必需。成品 `handoff/assets/B02-castle-plate.png`。
- **提示词**
  > A real photograph of a handmade miniature stop-motion set, BACKGROUND PLATE ONLY, no characters, no people, no text. A small gothic vampire castle built entirely from knitted and crocheted wool yarn stands in the far distance on a knitted hill: dark charcoal and wine-red knitted towers with pointed crochet roofs, tiny warm-lit arched windows made of orange felt, bone-white crochet lace along the battlements, a pale early-morning sky made of soft blue-grey felt with a few knitted clouds. Everything is softly out of focus, as if 60 cm behind a tabletop subject shot with a macro lens — knit texture and wool fuzz still readable as blurred yarn. Warm low sunrise light from the left catching the fuzz on the tower edges. Lower quarter of the frame is empty dark knitted ground, also out of focus. Palette: near-black, wine red, bone white, warm orange window glow, cool blue-grey sky. Photographic, physical craft, cinematic, no CGI look.
- **构图**　3:2 横幅 1536×1024；古堡偏右三分之一，左边留天空给卡串；光从左来（和全片主光同侧）。
- **图层与动作**　单层自发光平面；S10 时亮度随最响段微微抬高；S11 横移时平面不动，只靠视差。
- **单图验收**　①一眼认出是城堡且看得出针织／钩针；②没有文字、没有人。若城堡像真实石头就补图。

### B03｜毛线群山（S12 湖面倒影的来源）

- **用途**　S12–S13 远景，湖面（Y10）会反射它；后续全片必需。成品 `handoff/assets/B03-mountains-plate.png`。
- **提示词**
  > A real photograph of a handmade miniature stop-motion set, BACKGROUND PLATE ONLY, no characters, no people, no text. A range of soft rounded mountains made of knitted wool in layered blues and slate greys, receding into mist, the farthest ones pale felt; the nearest mountain has a bone-white crochet snow cap. Calm dawn sky made of pale peach and lavender felt. Everything softly out of focus as if 70 cm behind a tabletop subject shot with a macro lens; the knit ridges and wool fuzz remain visible as blurred yarn texture. Gentle warm light from the left. The lower third of the frame is left as a flat calm dark-blue area where a lake will be placed later (keep it plain, no reflections drawn). Palette: slate blue, misty grey, bone white, pale peach. Photographic, physical craft, quiet mood, no CGI look.
- **构图**　3:2 横幅 1536×1024；山脊线在画面上三分之一到二分之一；下三分之一留给湖。
- **图层与动作**　单层；湖面是真反射，所以背景板要能被反射看到（在 Blender 里设为对相机和反射都可见）。
- **单图验收**　①山是针织的而不是写实岩石；②下三分之一干净、没有画好的倒影。不满足就补图。

### B04｜毛毡报纸纸样（Y07 的贴图，平面）

- **用途**　S05–S08 报纸「猫铃晨报」的纸面贴图；后续全片必需。成品 `handoff/assets/B04-felt-newspaper-texture.png`。
- **提示词**
  > Flat top-down orthographic photograph of a handmade newspaper page made of thin cream-coloured felt and embroidery, filling the entire frame edge to edge, evenly lit, no perspective, no shadows from outside. Layout: an empty band across the top for a masthead (leave it blank, no letters), below it four empty rectangular photo windows outlined with dark-grey running stitches arranged in a 2×2 grid, and between them columns of tiny dark-grey embroidered dashes that only suggest lines of text (no readable letters, no numbers). Small bone-white crochet lace trim along the left and right edges. Soft felt fibres visible. Palette: cream, warm grey, charcoal stitches, a touch of wine red in the column rules. No text, no logos, no people.
- **构图**　2:3 竖幅 1024×1536；四个空相框位置要能放下两竖两横的卡（每框长宽比约 0.64 或 1.56，按实际生成结果在 Blender 里对位）。
- **图层与动作**　贴在 Y07 可弯平面上；报头四个字由 Blender 线绣另做；四个框里插真卡。
- **单图验收**　①整张没有可读的字母或数字；②四个框清楚、边缘是针脚。若出现乱码文字就补图（可在提示词末尾再强调 no letters）。

## 样片用到的素材（已交）

| 编号 | 文件 | 尺寸 | 透明 | 状态 |
|---|---|---|---|---|
| P78 | `taki/photos/78.jpg` | 984×1534 | 否 | 原件 |
| B01 | `handoff/assets/B01-dawn-room-plate.png` | 1536×1024 | 否 | 已生成、已验收 |
| Y01–Y05、Y12、Y13 | `handoff/sample/project/*.py`、`textures/knit_height.png`、`fonts/` | — | — | 程序生成 |

其余全片素材的实际文件、尺寸和验收见 `handoff/02-assets-ready.md`。
