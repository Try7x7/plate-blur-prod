# plate-blur-prod 技术实现细节

本文档记录 `plate-blur-prod` 当前版本的完整工程架构、算法流程、关键边界处理及超参数设计，所有细节与代码实现一一对应。

---

## 1. 总体架构与两阶段流水线

系统采用严格解耦的 **Pass 1（检测追踪） + Pass 2（纯渲染编码）** 两阶段架构，Web 服务通过子进程串行队列调度两者，避免常驻进程占用显存/内存，并保证 Pass 2 零 ML 依赖（由 `tests/test_server.py` 强制断言不导入 `onnxruntime` / `openvino`）。

```mermaid
flowchart LR
    V["输入视频 (.MOV/.MP4)"] --> R1["FFmpeg 恒定 FPS 解码"]
    R1 --> D["PlateDetector\n车辆裁剪放大 + 全图 + 翻转TTA\nWBF / 共线碎片融合"]
    D --> QF["quality_filter\n滞后软准入 (14x4) + 清晰度\n同帧半截碎片抑制"]
    D -. 车辆框 .-> CMC["CameraMotionEstimator\nBoT-SORT 稀疏光流 CMC"]
    QF --> TR["MultiTargetTracker\nByteTrack + 车辆锚定 + 覆盖率保护\n峰值转正 (18x6) + 离群剔除 + 平滑 + 4D RDP"]
    CMC --> TR
    TR --> TJ["tracks.json (v2)\n+ raw_detections.json"]
    TJ --> ED["Web 关键帧编辑器\n(可选人工微调)"]
    ED --> P2["Pass 2 渲染器\n插值 + 外扩 + 高斯/马赛克\n原子写 MP4"]
    V --> P2
    P2 --> OUT["输出视频 (*_blurred.mp4)"]
```

---

## 2. 推理后端与模型管理 (`core/ep.py`, `config.py`)

- **模型自动选型**：
  - 车辆检测：`models/yolo11s.onnx`（固定输入 `640×640`，仅保留 COCO 车辆类别 `{2: car, 3: motorcycle, 5: bus, 7: truck}`，阈值 `0.35`，class-agnostic NMS `IoU=0.45`）。
  - 车牌检测：优先使用 `models/plate_v1l.onnx`（`640×640`）；若不存在则回退至 `models/plate_v1m.onnx`（`960×960`）。
- **推理引擎工厂 (`create_session`)**：
  - 支持环境变量 `PLATE_EP` 强制指定 `cpu` / `cuda` / `openvino`。
  - 未指定时优先尝试 ONNX Runtime（按 `CUDAExecutionProvider` → `CPUExecutionProvider` 顺序），若未安装 `onnxruntime` 则回退原生 OpenVINO。
  - **NativeOpenVINOSession**：按 `NPU → GPU → CPU` 自动探测设备（可用 `PLATE_OV_DEVICE` 覆盖），动态输入自动 `reshape` 为 `[1, 3, imgsz, imgsz]`，并开启 `models/.ov_cache` 编译缓存；非 CPU 设备编译失败时自动降级到 CPU。
  - **ONNX Runtime 线程控制**：关闭 `enable_mem_pattern` 并设为 `ORT_SEQUENTIAL`，`intra_op_num_threads = PLATE_THREADS`（默认 `8`），`inter_op_num_threads = 1`，避免大小核 CPU 线程争抢。

---

## 3. 多路检测与框融合 (`core/detectors/plate_detector.py`)

### 3.1 车辆裁剪优先检测与可选全图补充
对每一帧解码图像，默认采用 **纯车辆裁剪检测（Crop-Only，`HIGH_PRECISION_MODE = True`、`ENABLE_FULL_FRAME = False`、`ENABLE_FLIP_TTA = False`）**，入场置信度统一为 `PLATE_CONF_THRES = 0.25`：
1. **车辆裁剪放大（默认主路径，`source="crop"`）**：先通过 `yolo11s.onnx` 检出车辆框；若当前帧无车辆则直接跳过车牌模型推理（0 次推理，彻底消除空街背景误检）。对每个检出的车辆框向四周外扩 `8%`（`VEHICLE_CROP_PAD = 0.08`），裁剪放大后送入车牌模型；过滤面积超过裁剪区域 `20%`（`VEHICLE_MAX_PLATE_AREA_RATIO = 0.20`）的异常大框。
2. **可选全图推理（`source="full"`，`--full-frame` 或 `--no-high-precision` 时启用）**：按需补充无整车框的特写镜头。
3. **可选水平翻转 TTA（`source="flip"`，`--flip-tta` 时启用）**：仅保留中心落在已检出车辆框内或与正向 `crop`/`full` 重叠（`IoU ≥ 0.20`）的框，丢弃车外孤立镜像幻觉。

所有三路原始候选在融合前会被写入 `context["raw_plates"]`，最终落盘为 `*.raw_detections.json` 供 Web 编辑器调试叠加查看。

### 3.2 WBF 与半截车牌融合 (`fuse_or_nms_boxes`)
按置信度降序遍历候选框，对每个未消耗的候选 `b` 与当前融合框 `cur` 计算 `IoU` 及双向包含率 `cur_in_b = inter / area_cur`、`b_in_cur = inter / area_b`：
1. **半截车牌向完整框扩张**：若 `cur_in_b ≥ 0.70` 且 `area_b > 1.30 × area_cur`，且 `b` 满足 `≥ 18×6 px`、合并后宽高比在 `[0.85, 7.0]` 内，则将 `cur` 扩展为两者的并集（保留更高置信度），防止高分半截框压制完整框。
2. **WBF 加权平均**：若 `IoU ≥ 0.45`（`PLATE_IOU_THRES`），按置信度加权平均四个坐标。
3. **小碎片吸收**：若 `b_in_cur ≥ 0.70`，直接抑制较小碎片，不扰动 `cur`。

### 3.3 遮挡共线碎片合并 (`merge_colinear_vehicle_fragments`)
针对树干、栏杆等将同一车牌横向切分为左右两块的场景：
- 仅在归属同一最小外包车辆框的两个**局部碎片**之间触发（各自宽度 `< 0.28 × vw`）。
- 垂直中心差 `≤ 0.45 × max_h`、高度比 `≤ 1.6`、水平间隙在 `[-4.0, 2.2 × max_h]` 内。
- 合并后的并集宽度 `≤ 0.42 × vw` 且宽高比落在 `[2.0, 6.2]` 内时合并为一个完整车牌框。

### 3.4 车辆空间合理性过滤 (`_is_invalid_in_vehicle`)
对落入最小外包车辆框内的车牌，拒绝以下两类明显误检：
- 车牌面积占比 `> 20%` 车辆面积；
- 车牌中心相对车高位置 `rel_y < 0.20`（车顶/前挡风玻璃上方反光或贴纸）。

---

## 4. 质量过滤与滞后双阈值 (`core/quality_filter.py`)

为兼顾远景车牌尽早入轨与抑制小尺寸误检，尺寸过滤采用**滞后双阈值（Hysteresis）**机制：

1. **单帧软准入（`filter_detections`）**：
   - 默认单帧下限为 `MIN_PLATE_CANDIDATE_WIDTH = 14 px`、`MIN_PLATE_CANDIDATE_HEIGHT = 4 px`，允许刚出现或远景阶段的车牌进入追踪器参与关联；单帧上限为 `MAX_PLATE_WIDTH_RATIO = 0.22`（画面宽 22%）、`MAX_PLATE_HEIGHT_RATIO = 0.08`（画面高 8%），拦截建筑外墙、灯杆等巨型背景误检。
   - 宽高比范围 `[0.85, 7.0]`。
   - **画面边缘豁免**：距左右/上下边缘 `≤ 4 px` 的裁剪框，最小尺寸放宽至 `6×4 px`，宽高比放宽至 `[0.25, 12.0]`，确保车牌完全滑出画面前持续追踪。
   - **清晰度过滤**：对原始未外扩 ROI 灰度图计算 `cv2.Laplacian(..., cv2.CV_64F).var()`，要求 `≥ 60.0`（`MIN_LAPLACIAN_VAR`），剔除严重运动模糊或纯色误检。
2. **同帧冗余半截碎片抑制**：
   - 若同一帧内存在 `< 18×6 px` 的小候选框，且其中心已被另一个 `≥ 18×6 px` 的完整车牌框覆盖（`x` 在内、`y` 允许 `±4 px`），则直接丢弃该小碎片并将完整框的置信度提升为 `max(full.conf, frag.conf)`，避免半截高分框抢走主轨迹导致 ID 分裂。
3. **轨迹峰值转正（位于 `tracker.py` `finalize()`）**：
   - 任何非贴边车牌轨迹，其整个生命周期内的峰值尺寸必须满足 `max_w ≥ 18 px` 且 `max_h ≥ 6 px`（贴边轨迹对应要求 `6×4 px`），否则整条丢弃。这样永远停留在 `14~17 px` 的背景小噪点不会产生误检轨迹，而由远及近长大的真车牌能完整保留最早几帧。

---

## 5. 相机运动补偿 CMC (`core/cmc.py`)

采用 BoT-SORT 风格的背景稀疏光流仿射估计，解决手持/车载画面剧烈晃动导致的关联失败：

1. **前景屏蔽**：将图像缩放至 `0.25x`（`CMC_SCALE = 0.25`），使用**上一帧**的车辆框构造掩码屏蔽移动前景，仅在背景区域用 `goodFeaturesToTrack`（最多 150 角点）提取特征。
2. **仿射估计**：用金字塔 LK 光流（`calcOpticalFlowPyrLK`）匹配到当前帧，使用 RANSAC `estimateAffinePartial2D`（4 自由度：平移 + 旋转 + 等比缩放，`ransacReprojThreshold = 3.0`）估计 `2×3` 仿射矩阵；将平移分量还原到原图尺度，并校验尺度因子在 `[0.85, 1.15]` 内，异常时退化为单位矩阵。
3. **无膨胀框变换 (`warp_box`)**：仅对框中心施加仿射变换，宽高按 `sqrt(|det|)` 等比缩放（而非变换四角再取外接矩形），避免相机滚转（roll）导致 AABB 不断膨胀；同时用 `2×2` 线性部分旋转速度向量（`warp_velocity`）。

---

## 6. 多目标追踪与后处理 (`core/tracker.py`, `core/smoothing.py`)

### 6.1 两阶段 ByteTrack 与 Hybrid DIoU 匹配
- 每帧更新前，先用当前帧 CMC 仿射矩阵传播所有活跃/短时丢失轨迹（`dt ≤ TRACK_MAX_GAP`）的参考框与速度。
- 速度采用指数移动平均更新：`v = 0.6 * v_inst + 0.4 * v_prev`。
- **高/低分两轮匹配**：先用高置信度检测（`≥ 0.38`）匹配所有活跃轨迹，再用低置信度检测（`[0.25, 0.38)`）匹配剩余未匹配轨迹。
- **Hybrid DIoU 代价矩阵（`_associate`）**：
  - 有效门限：`IoU ≥ iou_thres` 或（归一化中心距 `dist / max(16, w) ≤ dist_ratio_thres` 且 `IoU ≥ min_iou_for_dist`）。
  - 代价：`cost = (1 - IoU) + 0.25 * min(norm_dist, 4.0)`，使用 `scipy.optimize.linear_sum_assignment` 求解最优指派，解决小框 `IoU = 0` 时的匹配退化。
- **车辆追踪防多米诺 ID 切换**：车辆关联采用更严格门限（`iou_thres=0.35`, `dist_ratio_thres=0.25`, `min_iou_for_dist=0.20`, `VEHICLE_TRACK_MAX_GAP=10`），避免侧方相邻车辆在某车漏检时发生多米诺骨牌式 ID 右移。

### 6.2 车辆去重与车辆锚定补帧
- **车辆去重 (`_dedupe_vehicle_tracks`)**：合并同一辆车被同时检为 `car` 和 `truck` 的重复轨迹（重叠帧占比 `≥ 60%` 且平均 `IoU ≥ 0.65`）。
- **主车归属 (`_find_parent_vehicle`)**：对每帧车牌中心查找最小外包车辆框投票；若最高得票的单个车辆 ID 覆盖 `≥ 50%` 的观测帧，则绑定为 `parent_vid`。
- **同车碎片合并 (`_merge_vehicle_plate_tracks`)**：属于同一 `parent_vid`、帧间隔 `∈ [-3, 60]`、非贴边且车辆宽高比变化 `≤ 1.35`、相对车内位置差 `|Δrx|, |Δry| ≤ 0.18` 的多段车牌轨迹合并为同一条。
- **相对坐标补帧 (`_fill_vehicle_anchored`)**：
  1. **车内相对坐标离群剔除 (`reject_relative_outliers`)**：在 `(rcx, rcy, log rw, log rh)` 空间进行时间有界 Hampel 滤波（`max_dt=6`, `n_sigma=3.5`）。若某帧被判离群但其自身像素轨迹与前后帧平滑连续（`_is_pixel_continuous`），则仅跳过该帧相对坐标映射而不删除原始观测，防止车辆框抖动误杀正常车牌。
  2. **局部规范宽度恢复**：在 `±90` 帧局部窗口内统计相对宽度的 85th 百分位 `canon_rw`（受全局 85th 的 85% 保底）；当单帧发生严重半截塌缩（`rw < 0.60 * canon_rw`）时，仅横向恢复宽度与 `rcx`，不拉动垂直 `rcy`。
  3. **长空缺桥接与全生命周期延伸**：在 `≤ 60` 帧空缺内线性插值相对坐标并投影到车辆框；向首尾沿车辆生命周期延伸，遇到贴边或车辆宽高比变化 `> 1.45` 时停止延伸；贴左右边缘退出时保持最后内部帧的高度防止竖直塌缩。

### 6.3 轨迹过滤、任意车辆覆盖率保护与外推
在 `finalize()` 中按顺序执行门控：
1. **高分确认门限**：轨迹至少包含 1 帧 `conf ≥ 0.38`（`TRACK_HIGH_CONF`）。
2. **最短命中数**：合并后观测帧数 `≥ 4`（`TRACK_MIN_HITS`）。
3. **峰值尺寸转正**：非贴边轨迹需满足 `max_w ≥ 18 px` 且 `max_h ≥ 6 px`（贴边为 `6×4 px`）。
4. **车外小误检过滤 + 任意车辆覆盖率保护（`_vehicle_coverage`）**：
   - 当 `parent_vid is None`（无单一主车占 `≥ 50%`）且 `max_w < 80 px`（`UNANCHORED_PLATE_MIN_WIDTH`）时，统计观测中心落入**任意**车辆框（允许 `4 px` 容差）的总命中帧数与覆盖率。
   - 仅当 `veh_hits < TRACK_MIN_HITS` 或 `veh_cov < 0.5` 时才作为车外误检丢弃；若覆盖率达标（例如车辆轨迹自身碎片化为多段 ID），仍保留该车牌轨迹并走常规像素插值 `fill_and_extrapolate`。
5. **速度外推 (`_extrapolate_ends`)**：利用首尾局部 5 帧速度各外推 `4` 帧；若目标正朝画面边缘移出，最多外推 `12` 帧直到完全离屏（可见宽高 `< 3 px`）。

### 6.4 零相位平滑、4D RDP 压缩与去重
- **零相位平滑 (`smooth_dense_track`)**：
  - 中心坐标 `(cx, cy)` 使用短窗（`5` 帧）对称三角加权平滑，兼顾跟手性与去抖。
  - 宽高在**对数空间** `(log w, log h)` 先做中值滤波再做三角平滑（窗长 `15` 帧），消除框尺寸呼吸抖动并保证尺度乘法对称性。
- **4D Ramer-Douglas-Peucker 压缩 (`simplify_to_keyframes`)**：在 `[x1, y1, x2, y2]` 四维空间做分段 RDP 抽稀，保证任意帧线性插值的 `L∞` 像素误差 `≤ 1.5 px`，且相邻关键帧间隔不超过 `max(KEYFRAME_STRIDE, TRACK_MAX_GAP) = 15` 帧。
- **轨迹级去重 (`_dedupe_overlapping_tracks`)**：按时间跨度降序保留轨迹，抑制与更长轨迹时间重叠 `≥ 60%` 且平均 `IoU ≥ 0.25` 的短重复轨迹。
- **人工复核提示 (`needs_review`)**：低置信短轨迹（`max_conf < 0.48` 且帧数 `≤ 6`）或持续 `> 15` 帧、平均面积占比 `≥ 2%` 却无任何车牌落入的大型车辆，会写入 `review_reasons`。

---

## 7. 数据协议与 Pass 2 渲染 (`core/tracks_io.py`, `core/pass2_render.py`, `core/video_io.py`)

### 7.1 `tracks.json` v2 协议
- 所有坐标均为 `[0, 1]` 归一化 `[x1, y1, x2, y2]`，保留 6 位小数；兼容自动从 v1 像素坐标迁移。
- **原子写入 (`save_tracks_atomic`)**：先写入同目录临时文件并 `fsync`，再 `os.replace` 替换目标文件，防止崩溃损坏。
- **保留人工编辑 (`merge_auto_tracks`)**：重跑 Pass 1 时自动保留所有 `source != "auto"` 的手动轨迹，并为新自动轨迹避让 ID 冲突。
- 顶层额外保存 `vehicle_tracks`（`enabled=False`, `blur_style="none"`），供 Web 编辑器可视化车辆框调试。

### 7.2 Pass 2 渲染与视频 I/O
- 解码与编码均通过 `ffmpeg` 子进程管道以恒定帧率（VFR 转 CFR）逐帧处理，自动遵循输入视频旋转元数据。
- 自动轨迹插值遵守 `max_gap = TRACK_MAX_GAP + 1 = 16` 帧上限（避免跨长空窗误插）；手动轨迹不设间隙上限（`max_gap = None`）。
- 按 `pad_x`（默认 `0.20`）和 `pad_y`（默认 `0.28`）以框中心对称外扩后模糊：
  - `gaussian`：自适应奇数核大小 `k = clip(int(max(w, h) * 0.45) | 1, 15, 51)`。
  - `pixelate`：缩小至 `1/12` 后最近邻放大还原。
- 渲染先输出到隐藏临时文件 `.{stem}.rendering.mp4`，编码成功退出后再原子重命名为目标文件，并在 MP4 元数据中写入模糊处理标记（`check_blur_metadata`）。

---

## 8. Web 服务、串行队列与看门狗 (`web/server.py`, `web/watchdog.py`)

- **串行任务队列 (`JobManager`)**：线程安全且持久化到 `workspace/queue.json`，后台单工作线程逐个拉起 `core.pass1_detect` / `core.pass2_render` 子进程，实时解析 `PROGRESS cur/total` 上报进度，支持任务取消与超时终止（默认 `3600s`）。
- **逐帧精确预览**：提供 `/frame?idx=N` 接口通过 `ffmpeg` 精确抽帧返回 JPEG，配合前端 `<canvas>` 实现逐帧关键帧增删改查，以及原始检测框 / 车辆框叠加显示。
- **安全与电源管理**：
  - 校验 `video_id` 正则与路径解析，防止路径穿越；支持可选 `PLATE_AUTH_TOKEN` 鉴权。
  - 长任务期间调用 `core/power.py` 防止系统自动休眠；Windows 下由 `web/watchdog.py` 监听休眠唤醒异常，必要时返回退出码 `88` 触发 `start.bat` 自动重启。

---

## 9. 核心超参数速查 (`config.py`)

| 参数名 | 默认值 | 作用说明 |
| --- | --- | --- |
| `VEHICLE_CONF_THRES` | `0.35` | 车辆检测入场置信度 |
| `PLATE_CONF_THRES` | `0.25` | 车牌检测入场置信度 |
| `PLATE_IOU_THRES` | `0.45` | WBF / NMS IoU 阈值 |
| `VEHICLE_CROP_PAD` | `0.08` | 车辆裁剪外扩比例 |
| `VEHICLE_MAX_PLATE_AREA_RATIO` | `0.20` | 车牌占车辆最大面积比 |
| `VEHICLE_MIN_PLATE_REL_Y` | `0.20` | 车牌中心最小相对车高（剔除车顶误检） |
| `MIN_PLATE_CANDIDATE_WIDTH / HEIGHT` | `14 / 4` | 单帧滞后软准入最小宽高（px） |
| `MIN_PLATE_WIDTH / HEIGHT` | `18 / 6` | 轨迹峰值转正最小宽高（px） |
| `MIN_PLATE_ASPECT / MAX_PLATE_ASPECT` | `0.85 / 7.0` | 车牌宽高比范围 |
| `MIN_LAPLACIAN_VAR` | `60.0` | 原始 ROI 最小 Laplacian 清晰度方差 |
| `TRACK_HIGH_CONF / TRACK_LOW_CONF` | `0.38 / 0.25` | ByteTrack 高/低分匹配与确认阈值 |
| `TRACK_MIN_HITS / TRACK_MAX_GAP` | `4 / 15` | 最短命中帧数 / 常规最大插值间隙 |
| `TRACK_EXTRAPOLATE_FRAMES` | `4` | 首尾速度外推基础帧数（贴边退出最长 12 帧） |
| `VEHICLE_TRACK_MAX_GAP` | `10` | 车辆追踪最大允许漏检间隙 |
| `VEHICLE_ANCHOR_MAX_GAP` | `60` | 同车锚定车牌最大合并与桥接间隙 |
| `UNANCHORED_PLATE_MIN_WIDTH` | `80.0` | 无车覆盖时保留车牌所需的最小峰值宽度（px） |
| `ENABLE_CMC / CMC_SCALE` | `True / 0.25` | 稀疏光流相机运动补偿开关与下采样比例 |
| `DEFAULT_PAD_X / DEFAULT_PAD_Y` | `0.20 / 0.28` | Pass 2 默认模糊框外扩比例 |
