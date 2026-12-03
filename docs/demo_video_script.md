# StageLens 決賽展演影片｜拍攝腳本 & 鏡頭清單

> ASUS UGen AI League 2026｜Battlefield Lightning 輕量運算組 × 國際線上組
> 目標長度 **8:00**（上限 10:00）／全程英文旁白＋英文字幕
> 硬性要求：影片中必須出現 ASUS UGen300 的實際運作畫面
> 評分權重：商業潛力與可行性 **35%**｜實用價值 **25%**｜創新 **30%**｜敘事 **10%**
> 版本：2026/12/03，依 repo `main`（commit ab3853a）的實測數字更新。相較 12/01 版新增：整台筆電耗電量測（`b72bde2`）、追焦接手的衣服顏色比對與 9:16 直式輸出（`8b73f9a`）；修正開場旁白與限制章節的用詞

---

## 0. 拍攝前先決定的三件事

| 項目 | 建議 | 原因 |
|---|---|---|
| **旁白方式** | 先錄旁白音軌，再對著旁白剪畫面 | 英文旁白對嘴剪輯最省時間；念稿比現場講流暢 |
| **字幕** | 燒上英文字幕（硬字幕） | 評審可能靜音看、或非母語聽眾 |
| **表演配樂** | 原始配樂靜音，改用免版稅音樂或只留旁白 | 避免配樂版權問題（表演影片本身是你們自己活動的，但配樂可能是商業歌曲） |

**畫面規格**：全片 1080p／30 fps 輸出即可，但**螢幕錄製務必 60 fps**（你們在吹 60+ FPS，螢幕錄製若只有 30 fps，畫面流暢度會自相矛盾）。

---

## 1. 時間軸腳本（8 分鐘版）

### 【0:00 – 0:35】Hook：Before / After

**畫面**：左右分割。左＝原始固定機位（舞者很小、臉過曝）；右＝StageLens 輸出（自動跟拍、構圖飽滿）。不要任何文字說明，直接讓畫面講話。約 3 秒後打上標題卡 `StageLens — an AI edge director for stage performances`。

**旁白**：
> This is a dance performance at an event our team organised, recorded the way most shows are recorded: one fixed camera at the back of the hall. And this is the same footage, re-directed in real time by StageLens, with an ASUS UGen300 edge accelerator running the pose network.

> 📝 12/03 修正：舊稿寫 "a school dance performance" 和 "running entirely on an ASUS UGen300"。素材是你們自己辦的活動（見 `samples/README.md`），不一定是學校；NPU 也只負責 pose network，追蹤、構圖、打光、編碼都在 host CPU 上跑，說 "entirely" 不精確。

---

### 【0:35 – 1:30】問題與使用者（連結「實用價值 25%」）

**畫面**：原始素材的三個痛點特寫，每個 5–8 秒＋字幕標籤
1. 舞者在畫面中只佔很小一塊（字幕：`Performers too small to see`）
2. 臉被聚光燈打到過曝、看不到表情（字幕：`Spotlights blow out faces`）
3. 整段都是同一個鏡位、沒有運鏡（字幕：`No camera operator available`）

**旁白**：
> School clubs, dance studios and small theatres record every show, but almost none of them can pay a camera operator. The result is footage nobody re-watches: the performers are too small, their faces are blown out by the spotlights, and the frame never moves. Hiring a camera operator costs more per show than most clubs spend on the whole production.

---

### 【1:30 – 2:15】系統在做什麼（連結「創新 30%」）

**畫面**：`--view split --debug` 的實際運行畫面。左側疊骨架、track ID、黃色虛線 target box、綠色 crop window；右側是導播輸出。慢速帶過一次，讓評審看懂「虛擬攝影機在追什麼」。

**旁白**：
> StageLens does two things. First, auto-framing: it tracks every performer's pose, picks the crop that keeps the group complete, and moves a virtual camera with the pan, zoom and acceleration limits of a human operator — so the result looks directed, not jittery. Second, lighting restoration: it finds each performer's face from their pose keypoints and compresses only the blown-out highlights there, locally, without touching the rest of the stage.

**疊字數字**（右下角，實測值）：
`Subject completeness 97.4–100%  |  Smoothness 0.08–0.16`

---

### 【2:15 – 3:30】硬體與架構（連結「最佳硬體整合獎」）

這段是**硬性要求的核心**，一定要拍好。

**鏡頭 A（手機實拍，15 秒）**：UGen300 實體插在筆電 USB-C 埠上的特寫，手把模組拿起來再插回去，讓評審看到這是真的硬體。

**鏡頭 B（螢幕錄製，20 秒）**：終端機跑
```bash
hailortcli fw-control identify
```
畫面要看得到 `Device Architecture: HAILO10H`、`Firmware Version: 5.5.0`。**1.5 A 的 power warning 不要剪掉**（後面誠實章節會用到，反而加分）。

**鏡頭 C（架構圖，30 秒）**：用 repo 裡的 `assets/figures/architecture.png`，依旁白逐步 highlight NPU / CPU 分工。

**旁白**：
> The whole pose network — a YOLOv8m-pose model from the Hailo Model Zoo, compiled to INT8 — runs on the UGen300's Hailo-10H NPU over USB-C. The host CPU only does letterboxing, dequantizing the few anchors above threshold, box decoding and non-maximum suppression: about one millisecond. Everything downstream — tracking, framing, lighting, encoding — is unchanged from our CPU prototype, because the NPU backend returns exactly the same objects. Inference is asynchronous: while the NPU works on the current frame, the CPU finishes the previous one, so the thirty-two millisecond round trip is hidden.

---

### 【3:30 – 5:00】實機運行與效能（連結「商業可行性 35%」）

**鏡頭 D（螢幕錄製，40 秒）**：跑
```bash
scripts/record_demo.sh --live samples/clip_A_1m54.mp4 split
```
從裝置檢查一路拍到畫面跑起來，一刀不剪，證明是真的在跑。

**鏡頭 E（HUD 特寫，20 秒）**：放大 HUD 區塊，看得到
```
Backend: ASUS UGen300 (Hailo-10H NPU) | yolov8m_pose, async
FPS 47.9   latency 16 ms
```

> ⚠️ **這裡一定要處理的數字落差**：HUD 在 split view＋錄影編碼下大約顯示 **45–48 FPS**，但你們宣稱的是 **61.4–65.9 FPS**（那是 `benchmark.py`，output view、無 debug 疊圖、無編碼）。評審若發現落差會扣信任分。做法：在 HUD 特寫上加一條字幕說明
> `split-view preview + overlay + MP4 encoding; benchmark.py (no overlay/encode): 61.4–65.9 FPS`

**鏡頭 F（CPU vs NPU 並排，30 秒）**：同一段 clip，左邊 `--backend cpu`、右邊 `--backend hailo`，同時起跑。CPU 那側只有 5 FPS，視覺上會很明顯地卡頓——這是全片最有說服力的一個鏡頭。

**疊字表格**（停留 8 秒以上，讓評審讀完）：

| | CPU (i5-11320H) | + ASUS UGen300 |
|---|---|---|
| Throughput @1080p | 4.6 – 5.8 FPS | **61.4 – 65.9 FPS** |
| End-to-end latency | 144 – 260 ms | **12 – 13 ms** (≤17 ms p95) |
| Detection per call | ~298 ms | ~32 ms (overlapped) |
| Energy per frame (whole laptop) | 6.53 J | **0.63 J** |

**鏡頭 F2（耗電字卡，10 秒）**：直接用上表最後一列，旁邊加小字 `Whole-laptop battery discharge, clip A, 1.5 A. Same total power (~37.5 W), 10× more frames.`。這張字卡的數字來源是 `docs/benchmarks.md` 的 Power 章節（12/03 實測，`out/power/summary.json`）。

**旁白**：
> On the laptop's CPU alone, the full pipeline runs at five frames per second — unusable for live work. With the UGen300, the same pipeline on the same laptop runs at sixty-one to sixty-six frames per second, with twelve to thirteen milliseconds of end-to-end latency. Our Stage One proposal set two targets for this stage: thirty frames per second and a hundred milliseconds. Both are met with room to spare — and even in synchronous mode, without the async overlap, we still get thirty-four frames per second. We also measured the whole laptop on battery: it draws about the same power either way, but with the UGen300 it finishes ten times more frames, so each frame costs ten times less energy — 0.63 joules instead of 6.5.

> ⚠️ 耗電這句**只能**講「每幀能耗低 10 倍」，不能講「UGen300 比 CPU 省電」或任何晶片瓦數：量的是整台筆電（含螢幕、風扇、CPU 仍在做解碼／追蹤／編碼），兩邊總功率幾乎一樣（37.7 W vs 37.5 W），`hailortcli measure-power` 在 USB 版量不到晶片本身。舊稿的 "sixty-two to sixty-six" 也改成和表格一致的 61.4–65.9（"sixty-one to sixty-six"）。

---

### 【5:00 – 5:30】品質，不只是速度（連結「實用價值 25%」）

**畫面**：group framing 的 before/after 截圖對照（`docs/benchmarks.md` 裡的 6 支 clip 都有數字）。

**旁白**：
> Speed alone is not a good camera. On group choreography our first crop was too tight — dancers at the ends touched the edge of the frame in up to six percent of frames. So when four or more performers are on stage, the zoom cap drops and the side margins grow. Across six clips, including three we held out, performers touching the crop edge went to zero percent, with subject completeness at ninety-seven to a hundred percent.

---

### 【5:30 – 6:10】導播輔助：每位舞者一支直式短片（連結「實用價值 25%」＋「創新 30%」）

這段是 12/03 新增的，對應 README 開頭的痛點「表演影片是表演者的作品集，要用在社群媒體」。

**畫面**（依序）：
1. `director_cut.py preview` 的三欄並排畫面（wide / normal / sensitive），加上 `raw (ids)` 欄，5 秒。
2. clip B 跟拍獨舞者（id 28，14–30 s）的橫式輸出，畫面中可看到 20 s 被擋住後仍跟回同一人，10 秒。
3. 同一位舞者的 **9:16 直式輸出**，和 `--review` 的「左原片＋裁切框／右直式輸出」對照影片並排，15 秒。
4. 固定浮水印 `director-assisted (offline)` 要留在畫面上，不要剪掉。

**旁白**：
> After the show there is a second tool, the director-assisted mode. Detection runs once on the UGen300; then a person picks the framing for each part of the song, or picks one dancer to follow. When that dancer is hidden and the tracker gives them a new ID, StageLens hands over by position, height and the colour of their clothes. And because performers post their clips on social media, it can render the same performance as a vertical video — one short for every dancer, from a single fixed camera.

**疊字**：`Offline post-production tool · real-time numbers above do not apply`

> ⚠️ 衣服顏色比對（`follow_color`，預設開）和 9:16 直式輸出都是 `8b73f9a` 新增的，目前**只有 unit test，`benchmarks.md` 裡還沒有實測數字**；benchmarks 裡 clip B 的接手紀錄（28 → 41 → 42 → 43 → 49）是加顏色比對之前跑的。所以旁白只描述功能、不報數字。拍攝前請隊友重跑一次 render，確認 `render_report.json` 的 `follow_events` 仍然全部接對同一人，再用那支當素材。

---

### 【6:10 – 6:50】誠實的限制（這段會加分，不要跳過）

**畫面**：純文字卡，五條限制，每條停 5–6 秒。

| 限制 | 影片上的字幕 |
|---|---|
| 電力 | `All numbers measured at 1.5 A (reduced-performance mode) — they are a lower bound` |
| 耗電 | `Energy = whole laptop on battery, one clip; the UGen300 chip's own power draw is not measured` |
| 打光還原 | `Lighting restoration evaluated on synthetic over-exposure only (ΔL error −13–16%); not yet validated on real over-lit footage` |
| 主角選擇 | `Automatic lead selection is off by default; the posture-based preset catches a still soloist but mis-fires on groups, so it is used only by a person, offline` |
| 導播模式 | `Director-assisted mode, follow and vertical output are offline; tried on two clips` |

**旁白**：
> We want to be precise about what is not done. Our laptop's USB-C port advertises only one and a half amps, so HailoRT runs the module in reduced-performance mode — every speed number you have seen is a lower bound. The energy figure is for the whole laptop; we could not measure the chip on its own. Our lighting restoration is evaluated on synthetic over-exposure, where we have ground truth; it lowers face brightness error by thirteen to sixteen percent, but it cannot recover detail the sensor already clipped, and we have not validated it on real over-lit footage. Automatic lead-performer selection is off by default: our more sensitive preset does find a soloist standing still, but it also mis-fires on group lines, so we only let a person use it, in the offline director mode.

> 📝 12/03 修正：舊稿寫 "a near-still soloist is not detected"。`sensitive` preset（posture cue）其實抓得到 clip B 15 s 的獨舞者，但在 clip C 16–18 s 會誤判（見 `benchmarks.md`），所以改成上面的講法。

---

### 【6:50 – 7:45】商業模式（**權重最高的 35%，給足時間**）

**畫面**：三張字卡／簡單圖表
1. 硬體成本：mini PC ＋ UGen300 的一次性成本 vs 一場攝影師費用 × 場次
2. 目標客戶：學校社團、舞蹈教室、小型劇場、才藝補習班
3. 部署方式：插上就跑（USB-C），不需要 GPU 工作站、不需要網路、影像不離開現場
4. 產出：一支導播版全場影片＋每位舞者一支直式短片（對應上一段的 director-assisted mode）

**旁白**：
> The economics are the point of doing this on an edge accelerator. A camera operator costs a few hundred US dollars per show. A mini PC with a UGen300 is a one-time purchase that pays for itself within a handful of performances, and then records every rehearsal as well — which is where clubs actually want footage and never have it. It plugs in over USB-C, needs no GPU workstation and no network, and the footage never leaves the building: for performances involving minors, that is not a feature, it is a requirement. And after the show, every dancer gets their own vertical clip for their portfolio, without anyone re-filming. Our first customers are school clubs and dance studios who already own a camera and a laptop, and need the operator, not the hardware.

> 💡 這段的具體數字（攝影師單場費用、mini PC + UGen300 售價、每月訂閱試算）請你們依台灣實際行情填，我沒有編數字。這是 35% 權重的題目，值得花 20 分鐘查真實報價。

---

### 【7:45 – 8:00】收尾

**畫面**：Before/After 再放一次（和開場同一段，呼應），疊上 GitHub 連結與團隊名。

**旁白**：
> StageLens turns one fixed camera and one edge accelerator into a camera operator that works every rehearsal. The code, the benchmarks and the honest limitations are all in the repository.

---

## 2. 鏡頭清單（拍攝當天照這張打勾）

| # | 鏡頭 | 在哪拍 | 需要 UGen300？ | 長度 | 備註 |
|---|---|---|---|---|---|
| A | UGen300 實體插 USB-C 特寫 | 隊友桌上，手機拍 | ✅ | 15s | 拍到模組外觀與 ASUS 標誌 |
| B | `hailortcli fw-control identify` | 隊友筆電螢幕錄製 | ✅ | 20s | 要看到 HAILO10H / FW 5.5.0 |
| C | 架構圖逐步 highlight | 任何電腦（後製） | ❌ | 30s | 用 `assets/figures/architecture.png` |
| D | `record_demo.sh --live` 完整跑起來 | 隊友筆電螢幕錄製 | ✅ | 40s | 一刀不剪 |
| E | HUD 數字特寫 | 同上（可從 D 裁切放大） | ✅ | 20s | 必加 FPS 說明字幕 |
| F | CPU vs NPU 並排 | 隊友筆電（兩次錄製後剪在一起） | ✅ | 30s | 全片最有力的一鏡 |
| F2 | 每幀能耗字卡（6.53 J vs 0.63 J） | 任何電腦（後製） | ❌ | 10s | 只講 energy per frame，不講晶片功耗 |
| G | split view 運鏡 demo（單人／群體／大動作） | 可用已存的 `out/demo_ugen300_*.mp4` | ❌ | 45s | 檔案在隊友機器的 `out/`（你這台沒有 `out/`） |
| H | group framing before/after 對照 | 後製（截圖） | ❌ | 20s | `benchmarks.md` 有數字 |
| I | director-assisted preview 三欄＋follow-one-performer 橫式輸出 | 需隊友重跑 `director_cut.py preview` / `render` | 🟨 | 15s | `8b73f9a` 之後要重跑，確認 `follow_events` 都接對人 |
| L | **9:16 直式輸出＋`--review` 對照** | 需隊友跑 `director_cut.py render --output-size 1080x1920 --review` | 🟨 | 15s | 12/03 新增；直式只在離線導播模式驗證過 |
| J | 打光還原 before/after | 後製（合成過曝的評估圖） | ❌ | 15s | 標明 synthetic |
| K | 字卡：限制、商業、收尾 | 任何電腦 | ❌ | 90s | 你自己做 |

**需要隊友機器的只有 A、B、D、E、F（＋I、L）**，加起來實際錄製時間約 20 分鐘（I、L 是離線 render，不需要螢幕錄製，等它跑完拿檔案即可）。建議你把這張表直接貼給隊友，請他一次錄完傳檔案給你。

---

## 3. 要從隊友機器拿到的素材清單

```
out/demo_ugen300_clip_A_1m54_split.mp4      # 鏡頭 G
out/demo_ugen300_clip_B_4m06_debug.mp4      # 鏡頭 G 備用
（新錄）hailortcli_identify.mov              # 鏡頭 B
（新錄）record_demo_live.mov                 # 鏡頭 D、E
（新錄）cpu_run.mov ＋ npu_run.mov            # 鏡頭 F
（手機）ugen300_hardware.mov                 # 鏡頭 A
out/director/clip_B_4m06/preview.mp4 等       # 鏡頭 I（preview 三欄，檔名以實際輸出為準）
out/director/clip_B_4m06/follow_solo.mp4      # 鏡頭 I（橫式跟拍）
out/director/clip_B_4m06/follow_solo_9x16.mp4 # 鏡頭 L（直式）＋ --review 產生的對照影片
out/director/clip_B_4m06/render_report.json   # 確認 follow_events 接手是否正確
out/power/summary.json                        # 鏡頭 F2 的數字出處（valid: true）
```

repo 裡已經有、你自己就能拿的：
```
assets/figures/architecture.png              # 鏡頭 C
assets/figures/chart_fps_cpu_vs_npu.png      # 效能疊字
assets/figures/chart_latency_cpu_vs_npu.png  # 效能疊字
assets/figures/stat_tiles_stage2.png         # 收尾數字卡
```

---

## 4. 錄製指令速查（給隊友）

```bash
# 鏡頭 B：裝置識別（開始錄螢幕後再按 Enter）
hailortcli fw-control identify

# 鏡頭 D/E：完整 demo（含裝置檢查，一刀不剪）
scripts/record_demo.sh --live samples/clip_A_1m54.mp4 split

# 鏡頭 F：CPU 與 NPU 各錄一次，同一段 clip、同樣長度
python src/main.py --backend cpu   --input samples/clip_A_1m54.mp4 --view split --debug --show --max-frames 600
python src/main.py --backend hailo --input samples/clip_A_1m54.mp4 --view split --debug --show --max-frames 600

# 鏡頭 I / L：導播輔助模式（只有 detect 需要 UGen300，其餘在 CPU 重播）
python scripts/director_cut.py detect  --input samples/clip_B_4m06.mp4 --backend hailo --max-frames 1800
python scripts/director_cut.py preview --input samples/clip_B_4m06.mp4 --max-frames 1800
# 編輯 out/director/clip_B_4m06/segments.yaml：
#   default: normal
#   segments:
#     - {start: 14, end: 30, follow: {id: 28}}   # id 以 preview 的 raw (ids) 欄 / tracks.md 為準
python scripts/director_cut.py render --input samples/clip_B_4m06.mp4 --max-frames 1800 \
    --segments out/director/clip_B_4m06/segments.yaml -o out/director/clip_B_4m06/follow_solo.mp4
python scripts/director_cut.py render --input samples/clip_B_4m06.mp4 --max-frames 1800 \
    --segments out/director/clip_B_4m06/segments.yaml --output-size 1080x1920 --review \
    -o out/director/clip_B_4m06/follow_solo_9x16.mp4

# （選用）原始 NPU 數字，當作 B-roll 很有說服力
hailortcli run2 set-net models/hailo10h/yolov8m_pose.hef
```

**螢幕錄製設定**：1080p／60 fps／終端機字型放大到 16pt 以上（評審多半在筆電上看）。

---

## 5. 剪輯注意事項

1. **FPS 落差一定要標註**（見鏡頭 E），否則評審會覺得數字對不上。
2. **1.5 A warning 留著**，並在誠實章節主動講——這會讓所有數字的可信度提高，而不是降低。
3. **兩個 backend 用不同模型要講清楚**：CPU 是 YOLOX-m + RTMPose-m，NPU 是 YOLOv8m-pose，兩者在 clip A 的關鍵點中位差距 4–9 px @1080p。這個數字主動講出來比被問到好。
4. **數字疊字停留 ≥ 8 秒**，表格類停留更久；評審是遠端看影片，不能暫停問問題。
5. **英文字幕燒上去**，旁白用唸稿方式錄，不要即興。
6. 全片長度控制在 **8 分鐘**，留 2 分鐘緩衝——超過 10 分鐘直接違規。

---

## 6. 拍攝前檢查（12/03 更新）

- ✅ `samples/README.md` 已改成「素材出自我們團隊自己主辦並拍攝的活動」（`ab3853a`），舊稿要求的修改已完成。
- ⬜ 9:16 直式輸出和衣服顏色接手目前沒有寫進 README 和 `benchmarks.md`。評審看完影片可能會去 GitHub 找，建議至少在 README 的 Director-assisted 段落補一行用法（`render --output-size 1080x1920 --review`）。
- ⬜ 片中所有疊字數字都以 `docs/benchmarks.md` 為準；如果拍攝前又重跑了 benchmark，數字以新的為準，並同步改這份腳本。
