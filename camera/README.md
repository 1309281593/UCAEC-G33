# 摄像头采集与样本交接

## 同仓库接入

`camera/`、`frontend/`、`backend/` 是仓库根目录下的同级目录。丙在客户端代码里直接写 `from camera import open_camera, close_camera, crop_frame`，录制与导出时从同一包导入 `record_clip`、`export_clip`。从仓库根目录启动客户端或运行模块，Python 就能找到 `camera/`。

| 成员 | 调用位置与数据 |
| --- | --- |
| 丙（客户端） | 在工作线程调用一次 `open_camera(0)`，从返回的流取帧。原帧供界面预览，用 `crop_frame(frame.bgr, roi)` 取得同帧的推理输入；录像也复用已打开的流。客户端退出采集时调用 `close_camera()`。 |
| 乙（后端） | 实现项目约定的 `submit_frame(session_id, frame_id, t_ms, crop)`，由客户端传入帧号、采集时间和只读 BGR 数组。训练时从图片组的 `manifest.json` 按相对路径读取 JPEG。 |

本机可使用 Conda 环境 `ucaec-camera`。队友在各自的 Python 3.11 项目环境里，从仓库根目录执行以下命令，即可安装采集依赖并确认导入的是当前工作区的代码。

```powershell
.\scripts\project-python.ps1 -m pip install -r camera/requirements.txt
.\scripts\project-python.ps1 -c "import camera; print(camera.__file__)"
```

## 录第一批四类样本

下面的 `collect` 是已有的固定类别采样工具。正式客户端的流程是先调用 `record_clip()` 录下待标注视频，用户回看并确认标签后再调用 `export_clip()` 导出对应选段。无摄像头联调时，先用 `*-label.avi` 模拟录制并打标签，再用独立拍摄的 `*-live.avi` 测试绑定后的实时识别。两条都按摄像头帧源读取。实拍文件、选段时间和预期事件见[测试视频说明](测试视频说明.md)。

```powershell
.\scripts\project-python.ps1 -m camera check
.\scripts\project-python.ps1 -m camera collect
```

1. 看取景窗口顶部的类别，依次是 `THUMB_UP`（竖拇指）、`BOOK_CLOSED`（书合上）、`BOOK_OPEN`（书摊开）、`IDLE`（空闲）。手势和书本分开入镜，书本开合共用机位。
2. 默认取整幅原图。要选手部或书本区域，按 **R**，在静止画面上拖框，按 **Enter** 确认。绿色边框表示实际裁剪范围。调整机位，让手势和书本都能落入同一个框；把这组归一化坐标交给丙用于首次联调。
3. 摆好姿势后，在窗口内按**空格**开始录制，保持 5 秒。随后会显示这一段首、中、末三张裁剪图。按 **Enter** 保存，按 **R** 重录，按 **Esc** 退出。已经确认保存的片段支持下次继续采集。
4. 每类录两段。第二段可略换手的角度或距离。空闲样本可以分别拍空桌和自然放下的手。每段按 6 帧/秒导出约 30 张 JPEG。同一工作区内，乙可以直接读取每段的 `images/manifest.json` 及同目录图片。

默认输出到 `fixtures/local/quick-train/<类别>-<序号>/`。每段保留原始 AVI、记录取景框和视频名的 `clip.json`、裁剪图及 `images/manifest.json`。`fixtures/local/` 受 Git 忽略。队友在不同克隆中联调时，可将选定的可共享图片组（JPEG 和清单）放到例如 `fixtures/shared/<clipId>/` 并提交，双方使用相同的仓库相对路径。另录验证片段可运行以下命令。

```powershell
.\scripts\project-python.ps1 -m camera collect --split val --output fixtures/local/quick-val
```

## 录测试视频或从已有录像选段

要边看画面边手动录制，可在仓库根目录运行 `.\scripts\project-python.ps1 test/camera_recorder.py`。窗口自动连接摄像头 0。点击「开始录制」，完成动作后点击「停止并保存」即可继续录下一段。默认保存到 `fixtures/test-videos/`，也可以在录制前更改目录。关闭窗口会先保存正在录制的片段，再释放摄像头。

下例录制 15 秒完整动作。用于测试时，可以先让合盖水杯稳定入镜，再开盖、保持、合盖、保持。导出测试组时保留过渡和空闲帧，另记预期事件与空闲区间。

```powershell
.\scripts\project-python.ps1 -m camera record fixtures/local/cup-cycle.avi --seconds 15
.\scripts\project-python.ps1 -m camera export fixtures/local/cup-cycle.avi fixtures/local/cup-test --clip-id cup-cycle --split test
```

对已有视频，也可以只选择标签明确的时间段。下例取原片第 2 秒到第 5 秒之间的一段，裁剪到画面中央，并每秒抽 6 帧。

```powershell
.\scripts\project-python.ps1 -m camera export my-thumb.avi fixtures/local/thumb-segment --clip-id my-thumb --label THUMB_UP --split train --start-ms 2000 --end-ms 5000 --roi 0.2 0.2 0.8 0.8 --sample-hz 6
```

选段包含起点、止于终点前，时间单位为毫秒。导出目标使用新目录。同一原片的不同选段使用相同的 `clipId` 和集合，训练、验证、测试分别拍摄。回放用的事件真值单独按原片媒体时间标注，记录 `clipId`、预期动作 ID、动作首次清晰可判的 `tMs` 和空闲起止时间。初始杯盖状态只建立基线。

## 丙接预览与实时裁剪

采集模块在工作线程中独占设备。丙在界面主线程之外调用打开、等待取帧、录制和关闭操作，把新帧通过 Qt 信号交给界面。下例示意单帧交接。

```python
from camera import close_camera, crop_frame, open_camera

stream = open_camera(device_id=0)
try:
    frame = stream.wait_for_frame()
    preview_bgr = frame.bgr
    crop = crop_frame(preview_bgr, (0.2, 0.2, 0.8, 0.8))
    # 交给乙：submit_frame(session_id, frame.frame_id, frame.t_ms, crop)
    next_frame = stream.wait_for_frame(after_id=frame.frame_id)
finally:
    close_camera()
```

`frame.t_ms` 是采集时的单调时钟毫秒。每个消费者保存自己的上一帧编号，调用 `wait_for_frame(after_id)` 取得更新的画面，处理慢时直接取最新帧。原帧和裁剪帧均为只读 BGR `uint8` 数组，在调用方持有引用期间有效。取景框坐标依次为左、上、右、下，范围 0 到 1，相对于原帧。预览镜像、留白和缩放由丙换算。录像保留完整原画面，录制期间可继续从同一采集流取预览帧。

客户端已经按这个约定接好：`frontend/frame_source.py` 把摄像头包装成帧源，同一对象供预览、录制和推理共用；没有摄像头时用 `VideoSource` 按媒体时间回放 `*-label.avi` 或 `*-live.avi`，接口与摄像头一致。界面侧的分工与运行方式见[客户端说明](../frontend/README.md)。

## 乙接离线图片组

`export_clip(video, output, *, clip_id, label, split, roi, start_ms, end_ms, sample_hz)` 返回清单路径。清单是 UTF-8 JSON 数组，以下为一条记录。

```json
{"fileName":"00000060.jpg","clipId":"my-thumb","frameId":"my-thumb:60","tMs":2000.0,"label":"THUMB_UP","split":"train"}
```

`fileName` 相对于清单所在目录。`frameId` 由原片 ID 和从零开始的源帧序号组成，重复选段保持相同 ID。`tMs` 使用解码帧在原片中的媒体时间。`split` 取 `train`、`val`、`test`。训练、验证要求明确类别，整段测试回放允许 `label: null`。后端按时间顺序回放，读入 JPEG 后统一转 RGB 并缩放到模型输入尺寸。

运行 `.\scripts\project-python.ps1 -m unittest discover -s tests -v` 可检查时间戳、取景框、图像方向、重复选段和取消后的文件状态。可变帧率用例使用本机 FFmpeg 生成测试素材。首次实机结果见[摄像头验证记录](../results/camera-check.md)。
