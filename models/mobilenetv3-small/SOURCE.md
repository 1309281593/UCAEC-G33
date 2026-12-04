# MobileNetV3-Small 1.0 特征提取器（本地 SavedModel）

## 来源

- 权重：Keras Applications `MobileNetV3Small(include_top=True, weights="imagenet")`
- 权重文件：https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v3/weights_mobilenet_v3_small_224_1.0_float.h5
- 架构：Searching for MobileNetV3 (ICCV 2019)，官方 TF-Slim checkpoint 的 Keras 移植
- 参考的原 Hub 模块：`google/imagenet/mobilenet_v3_small_100_224/feature_vector/5`
  - tfhub.dev 已返回 404，现由 Kaggle 托管；未登录无法下载，故用官方 Keras 权重导出结构等价模块。

## 模型签名

- 输入：`images`，float32，NHWC `[batch, 224, 224, 3]`，取值 `[0, 1]`（RGB）
- 输出：float32 `[batch, 1024]` 特征向量
- 读取方式：

```python
model = tf.saved_model.load("models/mobilenetv3-small")
y = model.signatures["serve"](images=x)["output_0"]
```

导出的 SavedModel 对象本身不可直接调用（`_UserObject is not callable`），必须走 `signatures["serve"]`。

## 环境与校验

- 导出环境：Python 3.11.9 / TensorFlow 2.16.1 / Keras 3.15.1
- 导出日期：2026-12-02
- `saved_model.pb` SHA256：`5699362019a642d579084d1306d58be605443679ba77f922f12c4d219fab3229`
- 自检：随机输入 `(1, 224, 224, 3)` → `(1, 1024)`，数值有限；从本仓库路径（含中文）加载正常。

## 差异说明

- 与 Hub `feature_vector/5` 结构一致（224 输入、1024 维输出、`[0, 1]` 归一化），但权重来自 Keras 官方移植，Top-1 68.1%，Hub 模型卡为 67.5%，数值不完全相同。
- 同一项目的训练与推理必须使用这一份权重；特征缓存键需包含骨干摘要，不要与其他来源的 MobileNetV3 混用。

## 复现要点

```python
import keras

base = keras.applications.MobileNetV3Small(
    include_top=True, weights="imagenet", input_shape=(224, 224, 3)
)
feat = keras.layers.Flatten(name="feature_vector")(base.get_layer("logits").input)
images = keras.Input((224, 224, 3), dtype="float32", name="images")
outputs = keras.Model(base.input, feat)(keras.layers.Rescaling(255.0)(images))
keras.Model(images, outputs).export("<ASCII 路径>")
```

TensorFlow 无法直接把 SavedModel 写入含中文的路径（报 `is not a directory`）：需先导出到 ASCII 临时目录，再复制到 `models/mobilenetv3-small/`。
