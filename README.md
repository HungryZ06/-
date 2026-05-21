# 多模态情绪识别系统

基于 **Python + PyTorch** 的课程项目，使用 RAVDESS 数据集构建人脸视觉模态与语音听觉模态的多模态情绪识别系统。系统支持训练、验证、测试、本地单样本推理，以及摄像头实时识别。

本项目识别三类情绪：

| 英文标签 | 中文含义 | RAVDESS 情绪编号 |
| --- | --- | --- |
| `calm` | 平静 | `01` |
| `happy` | 开心 | `03` |
| `angry` | 生气 | `05` |

> 说明：本项目源码中的标签映射以 `src/config.py` 为准，当前将 RAVDESS 文件名第三段编号 `01` 映射为 `calm/平静`。

## 功能特性

- 使用 RAVDESS 数据集进行三分类情绪识别
- 支持人脸视觉模态和语音听觉模态
- 视频自动抽帧
- 使用 OpenCV Haar Cascade 进行人脸检测与裁剪
- 音频自动提取 log-mel spectrogram 特征
- 支持 train / val / test 数据集划分
- 视觉分支支持 ResNet18 或自定义 CNN
- 音频分支使用 CNN
- 多模态融合方式为视觉特征与音频特征 concat
- 支持视觉模型、音频模型、融合模型分别训练
- 支持 accuracy、precision、recall、f1-score、confusion matrix 评估
- 支持本地图片 + 音频推理
- 支持摄像头实时视觉识别
- 支持摄像头 + 麦克风多模态实时识别

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── checkpoints/
│   └── .gitkeep
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── config.py
    ├── dataset.py
    ├── evaluate.py
    ├── predict.py
    ├── realtime_predict.py
    ├── smoke_test.py
    ├── train_audio.py
    ├── train_fusion.py
    ├── train_visual.py
    ├── models/
    │   ├── __init__.py
    │   ├── audio_model.py
    │   ├── fusion_model.py
    │   └── visual_model.py
    ├── preprocessing/
    │   ├── __init__.py
    │   ├── audio_features.py
    │   ├── face_crop.py
    │   ├── preprocess_ravdess.py
    │   ├── ravdess.py
    │   └── video_frames.py
    └── utils/
        ├── __init__.py
        ├── metrics.py
        ├── seed.py
        └── train_utils.py
```

## 环境要求

推荐环境：

- Python 3.10 或 3.11
- PyTorch 2.1+
- Windows / Linux / macOS 均可运行
- 摄像头实时识别需要本机摄像头
- 多模态实时识别需要本机摄像头和麦克风

## 安装依赖

克隆项目：

```bash
git clone https://github.com/your-username/multimodal-emotion-recognition.git
cd multimodal-emotion-recognition
```

创建虚拟环境：

```bash
python -m venv .venv
```

Windows 激活虚拟环境：

```bash
.venv\Scripts\activate
```

Linux / macOS 激活虚拟环境：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

如果需要使用 GPU，请根据你的 CUDA 版本从 PyTorch 官网安装对应版本的 `torch`、`torchvision`、`torchaudio`。

安装完成后，可以先运行一次模型前向传播自检：

```bash
python -m src.smoke_test
```

如果输出 `Smoke test passed.`，说明模型结构和基础依赖可正常工作。

## 数据集准备

本项目使用 RAVDESS 数据集：

RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song

请从官方渠道下载 RAVDESS 的 speech 视频和音频数据。推荐至少准备以下数据：

- `Video_Speech_Actor_01`
- `Video_Speech_Actor_02`
- ...
- `Video_Speech_Actor_24`
- `Audio_Speech_Actors_01-24`

推荐目录结构如下：

```text
data/
└── RAVDESS/
    ├── Video_Speech_Actor_01/
    ├── Video_Speech_Actor_02/
    ├── ...
    ├── Video_Speech_Actor_24/
    └── Audio_Speech_Actors_01-24/
```

RAVDESS 文件名示例：

```text
03-01-02-01-01-01-01.mp4
03-01-03-01-01-01-01.wav
03-01-05-01-01-01-01.mp4
```

文件名由 7 个字段组成：

```text
Modality - Vocal channel - Emotion - Intensity - Statement - Repetition - Actor
```

本项目会自动解析文件名，并按源码配置只保留编号 `01`、`03`、`05` 三类样本，分别映射为 `calm`、`happy`、`angry`。

## 数据预处理

运行以下命令：

```bash
python -m src.preprocessing.preprocess_ravdess --raw_dir data/RAVDESS --output_dir data/processed
```

预处理流程包括：

- 遍历 RAVDESS 原始文件
- 解析文件名中的情绪标签
- 将视频样本和音频样本按 actor、statement、repetition 等信息配对
- 从视频中均匀抽取若干帧
- 对视频帧进行人脸检测和裁剪
- 对音频提取 log-mel spectrogram
- 划分 train / val / test
- 保存 `metadata.csv`

预处理完成后会生成：

```text
data/
└── processed/
    ├── frames/
    ├── faces/
    ├── mels/
    └── metadata.csv
```

常用参数：

```bash
python -m src.preprocessing.preprocess_ravdess \
  --raw_dir data/RAVDESS \
  --output_dir data/processed \
  --frames_per_video 8 \
  --val_size 0.15 \
  --test_size 0.15 \
  --seed 42
```

Windows PowerShell 可以写成一行：

```bash
python -m src.preprocessing.preprocess_ravdess --raw_dir data/RAVDESS --output_dir data/processed --frames_per_video 8 --val_size 0.15 --test_size 0.15 --seed 42
```

## 训练模型

### 训练视觉模型

默认使用 ResNet18，不加载在线预训练权重，适合离线运行：

```bash
python -m src.train_visual --metadata data/processed/metadata.csv --epochs 20
```

使用自定义 CNN：

```bash
python -m src.train_visual --metadata data/processed/metadata.csv --backbone simple_cnn --epochs 20
```

训练完成后，最佳模型保存为：

```text
checkpoints/visual_best.pt
```

### 训练音频模型

```bash
python -m src.train_audio --metadata data/processed/metadata.csv --epochs 20
```

训练完成后，最佳模型保存为：

```text
checkpoints/audio_best.pt
```

### 训练多模态融合模型

直接训练融合模型：

```bash
python -m src.train_fusion --metadata data/processed/metadata.csv --epochs 20
```

也可以先训练视觉模型和音频模型，再加载两个分支的权重进行融合训练：

```bash
python -m src.train_fusion \
  --metadata data/processed/metadata.csv \
  --visual_checkpoint checkpoints/visual_best.pt \
  --audio_checkpoint checkpoints/audio_best.pt \
  --epochs 20
```

Windows PowerShell 一行写法：

```bash
python -m src.train_fusion --metadata data/processed/metadata.csv --visual_checkpoint checkpoints/visual_best.pt --audio_checkpoint checkpoints/audio_best.pt --epochs 20
```

训练完成后，最佳模型保存为：

```text
checkpoints/fusion_best.pt
```

## 模型评估

评估融合模型：

```bash
python -m src.evaluate --metadata data/processed/metadata.csv --model_type fusion --checkpoint checkpoints/fusion_best.pt --split test
```

评估视觉模型：

```bash
python -m src.evaluate --metadata data/processed/metadata.csv --model_type visual --checkpoint checkpoints/visual_best.pt --split test
```

评估音频模型：

```bash
python -m src.evaluate --metadata data/processed/metadata.csv --model_type audio --checkpoint checkpoints/audio_best.pt --split test
```

评估脚本会输出：

- accuracy
- precision
- recall
- f1-score
- confusion matrix

混淆矩阵图片会保存到：

```text
outputs/
```

## 本地单样本预测

使用一张人脸图片和一段语音音频进行融合预测：

```bash
python -m src.predict --image path/to/face.jpg --audio path/to/audio.wav --checkpoint checkpoints/fusion_best.pt
```

输出示例：

```text
Predicted emotion: happy (开心)
Probabilities:
  calm  (平静): 0.0412
  happy (开心): 0.9124
  angry (生气): 0.0464
```

说明：

- 图片可以是完整人脸图片，脚本会自动检测并裁剪人脸
- 音频会自动重采样并提取 log-mel spectrogram
- 输出为三类情绪概率

## 摄像头实时识别

### 实时视觉识别

使用摄像头采集人脸画面，并使用视觉模型实时预测：

```bash
python -m src.realtime_predict --model_type visual --checkpoint checkpoints/visual_best.pt
```

### 实时多模态识别

使用摄像头采集人脸画面，同时使用麦克风维护最近约 3 秒音频窗口，并使用融合模型预测：

```bash
python -m src.realtime_predict --model_type fusion --checkpoint checkpoints/fusion_best.pt
```

运行后：

- 摄像头窗口会显示当前预测情绪
- 窗口中会显示三类情绪概率
- 按 `q` 退出

如果摄像头不是默认设备，可以指定摄像头编号：

```bash
python -m src.realtime_predict --model_type visual --checkpoint checkpoints/visual_best.pt --camera 1
```

## 主要实现说明

### 视觉分支

视觉输入为人脸图像或视频帧裁剪后的人脸区域。模型支持：

- ResNet18
- Simple CNN

视觉分支会输出一个视觉特征向量，并可单独进行三分类预测。

### 音频分支

音频输入为语音文件或麦克风音频。系统会将音频转换为：

```text
log-mel spectrogram
```

音频 CNN 会对 log-mel 特征进行卷积建模，并输出音频特征向量。

### 多模态融合

融合模型使用特征拼接：

```text
fused_feature = concat(visual_feature, audio_feature)
```

拼接后的特征送入全连接分类器，输出三类情绪概率。

## 常见问题

### 1. 为什么平静对应编号 `01`？

本项目的实际标签含义由源码 `src/config.py` 决定。当前配置为：

```python
EMOTION_ID_TO_NAME = {
    1: "calm",
    3: "happy",
    5: "angry",
}
```

因此预处理时会把文件名第三段为 `01` 的样本作为 `calm/平静`，并过滤掉不在该映射中的情绪编号。

### 2. 为什么 ResNet18 默认不加载预训练权重？

为了保证项目在无网络环境下也能直接运行，默认不下载预训练权重。如果你希望使用 ImageNet 预训练权重，可以在训练视觉模型或融合模型时加上：

```bash
--pretrained_visual
```

例如：

```bash
python -m src.train_visual --metadata data/processed/metadata.csv --pretrained_visual
```

### 3. 实时识别打不开摄像头怎么办？

可以尝试指定不同摄像头编号：

```bash
python -m src.realtime_predict --model_type visual --checkpoint checkpoints/visual_best.pt --camera 1
```

也请检查系统是否允许 Python 访问摄像头。

### 4. 实时融合模式没有麦克风输入怎么办？

请确认已安装 `sounddevice`：

```bash
pip install sounddevice
```

同时检查系统麦克风权限，以及是否存在默认输入设备。

### 5. 训练结果不稳定怎么办？

RAVDESS 数据量较小，三分类训练结果会受划分、帧抽样、训练轮数影响。可以尝试：

- 增加 `--epochs`
- 使用完整 24 位 actor 数据
- 先分别训练视觉和音频模型，再加载分支权重训练融合模型
- 尝试 `--backbone resnet18`
- 使用 GPU 训练

## 适用场景

本项目适合用于：

- 课程设计
- 深度学习实验
- 多模态学习入门
- 情绪识别系统演示
- PyTorch 项目结构练习

## 许可证

本项目仅用于学习、课程作业和科研实验。RAVDESS 数据集版权归原数据集发布方所有，使用时请遵守其官方许可协议。
