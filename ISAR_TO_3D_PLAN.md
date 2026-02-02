# Pose-Guided ISAR-to-3D 生成项目实施计划

本文档详细描述了基于 Hunyuan3D-2.1 进行 "单幅 ISAR 图像生成 3D 模型" 研究的实施步骤。

## 阶段一：数据构建 (Data Construction)

由于 ISAR 图像的特殊性（投影模糊性），必须构建包含 **"ISAR图像 - 视角姿态 - 3D真值"** 的成对数据集。

### 1.1 3D 模型资产准备
*   **目标对象**: 选择适合 ISAR 成像的刚体类别（如：飞机、舰船、车辆）。
*   **数量建议**: 
    *   **验证阶段 (Debug)**: 1 个物体（单过拟合测试）。
    *   **初步效果**: 10~20 个同类物体。
    *   **论文级实验**: 100~500 个高质量 CAD 模型。
*   **格式**: `.obj` 或 `.glb`，需保证模型是“水密”的 (Watertight) 或规范化的。

### 1.2 ISAR 仿真与姿态采样
*   **仿真器**: 使用现有雷达仿真软件（如 XPatch, CST 或基于 Python 的简易散射点模型）。
*   **视角采样 (Pose Sampling)**:
    *   不要只做随机采样，建议采用**半球均匀采样**。
    *   **范围**: 
        *   俯仰角 (Elevation): 通常 ISAR 为俯视，建议 15° ~ 60°。
        *   方位角 (Azimuth): 0° ~ 360° 均匀覆盖。
    *   **采样密度**: 每个物体渲染 **36 ~ 72 张** ISAR 图像（每 5°~10° 一张）。
*   **数据标注**:
    *   对于每一张生成的 ISAR 图片，记录其归一化的相机参数 (Elevation, Azimuth, Radius)。

### 1.3 数据集目录结构
建议整理为如下格式，方便后续 DataLoader 读取：
```text
dataset/
├── 001_plane/
│   ├── mesh.obj           # 原始3D模型
│   ├── mesh_normalized.obj # 归一化后的模型
│   ├── render_000.png     # ISAR 图像 0
│   ├── render_000.json    # 包含相机姿态 {elev, azim, radius}
│   ├── ...
├── 002_plane/
│   ...
└── dataset_split.json     # 划分 train/val
```

---

## 阶段二：数据预处理 (Preprocessing & Latent Extraction)

为了在 24GB 显存上高效训练，我们需要预先计算 VAE 的 Latent Code，避免训练时重复推理 VAE。

### 2.1 编写 `preprocess_vae.py`
*   **输入**: 数据集目录中的 `mesh_normalized.obj`。
*   **流程**: 
    1.  加载 Hunyuan3D 的 VAE 模型。
    2.  读取 Obj 文件，采样点云或体素化（根据 VAE 输入要求）。
    3.  通过 VAE Encoder 得到 Latent 分布 (Mean, Std)。
    4.  保存为 `.pt` 或 `.npy` 文件。
*   **输出**: 在每个物体文件夹下生成 `latent.pt`。

### 2.2 ISAR 图像预处理
*   **灰度化**: ISAR 是单通道数据。
*   **分辨率**: Resize 到 `336x336` (DiT 标准输入) 或 `518x518` (取决于 Condition Encoder)。
*   **归一化**: 将像素值归一化到 [-1, 1] 或 DINOv2 需要的分布。

---

## 阶段三：模型修改 (Model Architecture Modification)

这是核心创新点。我们需要修改 `Conditioner` 以适应雷达图和姿态注入。

### 3.1 修改 Condition Encoder (`hy3dshape/models/conditioner.py`)
*   **输入通道修改**: 
    *   原模型使用 DINOv2 (处理 RGB)。
    *   **方案 A (推荐)**: 将单通道 ISAR 复制 3 次伪装成 RGB，继续使用预训练 DINOv2 提取特征。
    *   **方案 B (高难度)**: 修改第一层 Conv，从 3 通道改为 1 通道（需要从头训练该层）。
*   **注入姿态信息 (Pose Injection)**:
    *   创建一个简单的 MLP (`PoseEncoder`)，将 (sin(elev), cos(elev), sin(azim), cos(azim)) 映射为特征向量。
    *   将该向量 **相加** 到 Image Token Embedding 中，或者作为额外的 Token 拼接到序列中。

### 3.2 编写自定义 DataLoader (`hy3dshape/data/isar_dataset.py`)
*   继承 PyTorch Dataset。
*   `__getitem__` 返回:
    1.  `vae_latent`: 预处理好的 GT Latent。
    2.  `condition_image`: 预处理好的 ISAR 图片。
    3.  `pose_info`: 相机姿态向量。

---

## 阶段四：训练配置 (Training with LoRA)

使用 LoRA (Low-Rank Adaptation) 进行微调，保护原有几何先验。

### 4.1 编写训练脚本 (`train_isar_lora.py`)
*   基于 `hy3dshape/train_deepspeed.sh` 修改。
*   **超参数建议**:
    *   `Resolution`: 336 (或保持原样 1024/参考配置，建议先小图跑通)。
    *   `Batch Size`: 确保单卡利用率，24G 显存可能需要 gradient_accumulation。
    *   `Learning Rate`: 1e-4 (LoRA 通常比全量微调大一点)。
    *   `LoRA Rank`: 16 或 32。
    *   `Target Modules`: 针对 DiT 的 `qkv` 和 `proj` 层。

### 4.2 训练策略
1.  **Overfitting Test**: 先用 **1个物体的 10 个视角** 训练 1000 iter，验证 Loss 是否下降，生成的 3D 模型能否还原该物体。
2.  **General Training**: 使用全量数据训练。

---

## 阶段五：评估与推理 (Evaluation)

### 5.1 推理脚本
*   输入一张 **测试集** 中的 ISAR 图片 + 对应姿态。
*   **Forward**: Image -> Conditioner -> DiT (Denoising) -> VAE Decoder -> Mesh。
*   **后处理**: 使用 Marching Cubes 提取 Mesh。

### 5.2 评价指标
1.  **Chamfer Distance (CD)**: 计算生成 Mesh 与 GT Mesh 的几何误差。
2.  **IoU (Intersection over Union)**: 体积重合度。
3.  **Projected Consistency**: 将生成的 Mesh 渲染回 ISAR 视角，与输入图片对比相似度（这是 ISAR 特有的感知指标）。

