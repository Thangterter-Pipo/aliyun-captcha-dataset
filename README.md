# Aliyun FeiLin Slider CAPTCHA Dataset

Dataset 1000 mẫu captcha Aliyun slider (puzzle-style) với **label đã sửa theo ground truth KB-verified**.

## 📊 Thống kê

- **Tổng số samples**: 1000
- **Backgrounds duy nhất**: 15 (Aliyun tái dùng pool nhỏ)
- **Kích thước bg**: 300×300 RGB
- **Kích thước piece**: variable (RGBA với alpha mask)
- **Label sources**:
  - 935 samples: KB-verified (10/15 unique bgs, pixel-perfect match)
  - 65 samples: detectGap heuristic (5/15 unique bgs)

## 📁 Cấu trúc

```
aliyun_captcha_dataset/
├── images/
│   ├── bg_0000.png ... bg_0999.png      (1000 background images, 300×300 RGB)
│   └── piece_0000.png ... piece_0999.png (1000 puzzle pieces, RGBA)
├── labels.json                           (corrected ground truth)
└── metadata.json                         (dataset info)
```

## 🎯 Label Convention (QUAN TRỌNG)

**`target_point.x`** = **gap left edge** trong toạ độ bg (0-300 pixels).

- Gap là **semi-transparent puzzle-shaped overlay** — không phải "vùng tối hơn"
- Production `detectGap` dùng quy ước **bright+edge** (sáng hơn môi trường + cạnh shape)
- KB ground truth được verify bằng `VerifyResult=true` thật từ Aliyun `VerifyCaptchaV3`

### ⚠️ Bẫy label cũ (bài học đắt)

Model trước đó train với label quy ước **darkness-based** (ring_mean − inside_mean) đạt **5px val MAE** nhưng **lệch 68px** so với KB ground truth (±10px = 0%). Model đã học thuộc label sai quy ước.

**Rule**: Trước khi tin metrics của bất kỳ dataset nào, cross-check samples với verified ground truth store. Nếu labels lệch > model error → **LABELS sai, không phải model**.

## 🚀 Cách train

### 1. Load dataset

```python
import json
import numpy as np
from PIL import Image
import torch

# Load labels
labels = json.load(open("labels.json"))

# Load sample
def load_sample(idx):
    bg = np.array(Image.open(f"images/bg_{idx:04d}.png").convert("RGB"))
    piece = np.array(Image.open(f"images/piece_{idx:04d}.png").convert("RGBA"))
    label_x = labels[idx]["target_point"]["x"]
    return bg, piece, label_x
```

### 2. Model architecture (GapCNN)

```python
class GapCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.BatchNorm2d(16), 
            torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.BatchNorm2d(32), 
            torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.BatchNorm2d(64), 
            torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 64, 3, padding=1), torch.nn.BatchNorm2d(64), 
            torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        )
        self.fc = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(64 * 8 * 8, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
    
    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(-1)
```

### 3. Training loop

```python
model = GapCNN()
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(50):
    for bg, piece, label_x in dataset:
        # Normalize to [0, 1]
        bg_tensor = torch.tensor(bg / 255.0).permute(2, 0, 1).unsqueeze(0)
        target = torch.tensor([label_x / 300.0])  # Normalize to [0, 1]
        
        pred = model(bg_tensor)
        loss = criterion(pred, target)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Evaluate
    with torch.no_grad():
        val_preds = model(val_bgs) * 300.0
        val_mae = (val_preds - val_labels).abs().mean()
        print(f"Epoch {epoch}: val MAE = {val_mae:.2f}px")
```

### 4. Evaluation metrics

```python
# MAE (Mean Absolute Error)
mae = (predictions - ground_truth).abs().mean()

# Accuracy within tolerance
acc_10px = (abs(predictions - ground_truth) <= 10).mean() * 100
acc_20px = (abs(predictions - ground_truth) <= 20).mean() * 100

# Expected: MAE < 15px, acc_10px > 70%, acc_20px > 90%
```

## 🔧 Integrate vào production

### Sidecar integration

Production Pipo2Api dùng `unified/solver_sidecar.py` (HTTP `:3849`):

```python
# POST /solve
{
    "bg_b64": "<base64 background image>",
    "obj_b64": "<base64 piece image>"
}

# Response
{
    "x": 170,  # predicted gap left edge
    "confidence": 0.95
}
```

### Closed-loop drag

TS driver (`captcha-playwright.ts`) dùng **closed-loop drag**:
- Đọc `aliyunCaptcha-puzzle`.style.left trong khi kéo
- Dừng khi piece đến `targetLeft = (x − piece_min_x) × scale`
- Release sau khi piece settle

### KB-first strategy

**TRƯỚC KHI dùng model, check KB trước** (md5 lookup):
- 145 unique bgs đã verified trong KB
- Median error: KB ensemble ~7px vs model ~15-30px
- Model chỉ dùng làm fallback khi KB miss

## 📈 Cải thiện đề xuất

### 1. Thêm piece shape làm input

Gap position phụ thuộc piece shape. Concat piece mask vào bg:

```python
# 4-channel input: RGB bg + alpha piece mask
input = torch.cat([bg_tensor, piece_mask_tensor], dim=1)
```

### 2. Classification thay vì regression

Chia x thành bins (0-10, 10-20, ..., 290-300):

```python
# 30 classes instead of 1 regression output
self.fc = torch.nn.Sequential(
    ...,
    torch.nn.Linear(32, 30)  # 30 bins
)
```

### 3. Data augmentation

- Random crop/resize bg (280-320px)
- Random horizontal flip piece
- Color jitter

### 4. Ensemble CNN + KB

```python
def solve(bg, piece):
    # 1. KB lookup (md5)
    kb_x = kb_lookup(bg)
    if kb_x is not None:
        return kb_x, confidence=0.99
    
    # 2. CNN fallback
    cnn_x = cnn_predict(bg, piece)
    return cnn_x, confidence=0.85
```

## 📝 Ghi chú

- **Collection date**: 2026-12-19
- **Collection method**: browser-harness CDP drag from chat.z.ai signup flow
- **Aliyun reuses small bg pool**: ~1000 refreshes → ~15 unique bgs
- **KB source**: `Pipo2Api/test/verified_affordance_dataset` (207 samples, 145 unique bgs)
- **Ground truth verification**: KB labels confirmed by real `VerifyResult=true` from Aliyun `VerifyCaptchaV3`

## 🔗 Related

- Production solver: `Pipo2Api/unified/solver_sidecar.py`
- TS driver: `Pipo2Api/autoreg/src/autoreg/captcha-playwright.ts`
- KB dataset: `Pipo2Api/test/verified_affordance_dataset/labels.jsonl`

## 📄 License

MIT License (dataset collected from public Aliyun captcha widget)

---

**Dataset packaged by Pipo (Hermes agent) — 2026-12-19**
