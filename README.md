# Slider Spatial Localization Dataset v5 (`10,007` Unique Verified Pairs)

Large-scale deduplicated 1D horizontal localization dataset upgraded from `1,000` samples (15 unique backgrounds) to **`10,007` unique `(background, piece)` pairs** with **100% verified sub-pixel consensus labels**.

## Dataset Statistics (v5.0.0 — 2026-12-21)

| Metric | v1 (2026-12-19) | v5 (2026-12-21) |
|---|---|---|
| **Unique `(bg, piece)` pairs** | 1,000 (with duplicates) | **`10,007` (100% deduplicated by MD5)** |
| **Unique backgrounds** | 15 | **`10,007`** |
| **Multi-pass consensus (`n_pass >= 2`)** | — | **`9,937` (`99.3%`)** |
| **Total verified passes aggregated** | 563 | **`133,855`** |
| **Heuristic labels** | 437 | **`0` (100% verified ground truth)** |
| **Train / Held-out Val split** | — | **`9,748` train / `259` val** |

## Repository Structure

```text
aliyun-captcha-dataset/
├── images/
│   ├── bg_00000.png ... bg_10006.png       (10,007 RGB backgrounds, 300×300)
│   └── piece_00000.png ... piece_10006.png (10,007 RGBA pieces with alpha mask)
├── splits/
│   ├── train_v5.jsonl                          (9,748 training records)
│   └── val_golden.jsonl                        (259 held-out validation records)
├── labels.json                                 (JSON array, backwards-compatible with v1 schema)
├── labels.jsonl                                (Streaming JSON Lines format)
├── metadata.json                               (Dataset summary & label convention metadata)
└── train.py                                    (Reference PyTorch training script)
```

## Label Schema (`labels.json` & `labels.jsonl`)

```json
{
  "id": 0,
  "bg_image": "images/bg_00000.png",
  "piece_image": "images/piece_00000.png",
  "target_point": {
    "x": 160.41,
    "y": 148
  },
  "pair_key": "3ecfc88c1bcd:fdef2b500d5e",
  "bg_hash": "3ecfc88c1bcd",
  "piece_hash": "fdef2b500d5e",
  "n_pass": 14,
  "split": "train",
  "label_source": "KB_verified"
}
```

- `target_point.x`: Sub-pixel horizontal coordinate (`0.00–300.00`) of the target left edge, computed via outlier-trimmed median (`|x - median| <= 3.5px`) across `n_pass` independent verifications.
- `target_point.y`: Vertical center of the RGBA piece alpha mask.

## License

MIT License
