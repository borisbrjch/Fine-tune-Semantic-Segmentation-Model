# M33 — Pipeline fine-tune, đánh giá, ensemble

> **Dành cho:** agent / thành viên của team M33.
> **Đọc trước:** `data.md` (split, class, tiền xử lý — là hợp đồng chung).
> **Đầu ra đề bài:** Model + mIoU report + visualization. Chỉ số: mIoU, per-class IoU, baseline → pilot.

---

## 0. Bức tranh tổng thể

```
BDD100K (mask có sẵn)
   │  data.md: check_data → make_splits → class_stats
   ▼
splits/{train,minival,test,vis_ids}.txt   (chung cả team, commit trong repo)
   │
   ├─ Baseline: model pretrained Cityscapes, KHÔNG train → evaluate trên test
   │
   ├─ Mỗi người: chọn 1 model trong MENU (§4) + 1 hardware profile (§3)
   │     train.py  ──(minival mỗi N iter, lưu best.pt)──►  Drive/checkpoints/<run>/
   │     evaluate.py --split test  ──►  results/<run>/metrics_test.json
   │     visualize.py              ──►  results/<run>/vis/
   │
   └─ Ensemble: ensemble.py nạp các best.pt → trung bình softmax
          → tune trọng số trên minival → báo cáo trên test
   ▼
results/leaderboard.csv + báo cáo (baseline → từng model → ensemble)
```

**Quy tắc vàng:** một codebase, một dataloader, một hàm metric, một định dạng output. Khác nhau giữa các thành viên **chỉ** ở 2 file config: `configs/models/<model>.yaml` và `configs/hw/<profile>.yaml`.

---

## 1. Cấu trúc repo

```
m33-seg/
├── data.md, pipeline.md
├── requirements.txt
├── configs/
│   ├── data.yaml
│   ├── hw/        colab_free.yaml  colab_pro.yaml  gpu_8g.yaml  gpu_12g.yaml  gpu_24g.yaml
│   └── models/    segformer_b1.yaml  deeplabv3p_r50.yaml  ...
├── splits/        train.txt  minival.txt  test.txt  vis_ids.txt
├── src/
│   ├── constants.py     # CLASS_NAMES, PALETTE, IGNORE=255, NUM_CLASSES=19
│   ├── datasets.py      # BDDSegDataset(split_file, img_dir, mask_dir, transform)
│   ├── transforms.py    # train/eval transforms theo data.md §7
│   ├── models.py        # REGISTRY + wrapper thống nhất (§5)
│   ├── metrics.py       # confusion matrix → IoU (§7)
│   ├── train.py
│   ├── evaluate.py
│   ├── ensemble.py
│   ├── visualize.py
│   └── utils.py         # seed, checkpoint save/load atomic, logger, config merge
├── scripts/
│   ├── prepare_data.sh  check_data.py  make_splits.py  class_stats.py
│   └── update_leaderboard.py
├── notebooks/
│   └── colab_train.ipynb   # mount Drive → clone repo → prepare_data → train (auto-resume)
└── results/
    ├── data_stats/
    ├── <run_name>/          # mỗi run một thư mục (§10)
    └── leaderboard.csv
```

**Thứ tự xây dựng:** người giữ vai **Codebase owner** (§11) viết `src/` + `configs/` lõi theo đúng file này, kèm 1 model chạy được (SegFormer-B1). Các thành viên khác **không viết `train.py` riêng** — chỉ thêm model của mình vào `REGISTRY` trong `src/models.py` và tạo `configs/models/<model>.yaml`.

### Môi trường
```bash
pip install -q segmentation-models-pytorch timm transformers albumentations opencv-python-headless pyyaml pandas matplotlib
```
- Colab có sẵn `torch`/`torchvision` — **không** cài lại torch.
- Tuần 1, Codebase owner chạy `pip freeze | grep -iE "torch|timm|transformers|segmentation|albumentations"` trên Colab và ghi version vào `requirements.txt` để cả team dùng cùng version.
- Mỗi run tự ghi `env.txt` (version thư viện + tên GPU) vào `results/<run_name>/`.

---

## 2. Cách chạy (giao diện CLI chung)

```bash
# train (tự resume nếu đã có last.pt của run_name đó)
python -m src.train --model configs/models/segformer_b1.yaml --hw configs/hw/colab_free.yaml \
                    --run-name segformer_b1__colab_free__AN

# đánh giá
python -m src.evaluate --run-name segformer_b1__colab_free__AN --split minival   # chọn/kiểm tra
python -m src.evaluate --run-name segformer_b1__colab_free__AN --split test      # chỉ khi đã chốt
python -m src.evaluate --model configs/models/segformer_b1.yaml --pretrained-only --split test  # baseline zero-shot

# visualize
python -m src.visualize --run-name segformer_b1__colab_free__AN

# ensemble
python -m src.ensemble --runs <run1> <run2> <run3> --tune-on minival --report-on test
```

**`run_name`** = `<model>__<hw>__<viết tắt tên người>` (vd `mask2former_swint__colab_pro__BH`). Thêm hậu tố `__v2` nếu train lại.

Mọi tham số cuối cùng (sau khi merge model + hw + CLI override) được dump vào `results/<run_name>/config.yaml`.

---

## 3. Hardware profiles — chọn theo máy của bạn

| Profile | Máy | Precision | `base_short` | `crop_size` (H×W) | batch × accum | `num_workers` | Ghi chú |
|---|---|---|---|---|---|---|---|
| `colab_free` | T4 16 GB | fp16 + GradScaler | 512 | 512×512 | 8 × 1 (giảm 4×2 nếu OOM) | 2 | Session ngắt bất kỳ lúc nào, quota GPU/ngày hạn chế → **bắt buộc** checkpoint lên Drive |
| `colab_pro` | L4 24 GB / A100 40 GB | bf16 | 720 | 512×1024 | 8 × 1 | 2 | Vẫn có thể ngắt → vẫn checkpoint Drive |
| `gpu_8g` | GPU riêng ~8 GB | fp16 (bf16 nếu RTX 30xx+) | 512 | 512×512 | 4 × 2 | 4 | Chỉ model nhỏ |
| `gpu_12g` | ~12 GB | như trên | 512 | 512×1024 | 4 × 2 | 4–6 | |
| `gpu_24g` | ≥ 24 GB | bf16 | 720 | 720×720 hoặc 512×1024 | 8 × 1 | 6–8 | Như colab_pro, không lo ngắt |

- **Batch hiệu dụng = batch × accum = 8** cho mọi người → so sánh công bằng.
- T4 **không hỗ trợ bf16** → dùng fp16 + `torch.cuda.amp.GradScaler`.
- `eval_short` = `base_short`; logits luôn upsample về 720×1280 khi chấm (data.md §7).

### Ngân sách thời gian (thay cho số epoch cố định)
Mỗi profile có `time_budget_hours` (gợi ý: colab_free 6–10h chia nhiều session, colab_pro 4–8h, GPU riêng 8–12h).
1. Khi bắt đầu run mới, `train.py` chạy 50 iter đầu, đo `sec/iter`.
2. `total_iters = min(max_iters, floor(time_budget_hours*3600*0.85 / sec_per_iter))`, làm tròn xuống bội số 500. Mục tiêu tham khảo: 20k iter (≈ 25 epoch với batch 8); tối thiểu chấp nhận 8k.
3. Ghi `total_iters` vào `config.yaml` của run. **Khi resume không tính lại** (LR schedule phụ thuộc giá trị này).

---

## 4. MENU model — mỗi người nhận một dòng khác nhau

| key (`configs/models/`) | Thư viện | Checkpoint khởi tạo | Init từ | Profile tối thiểu | Có baseline zero-shot? |
|---|---|---|---|---|---|
| `segformer_b0` | HF `SegformerForSemanticSegmentation` | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` | Cityscapes | colab_free / gpu_8g | ✅ |
| `segformer_b1` | HF | `nvidia/segformer-b1-finetuned-cityscapes-1024-1024` | Cityscapes | colab_free / gpu_8g | ✅ |
| `segformer_b2` | HF | `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` | Cityscapes | colab_free (batch 4×2) / gpu_12g | ✅ |
| `segformer_b3` | HF | `nvidia/segformer-b3-finetuned-cityscapes-1024-1024` | Cityscapes | colab_pro / gpu_24g | ✅ |
| `deeplabv3p_mbv2` | `segmentation_models_pytorch` | encoder `mobilenet_v2`, `imagenet` | ImageNet | colab_free / gpu_8g | ❌ |
| `deeplabv3p_r50` | smp | encoder `resnet50`, `imagenet` | ImageNet | colab_free / gpu_8g | ❌ |
| `unet_convnext_t` | smp | encoder `tu-convnext_tiny`, `imagenet` | ImageNet | colab_free / gpu_12g | ❌ |
| `upernet_convnext_t` | HF `UperNetForSemanticSegmentation` | `openmmlab/upernet-convnext-tiny` (ADE20K, thay head 19 class) | ADE20K | colab_pro / gpu_12g | ❌ |
| `mask2former_swint` | HF `Mask2FormerForUniversalSegmentation` | `facebook/mask2former-swin-tiny-cityscapes-semantic` | Cityscapes | colab_pro / gpu_24g | ✅ |
| `mask2former_swins` | HF | `facebook/mask2former-swin-small-cityscapes-semantic` | Cityscapes | colab_pro (A100) / gpu_24g | ✅ |

Gợi ý chia cho đa dạng (để báo cáo có cái so sánh: CNN vs Transformer, ImageNet-init vs Cityscapes-init, nhỏ vs lớn):

| Người | Máy | Gợi ý model |
|---|---|---|
| Colab free #1 | T4 | `segformer_b1` |
| Colab free #2 | T4 | `deeplabv3p_r50` |
| Colab Pro | L4/A100 | `mask2former_swint` hoặc `segformer_b3` |
| GPU riêng | tuỳ VRAM | `upernet_convnext_t` / `segformer_b2` / `unet_convnext_t` |
| Người thứ 5 | tuỳ | dòng còn lại hợp máy, ưu tiên khác "họ" với 4 người kia |

> Trước khi train: **ghi tên vào bảng phân công §11** để không hai người trùng model.
> Thêm model ngoài menu được, miễn là tuân thủ interface §5 và ghi vào bảng.

Mỗi `configs/models/<key>.yaml` gồm: `arch`, `hf_id` hoặc `encoder_name/encoder_weights`, `optimizer` (§6), `lr`, `weight_decay`, `backbone_lr_mult`, `head_lr_mult`, `loss`, `mean/std` (nếu khác mặc định), `size_divisor`.

---

## 5. Interface model thống nhất (`src/models.py`)

```python
class SegModel(nn.Module):
    def compute_loss(self, images, masks) -> torch.Tensor: ...
    # images: [B,3,H,W] đã normalize; masks: [B,H,W] long, 255=ignore

    def predict_logits(self, images) -> torch.Tensor: ...
    # trả về score [B,19,h,w] (h,w tuỳ model). Caller tự upsample bilinear về 720x1280.

def build_model(model_cfg) -> SegModel   # tra REGISTRY[model_cfg.arch]
def param_groups(model, model_cfg)       # chia backbone / head để đặt lr khác nhau
```

Chi tiết từng họ:

- **SegFormer (HF):** `from_pretrained(hf_id, num_labels=19)`. Checkpoint Cityscapes đã đúng 19 class cùng thứ tự → **giữ nguyên head**. `outputs.logits` ở 1/4 độ phân giải → trong `compute_loss` upsample logits (bilinear, `align_corners=False`) lên kích thước mask rồi CE. (Không dùng loss nội bộ của HF để mọi model dùng chung hàm loss.)
- **smp (DeepLabV3+, UNet):** `smp.create_model(arch, encoder_name, encoder_weights="imagenet", classes=19)`. Input H, W phải chia hết cho 32 → trong `predict_logits` **pad** (reflect hoặc 0) lên bội số 32, chạy, rồi **cắt** logits về kích thước gốc. Crop train 512 đã chia hết.
- **UperNet (HF):** `from_pretrained(hf_id, num_labels=19, ignore_mismatched_sizes=True)` (head ADE20K 150 class bị khởi tạo lại — bình thường). Tắt auxiliary head hoặc cộng aux loss hệ số 0.4 — chọn một, ghi vào config.
- **Mask2Former (HF):** không ra logits per-pixel trực tiếp.
  - `compute_loss`: chuyển mask semantic → `mask_labels` (list tensor [n_i,H,W] nhị phân, mỗi class có mặt 1 mask, bỏ 255) + `class_labels` (list tensor [n_i]); gọi `model(pixel_values=..., mask_labels=..., class_labels=...)` → dùng `outputs.loss`.
  - `predict_logits`: `cls = softmax(class_queries_logits)[..., :-1]` ([B,Q,19]), `m = sigmoid(masks_queries_logits)` ([B,Q,h,w]) → `einsum("bqc,bqhw->bchw", cls, m)`.
  - Checkpoint Cityscapes đã đúng 19 class → giữ head.
  - Ghi chú: `predict_logits` của Mask2Former trả **score không phải logits** — `ensemble.py` phải xử lý (§8).

**Smoke test bắt buộc cho mỗi model mới** (`python -m src.train ... --smoke`):
1. 1 batch forward/backward không lỗi, không OOM ở profile của bạn.
2. **Overfit 8 ảnh** trong 300 iter → mIoU trên chính 8 ảnh đó phải tăng rõ (> 0.6). Không tăng → lỗi nhãn / normalize / lr.
3. Với model init Cityscapes: chạy `--pretrained-only --split minival`. mIoU zero-shot phải **rõ ràng > 0** (cỡ vài chục %). Nếu gần 0 → sai thứ tự class, sai normalize, hoặc đọc nhầm mask.

---

## 6. Huấn luyện (`src/train.py`)

| Thành phần | Mặc định |
|---|---|
| Loss | CrossEntropy, `ignore_index=255`. Tuỳ chọn: class weights từ `results/data_stats/class_weights.json`, hoặc OHEM (giữ 25% pixel khó nhất). Mask2Former: loss nội bộ. **Ghi rõ lựa chọn vào config.** |
| Optimizer | AdamW |
| LR / WD | SegFormer: 6e-5, wd 0.01, head ×10 · Mask2Former: 1e-4, wd 0.05, backbone ×0.1, grad clip (max norm) 1.0 · UperNet-ConvNeXt: 1e-4, wd 0.05 · smp: 2e-4, wd 1e-4, encoder ×0.1 |
| Schedule | Linear warmup 1500 iter (hoặc 5% total) → poly decay power 1.0 về 0 tại `total_iters` |
| Precision | Theo profile (§3) |
| Seed | 42 (`random`, `numpy`, `torch`) |
| Eval định kỳ | Mỗi `eval_interval` = 2000 iter (colab_free: 2500) trên **minival** (500 ảnh, native 720×1280) |
| Chọn model | `best.pt` = mIoU minival cao nhất |
| Log | `results/<run>/train_log.csv`: `iter, loss, lr, sec_per_iter, minival_miou`; in ra màn hình mỗi 50 iter. W&B tuỳ chọn. |

### Checkpoint & resume (quan trọng nhất cho Colab)
- Thư mục checkpoint: `ckpt_root/<run_name>/`, với `ckpt_root`:
  - Colab: `/content/drive/MyDrive/M33/checkpoints` (thư mục **chung** đã share — để người làm ensemble lấy được)
  - GPU riêng: thư mục local, xong thì upload `best.pt` lên Drive chung.
- Lưu `last.pt` mỗi 1000 iter **và** mỗi 15 phút (cái nào đến trước). Lưu `best.pt` khi minival mIoU tăng.
- `last.pt` chứa: model, optimizer, scheduler, scaler, `iter`, `best_miou`, `total_iters`, RNG states, `config`.
- **Ghi an toàn:** `torch.save` vào `last.pt.tmp` rồi `os.replace` → tránh file hỏng khi bị ngắt giữa chừng.
- Khi khởi động: nếu tồn tại `last.pt` cho `run_name` → tự resume, in `Resumed from iter X`. Không cần cờ.
- `best.pt` chỉ lưu `model` + `config` (nhẹ, dùng cho evaluate/ensemble).

### Mẹo Colab free
- Notebook `colab_train.ipynb` phải chạy lại được từ đầu bằng "Run all" sau mỗi lần ngắt (mount Drive → pull repo → prepare_data → train auto-resume).
- Nếu hết quota GPU trong ngày: dùng tài khoản khác **vẫn trỏ cùng thư mục checkpoint Drive chung** → resume tiếp.

---

## 7. Đánh giá (`src/evaluate.py`, `src/metrics.py`)

- Tích luỹ **một confusion matrix 19×19 trên toàn bộ split** (bỏ pixel GT = 255), ở độ phân giải **720×1280**.
- `IoU_c = TP / (TP + FP + FN)`; class có `TP+FP+FN = 0` → NaN, loại khỏi trung bình và liệt kê trong `metrics.json`.
- `mIoU` = trung bình IoU 19 class. Kèm: `pixel_acc`, `mAcc`.
- **Không** tính mIoU kiểu trung bình từng ảnh.
- TTA (tuỳ chọn, báo cáo riêng cột `miou_tta`): horizontal flip; có thể thêm multi-scale {0.75, 1.0, 1.25} × `eval_short`. Kết quả chính luôn là **không TTA**.

Output của `evaluate.py --split <s>`:
```
results/<run>/metrics_<s>.json      # {"miou":..,"pixel_acc":..,"macc":..,"per_class":{"road":..,...},
                                    #  "n_images":..,"eval_res":[720,1280],"tta":false,"ckpt":"best.pt","iter":..}
results/<run>/per_class_<s>.csv
results/<run>/confusion_<s>.npy
```

### Baseline → pilot (đúng yêu cầu đề)
| Hàng | Ý nghĩa | Cách chạy |
|---|---|---|
| **Baseline team** | SegFormer-B1 Cityscapes, **không fine-tune**, chạy thẳng trên test BDD100K | `evaluate --pretrained-only` |
| Baseline từng model | Mỗi model init Cityscapes cũng có hàng zero-shot riêng | như trên |
| **Pilot từng model** | Sau fine-tune, `best.pt` | `evaluate --split test` |
| **Pilot ensemble** | §8 | `ensemble.py` |

Model init ImageNet/ADE20K không có zero-shot → so với baseline team. Báo cáo cột `Δ mIoU` so với baseline.

---

## 8. Ensemble (`src/ensemble.py`)

**Không lưu bản đồ xác suất ra đĩa** (1000 ảnh × 720×1280 × 19 class × fp16 ≈ 35 GB mỗi model). Thay vào đó ensemble chạy online:

1. Nạp `config.yaml` + `best.pt` của từng run (lấy từ Drive chung). Tổng tham số của 5 model cỡ vừa < 1 GB ở fp16 → vừa T4.
2. Với mỗi ảnh (batch 1): mỗi model dùng **transform eval của chính nó** → `predict_logits` → upsample về 720×1280 → chuyển thành xác suất:
   - model ra logits → `softmax`;
   - Mask2Former (ra score) → chuẩn hoá `score / score.sum(dim=1, keepdim=True)`.
3. `P = Σ w_k · P_k`, `pred = argmax(P)`.
4. Trọng số `w`:
   - `equal`: đều nhau;
   - `tuned`: grid search trên simplex bước 0.1 (hoặc coordinate ascent nếu > 4 model), **chỉ trên minival**; để tiết kiệm có thể dùng 200 ảnh minival ở độ phân giải 360×640 lúc tune.
5. Báo cáo trên test cả `equal` và `tuned`. Thêm thí nghiệm **bỏ từng model** (leave-one-out) để xem model nào đóng góp.

Output: `results/ensemble__<tên>/` theo đúng format §10 (có `members.json` ghi danh sách run + trọng số).

---

## 9. Visualization (`src/visualize.py`)

Dùng `PALETTE` trong `src/constants.py` và ảnh trong `splits/vis_ids.txt` (24 ảnh cố định) cho **mọi** model.

Mỗi run sinh vào `results/<run>/vis/`:
- `grid_<id>.png`: 4 ô — ảnh gốc | GT overlay (alpha 0.5) | dự đoán overlay | error map (đúng = xám, sai = đỏ, ignore = đen).
- `per_class_iou.png`: bar chart IoU 19 class.
- `confusion_test.png`: confusion matrix chuẩn hoá theo hàng (heatmap).

`visualize.py --compare <run1> <run2> ... ensemble__x` sinh `results/compare/`:
- `compare_<id>.png`: một hàng/ảnh, mỗi cột một model + GT.
- `per_class_compare.png`: grouped bar IoU theo class cho tất cả model.
- `leaderboard.png`: mIoU từng model (baseline → pilot → ensemble).

---

## 10. Hợp đồng đầu ra mỗi run (bắt buộc — để ensemble và báo cáo tự động)

```
results/<run_name>/               ← commit vào git
├── config.yaml                   # config đã merge, có total_iters
├── env.txt                       # version thư viện + GPU
├── train_log.csv
├── metrics_minival.json
├── metrics_test.json             # chỉ khi đã chốt
├── per_class_test.csv
├── confusion_test.npy
└── vis/

Drive: MyDrive/M33/checkpoints/<run_name>/best.pt   ← KHÔNG commit vào git
```

Sau khi có `metrics_test.json`: chạy `python scripts/update_leaderboard.py` → cập nhật `results/leaderboard.csv` (cột: `run_name, model, init, hw, total_iters, train_hours, miou_minival, miou_test, miou_test_tta, delta_vs_baseline, owner`), commit, báo nhóm.

---

## 11. Phân công & lịch 3 tuần

### Vai trò (một người có thể giữ nhiều vai)
| Vai | Việc chính | Ai |
|---|---|---|
| Data owner | data.md §1, §5, §6 | ____ |
| Codebase owner | `src/` lõi + `configs/` + notebook Colab + SegFormer-B1 chạy được | ____ |
| Eval & ensemble owner | `metrics.py`, `evaluate.py`, `ensemble.py`, baseline | ____ |
| Vis & report owner | `visualize.py`, leaderboard, báo cáo cuối | ____ |
| Mọi người | 1 model trong menu, train → evaluate → visualize | cả team |

### Bảng nhận model
| Người | Máy / profile | Model key | run_name | Trạng thái |
|---|---|---|---|---|
| | | | | chưa bắt đầu |
| | | | | |
| | | | | |
| | | | | |
| | | | | |

### Lịch
- **Tuần 1:** data sẵn sàng + splits commit · codebase lõi + SegFormer-B1 · baseline zero-shot trên test · mỗi người thêm model của mình, qua smoke test §5.
- **Tuần 2:** train chính thức (theo ngân sách giờ §3) · evaluate minival · chốt `best.pt` cuối tuần · evaluate test.
- **Tuần 3:** ensemble (tune minival, báo cáo test, leave-one-out) · visualization so sánh · viết báo cáo.

---

## 12. Quy tắc cho agent

1. **Không sửa** `splits/`, `src/constants.py`, `src/metrics.py`, `src/transforms.py`, `configs/data.yaml` nếu chưa được team đồng ý. Cần đổi → mở thảo luận, sửa `data.md` / `pipeline.md` trước.
2. Không chạy `evaluate --split test` để chọn hyperparameter hay checkpoint. Test chỉ dùng cho kết quả cuối.
3. Mọi thứ khác nhau giữa các run phải nằm trong config, không hard-code.
4. Trước khi báo "xong": có đủ file §10, leaderboard đã cập nhật, smoke test §5 đã qua.
5. Gặp OOM: giảm batch và tăng accum (giữ batch hiệu dụng 8) → giảm crop → mới đến đổi model. Ghi lại thay đổi trong `config.yaml`.
6. Có lệch so với tài liệu (đường dẫn, version, kết quả lạ) → ghi vào "Nhật ký sai lệch" ở cuối `data.md` hoặc mục dưới.

### Nhật ký sai lệch pipeline
- **2026-12-03 — notebook local:** `notebooks/train_gpu_local.ipynb` (RTX 3060, profile `gpu_12g`) thay cho `colab_train.ipynb`. Chưa có notebook Colab, chưa có `scripts/prepare_data.sh`, các profile khác ngoài `gpu_12g`.
- **2026-12-03 — `src/ensemble.py`:** tune trên **200 ảnh đầu** của `minival.txt` (đã sort), ở 360×640 (GT thu nhỏ bằng nearest). ≤ 4 model: grid simplex bước 0.1; > 4 model: coordinate ascent 2 vòng. Đầu ra `results/ensemble__<tên>/`: `metrics_test.json` = trọng số tuned, `metrics_test_equal.json`, `metrics_minival*.json`, `members.json` (trọng số + leave-one-out = tuned bỏ 1 model rồi chuẩn hoá lại), `vis/preds/`. Model trả score (Mask2Former) phải đặt `SCORES = True` trong class. `--ckpt-root` để trỏ tới `best.pt` tải về từ Drive.
- **2026-12-03 — REGISTRY hiện chỉ có `segformer`** (config b0–b3). Các họ smp / UperNet / Mask2Former: thành viên tự thêm theo §5.
- **2026-12-03 — transform train:** bước 1 (resize cạnh ngắn = `base_short`) và bước 2 (random scale) của data.md §7 gộp thành **một** lần resize. Kích thước ra giống hệt, chỉ nội suy một lần.
- **2026-12-03 — LR schedule** tính thẳng từ `iter` (warmup tuyến tính → poly 1.0). `last.pt` lưu tham số schedule thay vì state_dict của scheduler. Warmup cố định **1500 iter**, chưa dùng phương án "5% total" → team cần chốt.
- **2026-12-03 — số đo SegFormer-B1, `gpu_12g` (batch 4×2, crop 512×1024, bf16):** 0.353 s/iter → `total_iters` = 20000 (chạm `max_iters`, ≈ 2 h + eval). Peak GPU 3.1 GB. Zero-shot minival mIoU 0.4099. Smoke overfit 8 ảnh: 0.449 → 0.926.
- **2026-12-03 — loss:** cài `ce` và `ce_weighted`. OHEM chưa cài.
