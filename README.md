# M33 — Fine-tune Semantic Segmentation Model

Fine-tune một model semantic segmentation bằng mask do học viên tự gán nhãn trên ảnh BDD100K, rồi đo mức cải thiện mIoU và per-class IoU từ baseline lên pilot.

| Mục | Nội dung |
|---|---|
| Mã đề | M33 · Catalogue mở rộng · Chủ đề gốc: Model Training · Mức độ: Nâng cao |
| Bài toán | Train model segmentation từ mask học viên tạo |
| Input | Ảnh RGB dashcam 1280×720 |
| Output của model | Mask 1280×720, mỗi pixel thuộc 1 trong 19 class (mục 2.2) |
| Sản phẩm nộp | (1) Model checkpoint, (2) mIoU report, (3) Visualization |
| Chỉ số (baseline → pilot) | mIoU, per-class IoU |

> **Trạng thái:** Spec đã chốt phần dữ liệu và cách đo. **Guideline gán nhãn chưa viết** — chờ họp team (xem mục 3.2).

---

## 1. Phạm vi

**Trong phạm vi**
- Fine-tune 1 model segmentation pretrained trên mask học viên.
- Đánh giá trên tập `val` chính thức của BDD100K seg (1000 ảnh, có ground truth).
- So sánh baseline và pilot bằng mIoU và per-class IoU.
- Visualization so sánh: ảnh gốc, ground truth, baseline, pilot.

**Ngoài phạm vi**
- Instance segmentation, panoptic, lane, drivable area, object detection.
- Nộp kết quả lên eval server BDD100K (tập `test` không có mask).
- Train từ đầu (from scratch).

---

## 2. Dữ liệu

Nguồn: Kaggle [`solesensei/solesensei_bdd100k`](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k).
Dữ liệu chỉ để local, **không commit** lên repo (đã chặn trong `.gitignore`).

### 2.1 Kiểm kê: dùng được và không dùng được

Đã kiểm tra trực tiếp trên bản tải về (đếm file, đối chiếu tên ảnh ↔ mask, đọc pixel mask).

| Đường dẫn | Nội dung | Số lượng | Quyết định | Lý do |
|---|---|---|---|---|
| `bdd100k_seg/bdd100k/seg/images/{train,val}/` | Ảnh JPG 1280×720 | 7000 / 1000 | **Dùng** | Ảnh chính của bài |
| `bdd100k_seg/bdd100k/seg/labels/{train,val}/` | Mask `<id>_train_id.png`, PNG 1 kênh (mode `L`), giá trị 0–18 và 255 | 7000 / 1000 | **Dùng** | Ground truth. Khớp 1-1 với ảnh, không thiếu file nào |
| `bdd100k_seg/bdd100k/seg/color_labels/{train,val}/` | Mask màu `<id>_train_color.png` | 7000 / 1000 | Chỉ để xem | Không train trên mask màu. Dùng làm ví dụ minh họa cho guideline và visualization |
| `bdd100k_seg/bdd100k/seg/images/test/` | Ảnh JPG | 2000 | Chỉ để demo | Không có mask, không đo được IoU |
| `bdd100k/bdd100k/images/10k/` | Ảnh JPG | 10000 | **Không dùng** | Bản trùng của `seg/images`. 10 ảnh lệch tên so với bản seg. Ảnh test bị chia vào `testA/testB/trainA/trainB` không rõ nghĩa |
| `bdd100k/bdd100k/images/100k/` | Ảnh JPG (train 70k / val 10k / test 20k) | 100000 | **Không dùng để train có giám sát** | Không có mask semantic. Chỉ 3430 ảnh trùng với `seg/train`, 0 ảnh trùng với `seg/val`. Có thể làm nguồn ảnh cho học viên gán nhãn (chốt khi họp) |
| `bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{train,val}.json` | Box detection, polyline lane, polygon drivable area, attribute ảnh (`weather`, `scene`, `timeofday`) | 1.45 GB / 208 MB | **Không dùng làm ground truth** | Không phải mask semantic 19 class. Tùy chọn: lấy attribute cho 3430 ảnh train trùng tên để phân tích lỗi theo điều kiện |

Các thư mục con `trainA/trainB/testA/testB` trong `images/100k` là cách chia của người đăng Kaggle, không phải split chính thức của BDD100K. Tổng số ảnh mỗi split vẫn khớp split chính thức (70k/10k/20k).

### 2.2 Danh sách class

Mask dùng train ID theo chuẩn 19 class của Cityscapes. Giá trị `255` là pixel bị bỏ qua (ignore) khi train và khi đo.

Tỉ lệ pixel lấy mẫu trên 400 mask (300 mask train chọn ngẫu nhiên với seed 0, cộng 100 mask val đầu tiên):

| ID | Class | % pixel | | ID | Class | % pixel |
|---|---|---|---|---|---|---|
| 0 | road | 22.38 | | 10 | sky | 18.13 |
| 1 | sidewalk | 1.98 | | 11 | person | 0.27 |
| 2 | building | 13.13 | | 12 | rider | 0.01 |
| 3 | wall | 0.43 | | 13 | car | 8.06 |
| 4 | fence | 0.72 | | 14 | truck | 1.34 |
| 5 | pole | 0.90 | | 15 | bus | 0.57 |
| 6 | traffic light | 0.10 | | 16 | train | 0.02 |
| 7 | traffic sign | 0.39 | | 17 | motorcycle | 0.02 |
| 8 | vegetation | 12.96 | | 18 | bicycle | 0.01 |
| 9 | terrain | 0.99 | | 255 | ignore | 17.56 |

Lưu ý:
- Dữ liệu mất cân bằng mạnh. `rider`, `train`, `motorcycle`, `bicycle` mỗi class chiếm ≤ 0.02% pixel. IoU của các class này sẽ thấp và dao động nhiều, nên báo cáo riêng thay vì chỉ nhìn mIoU.
- Pixel `255` chiếm khoảng 17.6%. Không tính các pixel này vào loss và metric.

---

## 3. Mask học viên tạo

### 3.1 Ràng buộc kỹ thuật (cố định, guideline phải tuân theo)

Mask học viên phải đúng format ground truth gốc để dùng chung code train và eval:

- PNG 1 kênh (mode `L`), `uint8`, đúng kích thước ảnh gốc 1280×720.
- Giá trị pixel: `0–18` theo bảng 2.2. Dùng `255` cho vùng không chắc chắn hoặc không gán nhãn.
- Tên file: `<image_id>_train_id.png`, trong đó `<image_id>` trùng tên ảnh gốc (bỏ `.jpg`).
- Đặt tại `student_masks/train/`.
- Không gán nhãn ảnh thuộc `seg/val`. Tập này chỉ dùng để đánh giá.

### 3.2 Cần chốt khi họp team (guideline)

1. **Nguồn ảnh để gán nhãn.** Đề xuất: lấy một subset của `seg/train`. Khi đó có ground truth gốc để đo chất lượng mask học viên (IoU giữa mask học viên và ground truth). Nếu lấy ảnh từ `images/100k` thì không có cách đối chiếu này.
2. **Số ảnh**, chia ảnh cho từng người, và hạn hoàn thành.
3. **Tool gán nhãn** (ví dụ CVAT, Label Studio) và cách export ra đúng format ở mục 3.1.
4. **Phạm vi class:** gán đủ 19 class hay gộp bớt class.
5. **Quy tắc gán nhãn:** đường biên, vật bị che khuất, vật nhỏ ở xa, khi nào dùng `255`.
6. **QA:** tỉ lệ review chéo, ngưỡng chấp nhận một mask.
7. **Có commit `student_masks/` lên repo hay không.** Mask PNG nhỏ nên commit được, nhưng cần thống nhất trước.

---

## 4. Thí nghiệm: baseline → pilot

| Run | Model | Dữ liệu train | Đánh giá trên |
|---|---|---|---|
| **Baseline** | Model pretrained trên Cityscapes, không fine-tune | — | `seg/val` (1000 ảnh) |
| **Pilot** | Cùng model, fine-tune | `student_masks/train/` | `seg/val` (1000 ảnh) |
| Tham chiếu (tùy chọn) | Cùng model, fine-tune | Ground truth gốc của **đúng các ảnh** học viên đã gán nhãn | `seg/val` (1000 ảnh) |

- Model đề xuất (chốt khi họp): SegFormer, checkpoint [`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024). Lý do: model này dùng cùng 19 class Cityscapes với BDD100K, nên baseline chạy được ngay mà không cần đổi lớp output.
- Run tham chiếu tách riêng ảnh hưởng của chất lượng mask: chênh lệch giữa run tham chiếu và pilot là phần mất đi do mask học viên kém chính xác hơn ground truth.
- Không train và không chọn checkpoint trên `seg/val`. Nếu cần chọn checkpoint hay hyperparameter, tách 10% dữ liệu train làm tập dev.
- Ghi lại cho mỗi run: model, số ảnh train, số epoch, learning rate, batch size, input size, seed.

---

## 5. Cách đo

- Cộng dồn một confusion matrix 19×19 trên toàn bộ 1000 ảnh `seg/val`. Không tính IoU từng ảnh rồi lấy trung bình.
- Đo ở độ phân giải gốc 1280×720. Nếu model dự đoán ở kích thước khác, resize prediction về 1280×720 bằng nearest neighbor trước khi đo.
- Bỏ mọi pixel có ground truth bằng `255`.
- `IoU_c = TP_c / (TP_c + FP_c + FN_c)`.
- `mIoU` = trung bình `IoU_c` của 19 class.

---

## 6. Sản phẩm đầu ra

| Sản phẩm | Nội dung |
|---|---|
| Model | Checkpoint của pilot. File lớn hơn 100 MB không commit, ghi link tải trong report |
| mIoU report | Bảng per-class IoU của baseline, pilot (và tham chiếu nếu có), cột chênh lệch, mIoU, cấu hình mỗi run |
| Visualization | Lưới ảnh gốc / ground truth / baseline / pilot trên cùng một bộ ảnh `seg/val` cố định, cộng vài ảnh `seg/images/test` để demo. Tô màu bằng bảng màu của `color_labels` |

---

## 7. Cấu trúc thư mục data (local)

```
Fine-tune-Semantic-Segmentation-Model/
├── bdd100k_seg/bdd100k/seg/          # dùng: images/, labels/, color_labels/
├── bdd100k/bdd100k/images/{10k,100k}/ # không dùng (xem 2.1)
├── bdd100k_labels_release/            # không dùng làm ground truth (xem 2.1)
└── student_masks/train/               # mask học viên (mục 3)
```

Giải nén bản Kaggle vào thư mục gốc của repo để có đúng các đường dẫn trên.

---

## 8. License

- Code trong repo: [MIT](LICENSE).
- Dữ liệu BDD100K không nằm trong repo và không thuộc license MIT ở trên. Dataset có điều khoản sử dụng riêng của nhóm phát hành. Đọc điều khoản tại [bdd100k.com](https://bdd100k.com) trước khi dùng hoặc chia sẻ lại dữ liệu.
