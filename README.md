# M33 — Fine-tune Semantic Segmentation Model

Fine-tune một model semantic segmentation bằng mask do học viên tự gán nhãn trên ảnh BDD100K, rồi đo mức cải thiện mIoU và per-class IoU từ baseline lên pilot.

| Mục | Nội dung |
|---|---|
| Mã đề | M33 · Catalogue mở rộng · Chủ đề gốc: Model Training · Mức độ: Nâng cao |
| Bài toán | Train model segmentation từ mask học viên tạo |
| Input | Ảnh RGB dashcam 1280×720 |
| Output của model | Mask 1280×720, mỗi pixel thuộc 1 trong 19 class (mục 2.2) |
| Sản phẩm nộp | (1) Model checkpoint, (2) mIoU report, (3) Visualization |
| Chỉ số (baseline → pilot) | mIoU, per-class IoU (team ghi thêm mAP, pixel acc, mAcc, mục 0.3) |

> **Trạng thái (2026-12-05):** Spec đã chốt phần dữ liệu và cách đo. Pipeline mô tả trong `pipeline.md`. Code train/eval và run đầu tiên (SegFormer-B1) nằm trên nhánh `phu`, chưa merge vào `main`. **Guideline gán nhãn chưa viết** — chờ họp team (xem mục 3.2).

---

## 0. Phân công và quy trình làm việc

### 0.1 Thành viên

| Thành viên | Vai trò | Nhánh | Thư mục tiến độ | Mã owner (tên run) |
|---|---|---|---|---|
| Chu Thiên Phú | Fine-tune model | `phu` | `progress/phu/` | `PHU` |
| Lưu Nhật Nam | Fine-tune model | `nam` | `progress/nam/` | `NAM` |
| Nguyễn Việt Anh | Fine-tune model | `vietanh` | `progress/vietanh/` | `VANH` |
| Hoàng Thu Hương | QC dữ liệu thêm | `huong` | `progress/huong/` | — |
| Nguyễn Anh Thư | Thêm dữ liệu cho class thiểu số | `thu` | `progress/thu/` | — |

Luồng việc giữa các vai trò:

1. Thư thêm ảnh và mask cho class thiểu số, nộp theo lô (mục 0.4).
2. Hương QC từng lô (mục 0.5). Chỉ lô được **Release** mới vào một phiên bản dữ liệu (mục 0.6).
3. Phú, Nam, Việt Anh fine-tune trên phiên bản dữ liệu đó và báo per-class IoU (mục 0.3).
4. Class nào còn IoU thấp thì Thư ưu tiên ở lô sau.

### 0.2 Quy tắc chung

1. **Mỗi người làm trên nhánh của mình**, tạo từ `main`. Không commit thẳng vào `main`. Gộp vào `main` qua Pull Request, cần ít nhất 1 thành viên khác review.
2. **Chỉ sửa tự do trong thư mục tiến độ của mình.** File dùng chung (`splits/`, `src/metrics.py`, `src/transforms.py`, `src/constants.py`, `configs/data.yaml`) chỉ đổi khi team đồng ý, và ghi lý do vào docs.
3. **Việc gì làm cũng phải có docs:** làm gì, tại sao, chạy lệnh nào, kết quả nằm ở đâu. Không có docs thì coi như chưa làm.
4. **Cập nhật tiến độ thường xuyên** trong `progress/<tên>/PROGRESS.md`: thêm một mục sau mỗi buổi làm việc, tối thiểu 2 lần mỗi tuần. Push nhánh lên GitHub cuối mỗi ngày làm việc để có bản sao lưu.
5. Ảnh, mask, checkpoint **không commit** (xem `.gitignore`). Để trên Drive chung của team; trong repo chỉ ghi đường dẫn và checksum SHA-256.
6. Mọi tỉ lệ ghi kèm mẫu số, ví dụ `3/120 ảnh = 2.5%`.

Mẫu một mục trong `PROGRESS.md` (mục mới nhất ở trên cùng):

```markdown
## 2026-12-05
- Đã làm: ...
- Kết quả / số liệu: ... (link tới file trong progress/ hoặc results/)
- Vướng mắc / cần team quyết: ...
- Việc tiếp theo: ...
```

### 0.3 Fine-tune model (Phú, Nam, Việt Anh)

- Mỗi người chọn **một model khác nhau** trong MENU của `pipeline.md` §4. Ghi tên vào bảng phân công trước khi train để không trùng.
- Tên run: `<model>__<hw_profile>__<OWNER>`, ví dụ `segformer_b1__gpu_12g__PHU`.
- Chọn checkpoint và hyperparameter trên `minival`. Chỉ chạy `test` để lấy kết quả cuối của run.
- Baseline chung: SegFormer-B1 Cityscapes zero-shot, test mIoU 0.4677.

**Sau mỗi phiên train** (kể cả run hỏng hoặc dừng giữa chừng), ghi hai thứ:

1. Một dòng vào `progress/<tên>/train_history.csv`. Đây là lịch sử train: chỉ thêm dòng, không xóa dòng cũ.

```csv
date,run_name,commit,model,data_version,change_vs_prev,total_iters,train_hours,miou_minival,miou_test,miou_test_tta,map_test,delta_vs_baseline,status
2026-12-04,segformer_b1__gpu_12g__PHU,abf4fd7,segformer_b1,data_v0,"run đầu, loss ce",20000,2.0,0.5497,0.6066,0.6159,N/A,+0.1389,done
```

2. Một file log phiên `progress/<tên>/runs/<run_name>.md`:

| Mục | Nội dung bắt buộc |
|---|---|
| Định danh | Ngày, người chạy, nhánh, commit hash, máy (GPU, VRAM) |
| Cấu hình | Model, checkpoint khởi tạo, hw profile, `total_iters`, lr, `backbone_lr_mult` / `head_lr_mult`, batch × accum, crop, precision, loss, warmup, seed |
| Thay đổi dữ liệu | Phiên bản dữ liệu (mục 0.6), số ảnh train, các lô mới so với run trước |
| Thay đổi thuật toán | Khác gì so với run trước (loss, augmentation, sampler, LR schedule, model...) và lý do |
| Kết quả | mIoU (minival, test, test TTA), mAP, pixel acc, mAcc; Δ so với baseline và so với run trước của mình |
| Per-class IoU | Bảng đủ 19 class: IoU run này, IoU run trước, Δ. Đánh dấu class thiểu số (mục 0.4) |
| Chi phí | Thời gian train, `sec/iter`, peak GPU memory |
| File | `results/<run>/` (`config.yaml`, `train_log.csv`, `metrics_*.json`, `per_class_*.csv`), link checkpoint trên Drive |
| Nhận xét | Class nào tăng, class nào giảm, nghi do đâu, việc tiếp theo |

mAP cho semantic segmentation tính theo pixel: AP của từng class từ xác suất softmax (one-vs-rest, bỏ pixel `255`), rồi lấy trung bình 19 class. `src/metrics.py` trên nhánh `phu` mới có `miou`, `pixel_acc`, `macc`. Cần bổ sung mAP vào file này (file dùng chung, báo team trước khi sửa). Khi chưa có thì ghi `N/A`, không bỏ trống.

### 0.4 Thêm dữ liệu cho class thiểu số (Thư)

Class thiểu số theo tỉ lệ pixel ở mục 2.2:

- Ưu tiên 1: `rider` (0.01%), `bicycle` (0.01%), `train` (0.02%), `motorcycle` (0.02%).
- Ưu tiên 2: `traffic light` (0.10%), `person` (0.27%), `traffic sign` (0.39%), `wall` (0.43%).
- Cập nhật thứ tự theo per-class IoU mới nhất của người fine-tune.

Quy tắc:

1. Nộp theo **lô**, mã `B01`, `B02`, ... Mỗi lô có `progress/thu/batches/<batch_id>.md`: mục tiêu (class nào, bao nhiêu ảnh), phương pháp, thống kê pixel theo class của lô, đường dẫn trên Drive.
2. Ảnh và mask đúng ràng buộc mục 3.1 (1280×720, PNG mode `L`, giá trị 0–18 và 255). Tên file `add_<batch_id>_<nnnn>.jpg` và `add_<batch_id>_<nnnn>_train_id.png`.
3. **Không** lấy ảnh thuộc `seg/val`, `minival`, `test` của BDD100K, hay ảnh gần trùng với chúng. Làm vậy là rò rỉ dữ liệu đánh giá.
4. Không dùng ảnh không rõ nguồn hoặc không rõ license.
5. **Mỗi ảnh thêm có một dòng** trong `progress/thu/data_manifest.csv`. Ảnh thiếu nguồn hoặc thiếu thông tin model gen thì không được đưa vào QC.

| Cột | Nội dung |
|---|---|
| `file`, `batch_id`, `sha256` | Tên file, lô, checksum ảnh |
| `target_classes` | Class thiểu số mà ảnh này nhắm tới |
| `source_type` | `dataset` / `web` / `generated` / `edited` (copy-paste, inpaint trên ảnh có sẵn) |
| `source` | URL gốc, hoặc tên dataset + id ảnh. Ảnh `edited` ghi cả ảnh nền |
| `author`, `license` | Tác giả và license của ảnh gốc. Ảnh gen ghi license của model (ví dụ CreativeML Open RAIL++-M của SDXL) |
| `gen_model`, `gen_revision` | Model dùng để gen (HF repo id hoặc tên dịch vụ) và revision. Ví dụ `stabilityai/stable-diffusion-xl-base-1.0` @ `462165984030d82259a11f4367a4eed129e94a7b` |
| `gen_method` | `txt2img` / `img2img` / `inpaint` / `controlnet` / `copy_paste` |
| `prompt`, `negative_prompt`, `seed`, `steps`, `cfg`, `gen_params` | Đủ để sinh lại đúng ảnh đó |
| `mask_method` | Gán tay / pre-label bằng model nào rồi sửa tay / mask có sẵn của dataset nguồn |
| `annotator`, `tool`, `created_date` | Người gán, tool (ví dụ CVAT), ngày |
| `notes` | Xử lý thêm (crop, resize, lọc ảnh lỗi...). Ghi `can_review` nếu muốn Hương xem kỹ |

### 0.5 QC dữ liệu thêm (Hương)

Quy trình lấy từ các lab trong `Lab Repo`, đổi từ box sang mask:

- Day07 Guideline-Taxonomy-QC: `docs/QC_CHEATSHEET.md`, `docs/QC_REPORT_TEMPLATE.md`
- Day08 AI-Prelabel: `docs/CALIBRATION_QC.md`
- Day11 Road-Elements: `docs/qc_severity_road_v1.0.md`, `templates/qc1_form.md`

Mỗi lô của Thư đi qua đủ 5 bước. Ghi mọi thứ vào `progress/huong/qc/<batch_id>/`.

**Bước 1. Kiểm bằng máy, toàn bộ lô.** Kiểm các điểm sau. Mọi lỗi ở bước này là lỗi nặng.

- Đủ cặp ảnh–mask, tên file đúng mục 0.4.
- Mask 1280×720, mode `L`, giá trị chỉ trong 0–18 và 255.
- `sha256` khớp manifest. Manifest đủ các cột bắt buộc ở mục 0.4.
- Không trùng, không gần trùng ảnh `seg/val`, `minival`, `test`.

**Bước 2. Duyệt bằng mắt.** Lô ≤ 100 ảnh: duyệt toàn bộ. Lô > 100 ảnh: duyệt mọi ảnh có `can_review`, cộng mẫu ngẫu nhiên ≥ 10% (ghi seed). Mỗi lỗi một dòng trong `qc_review.csv`:

```csv
image,region_or_object,class,error_type,severity,reviewer,note
add_B01_0007.jpg,"xe đạp góc phải",bicycle,sai_mask,chinh,huong,"thiếu bánh sau"
```

| `error_type` | Ý nghĩa |
|---|---|
| `khong` | Ảnh đã duyệt, không lỗi |
| `bo_sot` | Vật có trong ảnh nhưng không có trong mask |
| `thua` | Gán vùng không phải vật (bóng, phản chiếu, hình in) |
| `sai_lop` | Sai class, ví dụ `motorcycle` gán thành `bicycle`, `rider` gán thành `person` |
| `sai_mask` | Đúng vật nhưng biên lệch, tràn hoặc hụt |
| `sai_ignore` | Dùng `255` sai chỗ, hoặc không dùng `255` cho vùng không chắc chắn |
| `anh_gen_loi` | Ảnh gen phi thực tế: vật méo, dị dạng, chữ vô nghĩa, sai phối cảnh |
| `thieu_nguon` | Manifest thiếu nguồn, license, hoặc thông tin model gen |

**Bước 3. Xếp mức lỗi.** Với mỗi lỗi, hỏi: nếu nhãn sai này vào dữ liệu train thì hậu quả là gì? Phân vân giữa hai mức thì chọn mức cao hơn.

| Mức | Gồm | Hệ quả |
|---|---|---|
| `nang` | Lỗi bước 1; `thieu_nguon`; rò rỉ ảnh đánh giá; `sai_lop` hoặc `bo_sot` trên class mục tiêu; `anh_gen_loi` ở vật mục tiêu | 1 lỗi là đủ Rework |
| `chinh` | `sai_mask`; `sai_ignore`; `bo_sot` hoặc `sai_lop` ở class không phải mục tiêu; `anh_gen_loi` ở nền | Rework khi vượt ngưỡng ở bước 5 |
| `nhe` | Thiếu cột không bắt buộc, ghi chú thiếu | Ghi lại, không tính vào tỉ lệ |

**Bước 4. Đo đồng thuận mask.** Hương gán lại mù ≥ 10% ảnh của lô (ít nhất 5 ảnh). Tính IoU từng class mục tiêu giữa mask của Thư và mask của Hương. Ngưỡng chỉnh từ ngưỡng box của lab Day07: vật cao ≥ 50 px cần IoU ≥ 0.85, vật nhỏ hơn cần IoU ≥ 0.70. Ca lệch do quy tắc mơ hồ ghi vào `calibration_decisions.csv` rồi sửa guideline:

```csv
case_id,image,van_de,quyet_dinh,quy_tac_ghi_vao_guideline,phien_ban_guideline
CAL-01,add_B01_0012.jpg,"người dắt xe đạp: rider hay person?","gán person","mục X: người không ngồi trên xe là person",v1.1
```

**Bước 5. Quyết định và báo cáo.** Đi từ trên xuống, dừng ở dòng đầu tiên đúng:

1. **Hold**: thiếu bằng chứng, còn câu hỏi guideline chưa chốt mà ảnh hưởng tới kết luận, hoặc chưa làm đủ bước 1–4.
2. **Rework**: có ≥ 1 lỗi nặng; hoặc ảnh có lỗi (nặng + chính) > 2% số ảnh đã duyệt; hoặc lỗi chính > 5% số vật đã kiểm; hoặc có lỗi lặp cùng một kiểu (lỗi hệ thống, dù số lỗi ít).
3. **Release**: các trường hợp còn lại.

Viết `QC_REPORT.md` theo khung `QC_REPORT_TEMPLATE.md` của lab Day07: (1) mục đích, dữ liệu, phiên bản; (2) phân công và đồng thuận; (3) calibration; (4) kết quả duyệt; (5) quyết định. Mọi tỉ lệ ghi kèm mẫu số. Mẫu nhỏ thì ghi rõ giới hạn: 0 lỗi trên n ảnh, tỉ lệ lỗi thật vẫn có thể tới khoảng 3/n (độ tin cậy 95%).

Khi Rework: Thư sửa và giữ cả bản gốc lẫn bản sửa. Hương QC lại với số vòng mới (vòng 2, 3...) và ghi đủ các vòng trong báo cáo.

### 0.6 Phiên bản dữ liệu

Chỉ lô đã **Release** mới được dùng để train. Hương cập nhật bảng này mỗi khi Release một lô. Người fine-tune ghi phiên bản dữ liệu trong mọi log train.

| Phiên bản | Gồm | Số ảnh train | Ngày | Người release |
|---|---|---|---|---|
| `data_v0` | `splits/train.txt` của BDD100K (nhánh `phu`) | 6500 | 2026-12-03 | — |

### 0.7 Tiến độ chung

| Thành viên | Việc hiện tại | Trạng thái |
|---|---|---|
| Phú | SegFormer-B1, `gpu_12g`, 20000 iter | Xong run 1 (nhánh `phu`): test mIoU 0.6066 (TTA 0.6159), +0.139 so với baseline 0.4677 |
| Nam | Chọn model, smoke test | Chưa bắt đầu |
| Việt Anh | Chọn model, smoke test | Chưa bắt đầu |
| Hương | Script kiểm bước 1, guideline QC cho mask | Chưa bắt đầu |
| Thư | Chọn nguồn ảnh, chuẩn bị lô `B01` | Chưa bắt đầu |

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
