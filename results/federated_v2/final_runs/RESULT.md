# Kết quả các lần chạy cuối — giao thức v2, 5 cấu hình × 3 seed, mục test

**Trạng thái: MẪU, CHƯA CHẠY.** Điền theo `README.md` phiên bản — (commit đăng ký —); mẫu tạo cùng README phiên bản 1.0,
15/12/2026. Không thêm chỉ số, ô hay tiêu chí sau khi xem số liệu; ô nào không có trong mẫu thì không báo cáo. Không ô nào được
điền trước khi cả 15 mục được phân loại (README mục 7.10).
Nguồn số: `PLAN.json`, `runs/<cấu hình>/seed<S>/{RUN.json, CROSSCHECK.json, flower/…/results.json, flower/…/per_user.csv,
lean/results.json}`, `GATE_WORKSTATION/*/GATE.json`, `analysis/{MAIN_TABLE.csv, COMPARISONS.csv, PER_USER_MEAN.csv.gz,
LEARNING_CURVES.csv, ANALYSIS.json}`, `runs/RUNS_SHA256.txt`, nhật ký của wrapper. Tài liệu nội bộ cho đến khi GVHD đồng ý với
chiến dịch (README, đầu tệp).

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Ngày giờ bắt đầu mục 1 / kết thúc mục 15 (nhật ký wrapper) | — / — |
| Máy (`environment.hostname`, một giá trị cho 30 lần chạy và ba cổng); số lõi; bộ nhớ (dòng in ở bước 0) | — ; — ; — |
| Commit đăng ký `REG` (mục 15 của README) / ngày commit | — / — |
| Commit đầu tiên thêm `tuning_seed7/runs/SELECTED.json` / ngày commit | — / — |
| `REG_RUN` (`git log -1 -- results/federated_v2/final_runs/PLAN.json`) | — |
| README dùng (phiên bản) | — |
| sha256 `SELECTED.json` / sha256 `PLAN.json` | — / — |
| `grid_sha256` trong `SELECTED.json`; `extension_sides` | — ; — |
| `bundle_contract` (phải = `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`) | — |
| `source_sha256` của lần chạy lean theo phương pháp / `SELECTED.json` → `provenance.source_sha256` | baseline — / —; personalized — / —; pfedrec — / —; adaptive — / — |
| `source_sha256` của lần chạy Flower theo phương pháp | baseline —; personalized —; pfedrec —; adaptive — |
| `torch_version` / `numpy_version` / `python_version`; `flwr_version` / `ray_version`; phiên bản wandb (dòng in ở bước 0) | — / — / —; — / —; — |
| `torch_threads`; luồng client và `message-timeout` trong `transport` | —; — / — |
| `tool_sha256` / `gate_stats_sha256` (`ANALYSIS.json`); scipy / numpy khi phân tích | — / —; — / — |
| ItemPop test tái lập, NDCG@10 / HR@10 (phải = 0.2397 / 0.4444 làm tròn 4 chữ số) | — / — |
| ItemPop validation tái lập, NDCG@10 / HR@10 (phải = 0.24960448 / 0.461093) | — / — |
| Tổng thời gian tường: Flower (Σ `wall_clock_seconds`) / lean / thời gian tường của cả hàng đợi | — / — / — |
| Số mục: hợp lệ (a) / phân kỳ (b) / hủy do hạ tầng (c) — tổng số lần thử / lệch (d) / lean bị hủy (e) / thay bằng lean (mục 7.5) | — / — / — (—) / — / — / — |
| Commit đầu tiên và cuối cùng chứa tệp kết quả | — / — |
| Số kiểm thử qua ở tiền kiểm trên laptop (README 14.2): bốn module / runner / `federated-v2` / `v2_final.py` | — / — / — / — |
| W&B: project; tên các lần chạy | — ; — |
| Trạng thái riêng và trạng thái chung: hành động (lưu trữ / xóa), nơi lưu trữ, tổng dung lượng | — ; — ; — |

### 0.1. Kiểm tra tin cậy (README mục 8)

| # | Điều kiện | Quan sát | ĐẠT / HỎNG |
|---|---|---|---|
| K0 | `SELECTED.json` không có trong cây của `REG`; ngày `REG` trước ngày commit thêm `SELECTED.json` | — | — |
| K1 | README tinh chỉnh `ĐÃ CHẠY`; T0–T10 của `tuning_seed7/RESULT.md` đều ĐẠT; `SELECTED.json` đã commit; mọi cấu hình có điểm hợp lệ | — | — |
| K2 | `PLAN.json` dựng lại trùng từng byte; 15 mục đúng thứ tự; `hparams` / `item_aggregation` = `SELECTED.json`; `selected_sha256` đúng | — | — |
| K3 | `git diff 5a91cac REG_RUN -- CODE_PATHS` rỗng; `source_sha256` của lean = `provenance.source_sha256` của tinh chỉnh | — | — |
| K4 | ba cổng trên máy trạm `passed = true`, ≥ 5 người dùng tham gia hơn một lần, cùng máy, tại `REG_RUN` (bảng 0.2) | — | — |
| K5 | cấu hình của 30 lần chạy đúng PLAN và giao thức; `hparams` Flower = lean = dòng điểm chọn của `TUNING_TABLE.csv` | — | — |
| K6 | phân loại (a)–(e) khớp các `results.json`; ≤ 3 lần thử; không mục (d) nào còn mở | — | — |
| K7 | `per_user.csv`: 6040 dòng, 8 cột, `user_idx` 0…6039, không thiếu, nhóm 809 / 2322 / 2909; `summary` = tính lại | — | — |
| K8 | `bundle_contract` của mọi `results.json` và `.meta.json` đúng | — | — |
| K9 | 604 client × 100 vòng; sha256 chọn client = giá trị đăng ký của seed; `never_sampled_users = []`; 100 loss hữu hạn; 20 dòng `in_loop` | — | — |
| K10 | một máy; một bộ thư viện; một `flwr_version` / `ray_version`; một luồng; `message-timeout` = 1800 | — | — |
| K11 | `git_dirty` = false mọi lần chạy; `git_commit` = `REG_RUN` hoặc không khác ở đường dẫn được kiểm; một `source_sha256` mỗi phương pháp mỗi đường | — | — |
| K12 | 15 `CROSSCHECK.json` có `identical = true` (bảng 0.3); `compare` chạy lại trên laptop cho cùng kết quả | — | — |
| K13 | dung lượng trống trước mỗi mục ≥ ngưỡng; 6040 tệp trạng thái riêng mỗi mục hợp lệ; manifest lưu trữ được kiểm; mọi lần hết thời gian được ghi | — | — |
| K14 | ItemPop test và validation tái lập đúng (bảng 0) | — | — |
| K15 | 15 mục có phân loại, đúng thứ tự; một `results.json` mỗi thư mục lần chạy; không tệp đã commit nào bị sửa; `RUNS_SHA256.txt` khớp | — | — |
| K16 | `v2_final.py` và `gate_stats.py` commit trước mục 1; `tool_sha256` và `gate_stats_sha256` khớp `git show REG_RUN:…` | — | — |

### 0.2. Cổng tương đương trên máy trạm (K4)

| Cổng | phương pháp | `identical` | `per_user_csv_identical` | khóa khác nhau | người dùng tham gia hơn một lần | `hostname` / `git_commit` |
|---|---|---|---|---|---|---|
| `default` | baseline | — | — | — | — | — / — |
| `default` | personalized | — | — | — | — | — / — |
| `default` | pfedrec | — | — | — | — | — / — |
| `default` | adaptive | — | — | — | — | — / — |
| `adaptive_sum` (`fusion_init=sum`) | adaptive | — | — | — | — | — / — |
| `rowwise` (K = 2, lr 0.05) | baseline | — | — | — | — | — / — |
| `rowwise` (K = 2, lr 0.05) | personalized | — | — | — | — | — / — |
| `rowwise` (K = 2, lr 0.05) | pfedrec | — | — | — | — | — / — |
| `rowwise` (K = 2, lr 0.05) | adaptive | — | — | — | — | — / — |

### 0.3. Mười lăm mục

| # | Cấu hình | Seed | `run_id` Flower (lần thử thành công) | số lần thử Flower / lean | `status` Flower / lean | phân loại (a–e) | `CROSSCHECK.identical` | thời gian tường Flower / lean (s) | `never_sampled_users` | sha256 chọn client khớp | trống trước (GB) | trạng thái riêng: hành động |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `baseline` | 42 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 2 | `personalized` | 42 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 3 | `pfedrec` | 42 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 4 | `adaptive_sum` | 42 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 5 | `adaptive_module` | 42 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 6 | `baseline` | 43 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 7 | `personalized` | 43 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 8 | `pfedrec` | 43 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 9 | `adaptive_sum` | 43 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 10 | `adaptive_module` | 43 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 11 | `baseline` | 44 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 12 | `personalized` | 44 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 13 | `pfedrec` | 44 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 14 | `adaptive_sum` | 44 | — | — / — | — / — | — | — | — / — | — | — | — | — |
| 15 | `adaptive_module` | 44 | — | — / — | — / — | — | — | — / — | — | — | — | — |

Mục phân kỳ (b): cấu hình, seed, `failed_round`, `failure` — —.

### 0.4. Lần chạy bị hủy hoặc chạy lại (ghi cả khi không có ô nào được tạo ra)

| Ngày giờ | Mục (#, cấu hình, seed) | Đường (Flower / lean) | Lần thử | Dòng báo lỗi / lý do | Xử lý (chạy lại / phân loại) | Có đổi gì ở mã, PLAN hay wrapper không |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |

## 1. Siêu tham số đã dùng (nguồn: `SELECTED.json` → `PLAN.json`; không đổi gì)

| Cấu hình | điểm chọn | K | lr | gộp / lr_eta | chuỗi `hparams` | cờ lr (`edge`) | K thấp nhất / cao nhất | lr_eta thấp nhất / cao nhất | `above_itempop` (validation, tinh chỉnh) | V* validation, seed 7 (tinh chỉnh) | thời gian tường của điểm chọn trong tinh chỉnh (s) | thời gian dự kiến Flower (phút) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | — | — | — | — | — | — | — / — | không áp dụng | — | — | — | — |
| `personalized` | — | — | — | — | — | — | — / — | không áp dụng | — | — | — | — |
| `pfedrec` | — | — | — | — | — | — | — / — | — / — | — | — | — | — |
| `adaptive_sum` (chính) | — | — | — | — | — | — | — / — | không áp dụng | — | — | — | — |
| `adaptive_module` (như đã trích dẫn; mô tả) | — | — | — | — | — | — | — / — | không áp dụng | — | — | — | — |

Kết quả của D1, D3, D7 của tinh chỉnh (README sai lệch Q9; nếu một cái Sai, tiền đề của F1, F3 đã bị bác bỏ trên validation):
D1 —, D3 —, D7 —.

## 2. Bảng chính — mục test, trung bình ± độ lệch chuẩn qua ba seed (nguồn: `MAIN_TABLE.csv`, `target = test`)

*Giao thức v2: 6040 client (1 người dùng = 1 client), 604 client mỗi vòng, 100 vòng; mọi người dùng được chấm ở vòng cuối với
trạng thái riêng họ giữ lúc đó; mỗi người dùng một danh sách cố định gồm mục test và 99 mục âm, chung cho mọi phương pháp và seed;
trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44); siêu tham số chọn trên mục validation với seed 7; Flower, CPU.*

| Cấu hình | NDCG@10 toàn bộ | sparse (809) | medium (2322) | dense (2909) | HR@10 toàn bộ | MRR toàn bộ | seed hợp lệ / nhãn |
|---|---|---|---|---|---|---|---|
| `baseline` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| `personalized` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| `pfedrec` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| `adaptive_sum` (chính) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| `adaptive_module` (như bản đã trích dẫn; mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| ItemPop (mốc, không seed) | — | — | — | — | — | — | không áp dụng |

### 2.1. HR@10 và MRR theo nhóm (phụ lục)

| Cấu hình | HR@10 sparse | HR@10 medium | HR@10 dense | MRR sparse | MRR medium | MRR dense |
|---|---|---|---|---|---|---|
| `baseline` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| `personalized` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| `pfedrec` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| `adaptive_sum` (chính) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| `adaptive_module` (mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| ItemPop | — | — | — | — | — | — |

## 3. Theo seed — mục test (nguồn: `MAIN_TABLE.csv`, cột `value_seed*`)

| Cấu hình | Seed | NDCG@10 toàn bộ | sparse | medium | dense | HR@10 toàn bộ | MRR toàn bộ | nhãn |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 42 | — | — | — | — | — | — | — |
| `baseline` | 43 | — | — | — | — | — | — | — |
| `baseline` | 44 | — | — | — | — | — | — | — |
| `personalized` | 42 | — | — | — | — | — | — | — |
| `personalized` | 43 | — | — | — | — | — | — | — |
| `personalized` | 44 | — | — | — | — | — | — | — |
| `pfedrec` | 42 | — | — | — | — | — | — | — |
| `pfedrec` | 43 | — | — | — | — | — | — | — |
| `pfedrec` | 44 | — | — | — | — | — | — | — |
| `adaptive_sum` | 42 | — | — | — | — | — | — | — |
| `adaptive_sum` | 43 | — | — | — | — | — | — | — |
| `adaptive_sum` | 44 | — | — | — | — | — | — | — |
| `adaptive_module` | 42 | — | — | — | — | — | — | — |
| `adaptive_module` | 43 | — | — | — | — | — | — | — |
| `adaptive_module` | 44 | — | — | — | — | — | — | — |

## 4. So sánh của H1 (nguồn: `COMPARISONS.csv`, `family` = H1; A = `adaptive_sum`)

Hiệu = A − X trên s(m, u) (trung bình ba seed). [khoảng] = bootstrap 95% (10 000 lần, seed 42). p⁺ / p⁻ = Wilcoxon một phía A > X /
A < X (`zero_method="wilcox"`, xấp xỉ chuẩn); Holm trên 6 cho từng chiều (chỉ các dòng ràng buộc). Pratt = p⁺ theo Pratt (đọc thứ
hai). D = hiệu của từng seed. t = t ghép cặp trên ba D (2 bậc tự do; **ba seed không đủ để mang một kiểm định; t chỉ để mô tả**).

| X | nhóm | ràng buộc | n | hiệu NDCG [khoảng] | hiệu HR [khoảng] | hiệu MRR [khoảng] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ | Holm p⁻ | Pratt | D_42 / D_43 / D_44 | t (p) | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `baseline` | sparse | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `personalized` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `personalized` | sparse | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `pfedrec` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `pfedrec` | sparse | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — |
| `baseline` | medium | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |
| `baseline` | dense | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |
| `personalized` | medium | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |
| `personalized` | dense | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |
| `pfedrec` | medium | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |
| `pfedrec` | dense | không (mô tả) | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng |

Kích thước họ Holm dùng (phải = 6 cho mỗi chiều): — / —. So sánh không hợp lệ (mục 7.5, p = 1.0): —.

## 5. H1 toàn thể (README mục 7.2)

| Hạng mục | Giá trị |
|---|---|
| `adaptive_sum` có seed phân kỳ? (seed, vòng) | — |
| Số so sánh: được ủng hộ / bị bác bỏ / không phân biệt / không hợp lệ | — / — / — / — |
| **Phán định H1 toàn thể** (không được ủng hộ — Adaptive phân kỳ / bị bác bỏ / được ủng hộ / không phân định) | — |
| Cờ của tinh chỉnh liên quan (cấu hình, cờ) | — |
| Kịch bản F8 theo d̄_toàn bộ(`adaptive_sum`, `personalized`) (A: \|d̄\| ≤ 0.005; B: d̄ < −0.005; C: d̄ > 0.005) | — |

Câu báo cáo (đánh dấu đúng một câu H1; thêm các câu phụ khi áp dụng; điền {…} từ bảng 4):
- [ ] H1 được ủng hộ: "Ở siêu tham số chọn trên mục validation, Adaptive (khởi tạo fusion đã sửa) có NDCG@10 trên mục test cao
  hơn Baseline, Personalized và PFedRec, trên toàn bộ 6040 người dùng và trên 809 người dùng sparse (điểm theo người dùng trung
  bình ba seed; Wilcoxon một phía, Holm trên sáu so sánh, p < 0.05; khoảng bootstrap 95% của hiệu trên 0; hiệu dương ở cả ba
  seed)."
- [ ] H1 bị bác bỏ: "H1 bị bác bỏ ở kiến trúc đã trích dẫn, K ≤ 16: Adaptive (khởi tạo fusion đã sửa) thấp hơn {X} trên {nhóm}
  (hiệu {d̄} [{L}, {U}], p sau Holm {p̃⁻}, âm ở cả ba seed)." — một dòng cho mỗi so sánh bị bác bỏ: —
- [ ] H1 không phân định: "H1 không được ủng hộ ở kiến trúc đã trích dẫn, K ≤ 16: dữ liệu không phân biệt được Adaptive với {X}
  trên {nhóm} (hiệu {d̄} [{L}, {U}])." — một dòng cho mỗi so sánh không phân biệt: —
- [ ] Adaptive phân kỳ: "H1 không được ủng hộ: ở siêu tham số đã chọn, Adaptive (khởi tạo fusion đã sửa) phân kỳ ở seed {S}."
- [ ] (phụ) So sánh không hợp lệ vì đối thủ: "So sánh với {X} không phán định được vì {X} {phân kỳ / thiếu seed} ở seed {S}."
- [ ] (phụ) Cờ: "Siêu tham số của {X} nằm ở {biên dưới / biên trên} của dải tốc độ học đã thử (hoặc ở K = 16, hoặc ở lr_eta =
  20); tối ưu có thể nằm ngoài dải."
- [ ] (luôn có) Phạm vi: "Các kiểm định đo biến thiên giữa người dùng với ba seed và cách lấy mẫu client này; chúng không đo biến
  thiên giữa các lần huấn luyện, và không nói về tập dữ liệu, siêu tham số hay kiến trúc khác."
- [ ] (luôn có, mô tả) "Với khởi tạo fusion của module như bản đã trích dẫn, NDCG@10 trên mục test là {S̄} ± {SD} (hiệu với biến
  thể chính {d̄} [{L}, {U}]); đây là mô tả, không phải kiểm định."
- [ ] (khi số cũ đứng cạnh) năm khác biệt của README mục 7.8 và phạt `n < 20` cho 177 thay vì 86 người dùng.

## 6. H2: `personalized` − `baseline` (nguồn: `COMPARISONS.csv`, `family` ∈ {H2, H2_group})

| nhóm | ràng buộc | n | hiệu NDCG [khoảng] | hiệu HR [khoảng] | hiệu MRR [khoảng] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ / p⁻ (nhóm, trên 3) | Pratt | D_42 / D_43 / D_44 | t (p) | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng (họ một phần tử) | — | — / — / — | — (—) | — |
| sparse | báo cáo | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — |
| medium | báo cáo | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — |
| dense | báo cáo | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — |

Câu báo cáo (đánh dấu đúng một):
- [ ] "Personalized cao hơn Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁺})."
- [ ] "Personalized thấp hơn Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁻})."
- [ ] "Personalized không phân biệt được với Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}])."
- [ ] "So sánh không phán định được vì {cấu hình} {phân kỳ / thiếu seed} ở seed {S}."

## 7. Sàn: mỗi cấu hình so với ItemPop trên mục test (nguồn: `COMPARISONS.csv`, `family` ∈ {floor, floor_group})

| Cấu hình | nhóm | ràng buộc | n | hiệu NDCG [khoảng] | hiệu HR [khoảng] | hiệu MRR [khoảng] | r | p hai phía | Holm (trên 5) | D_42 / D_43 / D_44 | phán định (trên / dưới / không phân biệt với ItemPop) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — |
| `personalized` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — |
| `pfedrec` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — |
| `adaptive_sum` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — |
| `adaptive_module` | toàn bộ | có | — | — [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — |
| `baseline` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | không áp dụng | không áp dụng |
| `personalized` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | không áp dụng | không áp dụng |
| `pfedrec` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | không áp dụng | không áp dụng |
| `adaptive_sum` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | không áp dụng | không áp dụng |
| `adaptive_module` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | không áp dụng | không áp dụng |

Câu báo cáo (một dòng cho mỗi cấu hình không "trên ItemPop"; không câu nào nếu cả năm "trên"):
- [ ] "{X} không vượt mốc ItemPop trên mục test (hiệu {d̄} [{L}, {U}])." — —
- [ ] "{X} không phân biệt được với ItemPop trên mục test." — —
- [ ] Cả năm cấu hình trên ItemPop: không thêm câu.

## 8. Mô tả (không bao giờ là đại lượng quyết định)

### 8.1. `adaptive_sum` − `adaptive_module` (nguồn: `COMPARISONS.csv`, `family` = descriptive)

| nhóm | n | hiệu NDCG [khoảng] | hiệu HR [khoảng] | hiệu MRR [khoảng] | r | p hai phía (không hiệu chỉnh) | D_42 / D_43 / D_44 | t (p) |
|---|---|---|---|---|---|---|---|---|
| toàn bộ | — | — [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| sparse | — | — [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| medium | — | — [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| dense | — | — [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |

### 8.2. Số validation của cùng các lần chạy (nguồn: `MAIN_TABLE.csv`, `target = valid`; mang độ khớp của việc chọn, README mục 7.9)

| Cấu hình | NDCG@10 toàn bộ | sparse | medium | dense | HR@10 toàn bộ | MRR toàn bộ | validation − test, NDCG@10 toàn bộ (F4) |
|---|---|---|---|---|---|---|---|
| `baseline` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `personalized` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `pfedrec` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `adaptive_sum` (chính) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `adaptive_module` (mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| ItemPop | — | — | — | — | — | — | — |

### 8.3. Đường học (nguồn: `LEARNING_CURVES.csv`; chỉ validation, các client của vòng; trung bình ba seed)

NDCG@10 validation của các client của vòng / của ItemPop trên đúng các client đó:

| Cấu hình | vòng 5 | vòng 25 | vòng 50 | vòng 75 | vòng 100 | loss huấn luyện vòng 1 / vòng 100 |
|---|---|---|---|---|---|---|
| `baseline` | — / — | — / — | — / — | — / — | — / — | — / — |
| `personalized` | — / — | — / — | — / — | — / — | — / — | — / — |
| `pfedrec` | — / — | — / — | — / — | — / — | — / — | — / — |
| `adaptive_sum` (chính) | — / — | — / — | — / — | — / — | — / — | — / — |
| `adaptive_module` (mô tả) | — / — | — / — | — / — | — / — | — / — | — / — |

Hình đường học (tệp, nếu vẽ): —.

## 9. Đối chiếu dự đoán (README mục 9)

| # | Đại lượng quyết định | Giá trị | Ngưỡng / quy tắc | Phán định (Đúng / Sai / Không phân biệt) | Ghi chú (SE ghép cặp khi có; cấu hình thiếu seed) |
|---|---|---|---|---|---|
| F1 | d̄_toàn bộ(`personalized`, `baseline`) | — | > 0.02 (Đúng > 0.021; Sai < 0.019) | — | — |
| F2 | d̄_toàn bộ(m, ItemPop) cho `personalized` / `pfedrec` / `adaptive_sum` | — / — / — | mỗi cái > 0 với biên 0.001; 3/3 | — | — |
| F3 | \|S̄_toàn bộ(`baseline`) − IP_T\| | — | ≤ 0.03 (Đúng ≤ 0.029; Sai > 0.031) | — | — |
| F4 | V̄ − S̄ (toàn bộ) cho năm cấu hình | — / — / — / — / — | mỗi cái > 0 với biên 0.001; 5/5 | — | — |
| F5 | S̄(`adaptive_sum`) − S̄(`adaptive_module`), toàn bộ | — | > −0.003 (Đúng > −0.002; Sai < −0.004) | — | — |
| F6 | độ lệch chuẩn qua seed, NDCG@10 toàn bộ, năm cấu hình | — / — / — / — / — | mỗi cái < 0.01 (Đúng: cả năm < 0.009; Sai: một > 0.011) | — | — |
| F7 | S̄_sparse − S̄_dense cho năm cấu hình | — / — / — / — / — | mỗi cái > 0 với biên 0.001; 5/5 | — | — |
| F8 | phán định H1 toàn thể (bảng 5) | — | ≠ "được ủng hộ" | — | kịch bản: — |
| F9 | phán định so sánh `adaptive_sum` − `baseline`, toàn bộ | — | "được ủng hộ" | — | — |
| F10 | d̄_sparse(`adaptive_sum`, `personalized`) − d̄_dense(`adaptive_sum`, `personalized`) | — | > 0 (Đúng > 0.001; Sai < −0.001) | — | SE ≈ — |

## 10. Sai lệch so với đăng ký (ghi trước khi trích bất kỳ ô nào)

| # | Mục của README | Đã đăng ký | Đã xảy ra | Lý do | Ảnh hưởng tới ô nào |
|---|---|---|---|---|---|
| — | — | — | — | — | — |
