# Kết quả các lần chạy cuối — giao thức v2, 5 cấu hình × 3 seed, mục test

**Trạng thái: MẪU, CHƯA CHẠY.** Điền theo `README.md` phiên bản — (`REG` —); mẫu tạo cùng README phiên bản 1.0, sửa cùng phiên
bản 1.1 (sau phản biện, 15/12/2026) và 1.2 (công cụ đã xây, 16/12/2026). Không thêm chỉ số, ô hay tiêu chí sau khi xem số liệu; ô
nào không có trong mẫu thì không báo cáo. Không ô nào được điền trước khi cả 15 mục được phân loại và các tệp chứa số test được
commit (README mục 7.11).
Nguồn số: `PLAN.json`, `QUEUE.json` (mỗi lần khởi động), `runs/<cấu hình>/seed<S>/{RUN.json, CROSSCHECK.json, flower/…/results.json,
flower/…/per_user.csv, lean/results.json, lean/per_user.csv, lean.aborted.*/…}`, `superseded/runs/…`, `GATE_WORKSTATION/*/GATE.json`
(và `GATE_WORKSTATION/superseded/…`), `analysis/{MAIN_TABLE.csv, COMPARISONS.csv, PER_USER_MEAN.csv.gz, LEARNING_CURVES.csv,
ANALYSIS.json}`, `runs/RUNS_SHA256.txt`, `MANIFEST.sha256` của từng mục trên ổ lưu trữ, nhật ký của wrapper và hàng đợi
(`wrapper.log`, `runs/queue_crash.log`), lịch sử hoạt động (push) của kho trên GitHub. Các mục có ghi "(chỉ khi GVHD đồng ý)" là văn bản có thể vào luận văn: không thuật ngữ hạ tầng.
Một so sánh đơn lẻ dùng "không kết luận"; chỉ H1 toàn thể dùng "không phân định".

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Ngày giờ bắt đầu mục 1 / phân loại xong mục 15 / commit các tệp chứa số test (nhật ký wrapper, `git log`) | — / — / — |
| Máy (`environment.hostname`, một giá trị cho 30 lần chạy và bốn cổng); số lõi; bộ nhớ (`QUEUE.json`) | — ; — ; — |
| `REG` (phiên bản có hiệu lực khi mục 1 bắt đầu) / phiên bản README | — / — |
| `readme_rules_sha256` (`PLAN.json`) / mục 5–9 tại `REG_RUN` của mục 1 và tại HEAD khi chạy `analyse` có cùng hash? (phải: có) / sai lệch mục 5–9 ghi trong `QUEUE.json` (`checks.K0`; phải: không có) | — / — / — |
| `S_ADD` (commit đầu tiên thêm `tuning_seed7/runs/SELECTED.json`) | — |
| K0 (a): `S_ADD` là tổ tiên của `REG`? (phải: không) / `REG` là tổ tiên của `REG_RUN` của mục 1? (phải: có) | — / — |
| K0 (a): mọi commit đã đổi mục 5–9 của README trước mục 1 (mã; `S_ADD` là tổ tiên?) | — |
| K0 (b): thời điểm đẩy lên `origin/registration/v2-final-runs` của `69e2e87`, của v1.1 và của mọi commit trên / thời điểm `S_ADD` lên `origin/feat/clean-retraining-campaign` (lịch sử hoạt động của kho) | — / — |
| `REG_RUN` theo mục (giá trị khác nhau trong 15 `RUN.json`; mỗi giá trị không khác nhau ở `BOUND_PATHS`?) | — |
| sha256 `SELECTED.json` / sha256 `PLAN.json` | — / — |
| `grid_sha256` trong `SELECTED.json`; `extension_sides` | — ; — |
| `bundle_contract` (phải = `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`) | — |
| `source_sha256` của lần chạy lean theo phương pháp / `SELECTED.json` → `provenance.source_sha256` | baseline — / —; personalized — / —; pfedrec — / —; adaptive — / — |
| `source_sha256` của lần chạy Flower theo phương pháp | baseline —; personalized —; pfedrec —; adaptive — |
| `torch_version` / `numpy_version` / `python_version`; `flwr_version` / `ray_version` (`results.json`); pandas / wandb / scipy (`versions` của `QUEUE.json` và `RUN.json`) | — / — / —; — / —; — / — / — |
| So với `provenance` của tinh chỉnh (máy, torch, numpy, python): giống / khác (khai báo, không dừng; K10) | — |
| `torch_threads`; luồng client và `message-timeout` trong `transport`; W&B project / entity | —; — / —; — / — |
| `tool_sha256` / `gate_stats_sha256` (`ANALYSIS.json`); thời điểm chạy `analyse`; scipy / numpy khi phân tích | — / —; —; — / — |
| ItemPop test, danh sách v2, tái lập: NDCG@10 / HR@10 (phải = 0.2397 / 0.4444 làm tròn 4 chữ số) | — / — |
| ItemPop validation tái lập: NDCG@10 / HR@10 (phải = 0.24960448 / 0.461093) | — / — |
| Tổng thời gian tường: Flower (Σ `wall_clock_seconds`) / lean / cả hàng đợi | — / — / — |
| Số mục: (a) hợp lệ / (b) phân kỳ / (c) hủy do hạ tầng — tổng số lần thử / thay bằng lean / (d) lệch / (e) lean bị hủy / (f) cả hai bị hủy | — / — / — (—) / — / — / — / — |
| Số kiểm thử qua ở tiền kiểm trên laptop (README 14.2): bốn module / runner / `federated-v2` / `test_v2_final.py` (98) / `test_v2_final_queue.py` (121) / `test_v2_equivalence_gate.py` (20); ba ca chậm có chạy không; `bash -n` của wrapper | — / — / — / — / — / —; —; — |
| Trạng thái riêng và trạng thái chung: hành động theo mục (`private_state.action`: lưu trữ / giữ / lưu trữ hỏng), nơi lưu trữ, tổng dung lượng; `MANIFEST.sha256` của 15 mục khớp (`sha256sum -c`) | — ; — ; — ; — |
| Mục đã dừng rồi làm lại (`superseded/runs/…`: mục, chữ, dòng mục 15 ghi nguyên nhân) / cổng bị thay (`GATE_WORKSTATION/superseded/…`: cổng, lý do) | — / — |
| Lần dừng của hàng đợi không phải phân loại (README 7.7: môi trường, K10, K11, K13, K17; mã 1 / 2 / 3 / 130, ngày, lý do) | — |
| **Ai đã thấy số test nào trước khi việc phân loại hoàn tất** (người, số, kênh, thời điểm; "không ai" nếu không). Ghi cả: thông báo cuối W&B của **mọi** lần chạy (kể cả bốn lần chạy Flower của cổng thứ tư) hiển thị NDCG@10 và HR@10 **validation** ở vòng cuối của toàn bộ người dùng và của người dùng sparse — một đại diện gần của kết quả test; đã đăng ký (quyết định 7, README 7.11); ai đã đọc các thông báo đó, khi nào | — ; thông báo W&B đã được đọc bởi: — |

### 0.1. Kiểm tra tin cậy (README mục 8)

| # | Điều kiện | Quan sát | ĐẠT / HỎNG |
|---|---|---|---|
| K0 | (a) `S_ADD` không là tổ tiên của `REG` và của mọi commit đổi mục 5–9 trước mục 1; `REG` là tổ tiên của `REG_RUN`; (b) các commit đó có trên `origin/registration/v2-final-runs`, được đẩy trước `S_ADD`; (c) không rebase; (d) mục 5–9 tại `REG`, tại `REG_RUN` của mục 1 và tại HEAD khi chạy `analyse` có hash = `readme_rules_sha256` của `PLAN.json` (`plan`, hàng đợi, `analyse` đã từ chối nếu không) | — | — |
| K1 | README tinh chỉnh `ĐÃ CHẠY`; T0–T10 của `tuning_seed7/RESULT.md` đều ĐẠT; `SELECTED.json` đã commit; mọi cấu hình có điểm hợp lệ | — | — |
| K2 | `PLAN.json` dựng lại trùng từng byte; 15 mục đúng thứ tự; `hparams` / `item_aggregation` = `SELECTED.json`; `selected_sha256` đúng; `wandb-entity` đúng; lệnh Flower và lean của mọi mục = lệnh `v2_final.py` dựng (hàng đợi đã từ chối nếu không) | — | — |
| K3 | `git diff 5a91cac REG_RUN -- CODE_PATHS` rỗng; `source_sha256` của lean = `provenance.source_sha256` của tinh chỉnh | — | — |
| K4 | bốn cổng trên máy trạm `passed = true`, ≥ 5 người dùng tham gia hơn một lần, cùng máy, commit không khác `REG_RUN` ở `BOUND_PATHS`, đúng thiết lập đăng ký, `save_states` đúng từng phía (cổng thứ tư: Flower `all`), chỉ validation, cây sạch (bảng 0.2) | — | — |
| K5 | cấu hình của 30 lần chạy đúng PLAN và giao thức; `hparams` Flower = lean = dòng điểm chọn của `TUNING_TABLE.csv` (`tuning_hparams` của `PLAN.json`) | — | — |
| K6 | phân loại (a)–(f) khớp các `results.json`; ≤ 3 lần thử mỗi đường; không mục (d) nào còn mở; mỗi thay thế bằng lean có đúng ba lần Flower bị hủy, không mang dấu hiệu tất định của README mục 3 điểm 4 (cả ba đã tạo thư mục và cùng một vòng lưu cao nhất) | — | — |
| K7 | `per_user.csv` (cả hai đường): 6040 dòng, 8 cột, `user_idx` 0…6039, không thiếu, nhóm 809 / 2322 / 2909; `summary` = tính lại | — | — |
| K8 | `bundle_contract` của mọi `results.json` và `.meta.json` đúng | — | — |
| K9 | 604 client × 100 vòng; sha256 chọn client = giá trị đăng ký của seed; `never_sampled_users = []`; 100 loss hữu hạn; 20 dòng `in_loop` | — | — |
| K10 | một máy; một bộ thư viện (kể cả pandas, wandb, scipy của `versions`); một `flwr_version` / `ray_version`; một luồng; `message-timeout` = 1800; so với tinh chỉnh được ghi | — | — |
| K11 | `git_dirty` = false mọi lần chạy; `git_commit` = `REG_RUN` của mục hoặc không khác ở `BOUND_PATHS` (danh sách v1.2); một `source_sha256` mỗi phương pháp mỗi đường (`run_environment` của từng lần thử) | — | — |
| K12 | 15 `CROSSCHECK.json` có `identical = true` (trừ mục thay bằng lean); không `crosscheck_error`; `compare` chạy lại trên laptop từ các tệp đã commit cho cùng kết quả | — | — |
| K13 | dung lượng trống (GB = 10⁹ byte) trước mỗi mục và mỗi lần thử ≥ ngưỡng; 6040 tệp trạng thái riêng mỗi mục hợp lệ (`private_state.complete`); `MANIFEST.sha256` được kiểm trước khi thay bản gốc bằng liên kết; mọi lần hết thời gian được ghi, không tiến trình mồ côi (`leftover_processes` rỗng) | — | — |
| K14 | ItemPop test và validation tái lập đúng (bảng 0) | — | — |
| K15 | 15 mục có phân loại, đúng thứ tự; một `results.json` mỗi thư mục lần chạy; `results.json`, `per_user.csv`, `.meta.json`, `CROSSCHECK.json` ở đường dẫn cuối không bao giờ bị sửa sau khi thêm (bản cũ của mục làm lại nằm dưới `superseded/`); `RUNS_SHA256.txt` khớp | — | — |
| K16 | `v2_final.py` và `gate_stats.py` commit trước mục 1; `tool_sha256` = `tool_sha256_running`, `gate_stats_sha256` = `gate_stats_sha256_running`; mọi thay đổi mục 5–8 hoặc công cụ sau mục 1 được ghi, kết quả theo bản gốc báo cáo trước | — | — |
| K17 | trước khi phân loại xong, các commit của hàng đợi chỉ chứa `RUN.json`, `CROSSCHECK.json`, `QUEUE.json`, tệp cổng (và các lần chuyển sang `superseded/`); các tệp chứa số test (kể cả `lean.aborted.*`, `superseded/runs/`) trong một commit sau đó (`test_files_added_in` của `ANALYSIS.json` có đúng một commit); không khóa "test" trong `RUN.json` / `CROSSCHECK.json`; không nhật ký nào được git theo dõi; `analyse` chạy sau commit đó; dòng "ai đã thấy số test nào" được điền | — | — |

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
| `final_keys` (lưu trạng thái mỗi vòng, W&B bật) | baseline | — | — | — | — | — / — |
| `final_keys` | personalized | — | — | — | — | — / — |
| `final_keys` | pfedrec | — | — | — | — | — / — |
| `final_keys` | adaptive | — | — | — | — | — / — |

### 0.3. Mười lăm mục

| # | Cấu hình | Seed | `REG_RUN` | `run_id` Flower (lần thử thành công) | số lần thử Flower / lean | `status` Flower / lean | phân loại (a–f) | thay bằng lean | `CROSSCHECK.identical` | thời gian tường Flower / lean (s) | `never_sampled_users` | sha256 chọn client khớp | trống trước (GB) | trạng thái riêng: hành động |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `baseline` | 42 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 2 | `personalized` | 42 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 3 | `pfedrec` | 42 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 4 | `adaptive_sum` | 42 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 5 | `adaptive_module` | 42 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 6 | `baseline` | 43 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 7 | `personalized` | 43 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 8 | `pfedrec` | 43 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 9 | `adaptive_sum` | 43 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 10 | `adaptive_module` | 43 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 11 | `baseline` | 44 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 12 | `personalized` | 44 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 13 | `pfedrec` | 44 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 14 | `adaptive_sum` | 44 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |
| 15 | `adaptive_module` | 44 | — | — | — / — | — / — | — | — | — | — / — | — | — | — | — |

Mục phân kỳ (b): cấu hình, seed, `failed_round`, `failure` — —.

### 0.4. Lần chạy bị hủy hoặc chạy lại (ghi cả khi không có ô nào được tạo ra)

| Ngày giờ | Mục (#, cấu hình, seed) | Đường (Flower / lean) | Lần thử | Dòng báo lỗi / lý do | `interrupted` / `timed_out` | Flower: thư mục đã tạo / vòng lưu cao nhất | Nhóm tiến trình đã giết, không mồ côi | Xử lý (chạy lại sau 30 phút / phân loại / thay bằng lean / (d) vì cùng vòng) | Có đổi gì ở mã, PLAN hay wrapper không |
|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — / — | — / — | — | — | — |

### 0.5. Chiến dịch bị dừng (chỉ điền nếu dừng sau khi mục 1 đã bắt đầu; README mục 7.7)

| Ngày | Lý do | Mục đã phân loại | Báo cáo theo seed, mô tả, không phán định (tệp) | Đã gửi GVHD (ngày) |
|---|---|---|---|---|
| — | — | — | — | — |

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

## 2. Bảng chính — mục test, trung bình ± độ lệch chuẩn qua ba seed (chỉ khi GVHD đồng ý; nguồn: `MAIN_TABLE.csv`, `target = test`)

*Giao thức v2: 6040 client (1 người dùng = 1 client), 604 client mỗi vòng, 100 vòng; mọi người dùng được chấm ở vòng cuối với
trạng thái riêng họ giữ lúc đó; mỗi người dùng một danh sách cố định gồm mục test và 99 mục âm, chung cho mọi phương pháp và seed;
trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44); siêu tham số chọn trên mục validation với seed 7 từ một lưới đã đăng ký.*

| Cấu hình | NDCG@10 toàn bộ | sparse (809) | medium (2322) | dense (2909) | HR@10 toàn bộ | MRR toàn bộ | seed hợp lệ / nhãn |
|---|---|---|---|---|---|---|---|
| Baseline | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| Personalized | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| PFedRec | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| Adaptive (khởi tạo fusion đã sửa) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| Adaptive (như bản đã trích dẫn; mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — / — |
| ItemPop (mốc, không seed) | — | — | — | — | — | — | không áp dụng |

### 2.1. HR@10 và MRR theo nhóm (phụ lục, chỉ khi GVHD đồng ý)

| Cấu hình | HR@10 sparse | HR@10 medium | HR@10 dense | MRR sparse | MRR medium | MRR dense |
|---|---|---|---|---|---|---|
| Baseline | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| Personalized | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| PFedRec | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| Adaptive (khởi tạo fusion đã sửa) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| Adaptive (như bản đã trích dẫn; mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — |
| ItemPop | — | — | — | — | — | — |

## 3. Theo seed — mục test (phụ lục, chỉ khi GVHD đồng ý; nguồn: `MAIN_TABLE.csv`, cột `value_seed*`)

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

Hiệu = A − X trên s(m, u) (trung bình ba seed). SE_ng = sd(d)/√n; s_D = độ lệch chuẩn (ddof 1) của D_42, D_43, D_44. **[L, U] =
khoảng ràng buộc** d̄ ± 1.96·√(SE_ng² + s_D²/3). [bootstrap] = khoảng phân vị 95% chỉ theo người dùng (10 000 lần, seed 42; mô tả).
p⁺ / p⁻ = Wilcoxon một phía A > X / A < X (`zero_method="wilcox"`, xấp xỉ chuẩn); Holm trên 6 cho từng chiều (chỉ các dòng ràng
buộc). Pratt = p⁺ theo Pratt (đọc thứ hai). t = t ghép cặp trên ba D (2 bậc tự do; **ba seed không đủ để mang một kiểm định; t chỉ
để mô tả**). Điều kiện không thỏa: (i), (ii), (iii) theo chiều của d̄. ±0.01: khoảng ràng buộc nằm trong (−0.01, 0.01), hoặc |d̄| <
0.01 với một phán định có hướng (chỉ đổi câu chữ).

| X | nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ | Holm p⁻ | Pratt | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | ±0.01 | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `baseline` | sparse | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `personalized` | toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `personalized` | sparse | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `pfedrec` | toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `pfedrec` | sparse | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — | — | — | — / — / — | — (—) | — | — | — |
| `baseline` | medium | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |
| `baseline` | dense | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |
| `personalized` | medium | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |
| `personalized` | dense | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |
| `pfedrec` | medium | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |
| `pfedrec` | dense | không (mô tả) | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng | không áp dụng | — | — / — / — | — (—) | không áp dụng | — | không áp dụng |

Kích thước họ Holm dùng (phải = 6 cho mỗi chiều): — / —. So sánh không hợp lệ (README mục 7.7, p = 1.0): —.

## 5. H1 toàn thể (README mục 7.2)

| Hạng mục | Giá trị |
|---|---|
| `adaptive_sum` có seed phân kỳ? (seed, vòng) | — |
| Số so sánh: được ủng hộ / bị bác bỏ / không kết luận / không hợp lệ | — / — / — / — |
| **Phán định H1 toàn thể** (không được ủng hộ — Adaptive phân kỳ / bị bác bỏ / được ủng hộ / không phân định) | — |
| Cờ của tinh chỉnh liên quan (cấu hình, cờ) | — |
| Kịch bản F8 theo d̄_toàn bộ(`adaptive_sum`, `personalized`) (A: \|d̄\| ≤ 0.005; B: d̄ < −0.005; C: d̄ > 0.005) | — |
| ItemPop trên 809 người dùng sparse (cho câu sàn sparse) | — |

**Câu báo cáo (chỉ khi GVHD đồng ý).** "Ở cấu hình đã chọn" = "ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký,
trên MovieLens 1M". Đánh dấu đúng một câu H1 chính; thêm các câu phụ khi áp dụng; điền {…} từ bảng 4 và 8.
- [ ] H1 được ủng hộ: "Ở cấu hình đã chọn, trên ba seed này, Adaptive (khởi tạo fusion đã sửa) có NDCG@10 trên mục test cao hơn
  Baseline ({d̄} [{L}, {U}] trên toàn bộ; {d̄} [{L}, {U}] trên sparse), Personalized ({d̄} [{L}, {U}]; {d̄} [{L}, {U}]) và PFedRec
  ({d̄} [{L}, {U}]; {d̄} [{L}, {U}]), trên toàn bộ 6040 người dùng và trên 809 người dùng sparse (18–28 mục huấn luyện; không phải
  người dùng khởi đầu lạnh); điểm theo người dùng trung bình ba seed; Wilcoxon một phía, Holm trên sáu so sánh, p < 0.05; khoảng 95%
  gồm biến thiên giữa các seed nằm trên 0; hiệu dương ở cả ba seed."
- [ ] H1 bị bác bỏ: "H1 bị bác bỏ ở cấu hình đã chọn: Adaptive (khởi tạo fusion đã sửa) thấp hơn {X} trên {nhóm} (hiệu {d̄} [{L},
  {U}], p sau Holm {p̃⁻}, âm ở cả ba seed)." — một câu cho mỗi so sánh bị bác bỏ: —
- [ ] H1 không phân định: "H1 không được ủng hộ ở cấu hình đã chọn." — và cho mỗi so sánh "không kết luận", đúng một câu theo điều
  kiện không thỏa:
  - [ ] (ii) không thỏa: "Dữ liệu không phân biệt được Adaptive với {X} trên {nhóm} (hiệu {d̄} [{L}, {U}])." — —
  - [ ] chỉ (i) không thỏa: "Adaptive {cao hơn / thấp hơn} {X} trên {nhóm} theo khoảng ({d̄} [{L}, {U}]) và ở cả ba seed, nhưng p
    sau Holm theo chiều đó là {p̃⁺ / p̃⁻} (≥ 0.05): không kết luận." (chiều = chiều của d̄) — —
  - [ ] chỉ (iii) không thỏa: "Khoảng của hiệu giữa Adaptive và {X} trên {nhóm} nằm {trên / dưới} 0 ({d̄} [{L}, {U}]), nhưng hiệu
    ngược dấu ở seed {S} (D = {D_S}): không kết luận." — —
  - [ ] (i) và (iii) cùng không thỏa: ghép hai câu trên. — —
  - [ ] (luôn có khi có câu "không kết luận") độ nhạy: "Với ba seed, quy tắc này chỉ ủng hộ được một hiệu trên người dùng sparse cỡ
    0.03 NDCG@10 trở lên; 'không kết luận' không phải bằng chứng là không có hiệu."
- [ ] Adaptive phân kỳ: "H1 không được ủng hộ: ở cấu hình đã chọn, Adaptive (khởi tạo fusion đã sửa) phân kỳ ở seed {S}."
- [ ] (phụ) So sánh không hợp lệ vì đối thủ: "So sánh với {X} không phán định được vì {X} phân kỳ ở seed {S}." — —
- [ ] (luôn có, cạnh mọi phán định sparse) "Trên 809 người dùng sparse, ItemPop đạt {ip_sparse}; Adaptive {ở trên / thấp hơn / không
  kết luận so với} mốc này (hiệu {d̄} [{L}, {U}])."
- [ ] (phụ) Biên diễn đạt: "(hiệu nhỏ hơn 0.01 NDCG@10)" / "nếu có khác biệt thì nhỏ hơn 0.01 NDCG@10" cho: —
- [ ] (phụ) Cờ: "Siêu tham số của {X} nằm ở {biên dưới / biên trên} của dải tốc độ học đã thử (hoặc ở K = 16, hoặc ở lr_eta = 20);
  tối ưu có thể nằm ngoài dải." — —
- [ ] (luôn có) Phạm vi: "Phép thử theo người dùng đo biến thiên giữa người dùng với ba seed và cách lấy mẫu client này; biến thiên
  giữa các lần huấn luyện chỉ được mô tả bằng khoảng có tính ba seed và dấu theo seed; không câu nào nói về tập dữ liệu, siêu tham
  số hay kiến trúc khác."
- [ ] (luôn có, mô tả) "Với khởi tạo fusion của module như bản đã trích dẫn, NDCG@10 trên mục test là {S̄} ± {SD} (hiệu với biến
  thể chính {d̄} [{L}, {U}]); đây là mô tả, không phải kiểm định."

## 6. H2: `personalized` − `baseline` (nguồn: `COMPARISONS.csv`, `family` ∈ {H2, H2_group})

| nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ / p⁻ (nhóm, trên 3) | Pratt | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | không áp dụng (họ một phần tử) | — | — / — / — | — (—) | — | — |
| sparse | báo cáo | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — | — |
| medium | báo cáo | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — | — |
| dense | báo cáo | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — | — / — | — | — / — / — | — (—) | — | — |

Câu báo cáo (chỉ khi GVHD đồng ý; đánh dấu đúng một, luôn kèm câu hệ quả):
- [ ] "Personalized cao hơn Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁺})."
- [ ] "Personalized thấp hơn Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁻})."
- [ ] "Personalized không kết luận được so với Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}]; điều kiện không thỏa: {…})."
- [ ] "So sánh không phán định được vì {cấu hình} phân kỳ ở seed {S}."
- [ ] (luôn có) Hệ quả: "Bảng người dùng của Baseline được gộp trung bình trên mọi client của vòng, nên Baseline gần như không có phần
  riêng cho người dùng: H2 so sánh một vector người dùng riêng với một mô hình gần như không cá nhân hóa, không phải với một vector
  chung đã học."
- [ ] (phụ) Biên diễn đạt 0.01: —

## 7. Nơi đặt: `pfedrec` so với hai phương pháp họ BPR (nguồn: `COMPARISONS.csv`, `family` ∈ {placement, placement_group})

| So sánh | nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía | Holm (trên 2) | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | phán định (PFedRec cao hơn / thấp hơn / không kết luận) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pfedrec` − `personalized` | toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — (—) | — | — |
| `pfedrec` − `baseline` | toàn bộ | có | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — (—) | — | — |
| `pfedrec` − `personalized` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | — | — | không áp dụng | không áp dụng |
| `pfedrec` − `baseline` | sparse / medium / dense | mô tả | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — | không áp dụng | — | — | không áp dụng | không áp dụng |

Câu báo cáo (chỉ khi GVHD đồng ý; một câu cho mỗi so sánh ràng buộc):
- [ ] "Ở cấu hình mặc định của từng phương pháp (kiến trúc, hàm mất mát, số mẫu âm, chiều nhúng và bộ tối ưu khác nhau; chỉ ba trục
  được tinh chỉnh), PFedRec {cao hơn / thấp hơn / không kết luận so với} Personalized trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p
  sau Holm {p̃}{; điều kiện không thỏa: …}); hiệu này không quy được cho riêng vị trí đặt phần riêng."
- [ ] Câu tương tự với Baseline.
- [ ] (phụ) Biên diễn đạt 0.01: —

## 8. Sàn: mỗi cấu hình so với ItemPop trên mục test (nguồn: `COMPARISONS.csv`, `family` ∈ {floor_all, floor_sparse, floor_group})

| Cấu hình | họ | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía | Holm (trên 5, trong họ) | D_42 / D_43 / D_44 | điều kiện không thỏa | phán định (trên / thấp hơn / không kết luận) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `personalized` | toàn bộ | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `pfedrec` | toàn bộ | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `adaptive_sum` | toàn bộ | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `adaptive_module` | toàn bộ | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `baseline` | sparse | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `personalized` | sparse | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `pfedrec` | sparse | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `adaptive_sum` | sparse | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| `adaptive_module` | sparse | — | — | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — | — / — / — | — | — |
| năm cấu hình | medium / dense (mô tả) | — | d̄ theo cấu hình: — | — | — | — | — | — | — | — | — | không áp dụng | — | không áp dụng | không áp dụng |

Câu báo cáo (chỉ khi GVHD đồng ý; một câu cho mỗi cấu hình và họ; có số trong mọi câu):
- [ ] "{X} thấp hơn mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}], p sau Holm {p̃}, âm ở cả ba seed)." — —
- [ ] "{X} không kết luận được so với ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}]; điều kiện không thỏa: {…}, ví
  dụ {X} dưới ItemPop ở seed {S})." — —
- [ ] "{X} trên mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}])." — —
- [ ] (phụ) Biên diễn đạt 0.01: —

## 9. Mô tả (không bao giờ là đại lượng quyết định)

### 9.1. `adaptive_sum` − `adaptive_module` (nguồn: `COMPARISONS.csv`, `family` = descriptive)

| nhóm | n | d̄ NDCG | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía (không hiệu chỉnh) | D_42 / D_43 / D_44 | t (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| toàn bộ | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| sparse | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| medium | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |
| dense | — | — | [—, —] | [—, —] | — [—, —] | — [—, —] | — | — | — / — / — | — (—) |

### 9.2. Số validation của cùng các lần chạy (nguồn: `MAIN_TABLE.csv`, `target = valid`; mang độ khớp của việc chọn, README mục 7.10)

| Cấu hình | NDCG@10 toàn bộ | sparse | medium | dense | HR@10 toàn bộ | MRR toàn bộ | validation − test, NDCG@10 toàn bộ (F4) |
|---|---|---|---|---|---|---|---|
| `baseline` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `personalized` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `pfedrec` | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `adaptive_sum` (chính) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| `adaptive_module` (mô tả) | — ± — | — ± — | — ± — | — ± — | — ± — | — ± — | — |
| ItemPop | — | — | — | — | — | — | — |

### 9.3. Đường học (nguồn: `LEARNING_CURVES.csv`; chỉ validation, các client của vòng; trung bình ba seed)

NDCG@10 validation của các client của vòng / của ItemPop trên đúng các client đó:

| Cấu hình | vòng 5 | vòng 25 | vòng 50 | vòng 75 | vòng 100 | loss huấn luyện vòng 1 / vòng 100 |
|---|---|---|---|---|---|---|
| `baseline` | — / — | — / — | — / — | — / — | — / — | — / — |
| `personalized` | — / — | — / — | — / — | — / — | — / — | — / — |
| `pfedrec` | — / — | — / — | — / — | — / — | — / — | — / — |
| `adaptive_sum` (chính) | — / — | — / — | — / — | — / — | — / — | — / — |
| `adaptive_module` (mô tả) | — / — | — / — | — / — | — / — | — / — | — / — |

Hình đường học (tệp, nếu vẽ): —.

## 10. Số cũ cạnh số mới (chỉ khi GVHD đồng ý; README mục 7.9)

- [ ] Có số cũ đứng cạnh số mới ở: —. Khi đó nêu cả hai danh sách:
  - giao thức (năm): danh sách cố định so với rút lại mỗi vòng; quy tắc xếp hạng khi điểm bằng nhau; mỗi người dùng ít hơn một tương
    tác huấn luyện; vòng cuối so với vòng tốt nhất; mẫu âm huấn luyện sạch so với rò rỉ;
  - huấn luyện (bảy): weight decay ở mức bộ tối ưu dựng lại mỗi lượt → không có; proximal 0.01 → 0; epoch hiệu chuẩn cuối → bỏ;
    vector người dùng ban đầu của Personalized lớn hơn khoảng mười lần → khởi tạo chung; siêu tham số đã trích dẫn → K, lr, quy tắc
    gộp đã tinh chỉnh; chính sách trọng số client không module nào áp → áp theo từng phương pháp; một lần chạy không seed → ba lần
    chạy có seed; với Adaptive, phạt `n < 20` cho 177 thay vì 86 người dùng;
  - câu cố định: "Khác biệt giữa số cũ và số mới không thể quy cho riêng một yếu tố nào trong các yếu tố trên."

## 11. Đối chiếu dự đoán (README mục 9)

| # | Đại lượng quyết định | Giá trị | Ngưỡng / quy tắc | Phán định (Đúng / Sai / Không phân biệt) | Ghi chú (SE khi có; cấu hình thiếu seed) |
|---|---|---|---|---|---|
| F1 | d̄_toàn bộ(`personalized`, `baseline`) | — | > 0.02 (Đúng > 0.021; Sai < 0.019) | — | — |
| F2 | d̄_toàn bộ(m, ItemPop) cho `personalized` / `pfedrec` / `adaptive_sum` | — / — / — | mỗi cái > 0 với biên 0.001; 3/3 | — | — |
| F3 | \|S̄_toàn bộ(`baseline`) − IP_T\| | — | ≤ 0.03 (Đúng ≤ 0.029; Sai > 0.031) | — | — |
| F4 | V̄ − S̄ (toàn bộ) cho năm cấu hình | — / — / — / — / — | mỗi cái > 0 với biên 0.001; 5/5 | — | — |
| F5 | S̄(`adaptive_sum`) − S̄(`adaptive_module`), toàn bộ | — | > −0.003 (Đúng > −0.002; Sai < −0.004) | — | — |
| F6 | độ lệch chuẩn qua seed, NDCG@10 toàn bộ, năm cấu hình | — / — / — / — / — | mỗi cái < 0.01 (Đúng: cả năm < 0.009; Sai: một > 0.011) | — | rủi ro nhiễu (README mục 9): — |
| F7 | S̄_sparse − S̄_dense cho năm cấu hình | — / — / — / — / — | mỗi cái > 0 với biên 0.001; 5/5 | — | — |
| F8 | phán định H1 toàn thể (bảng 5) | — | ≠ "được ủng hộ" | — | kịch bản: — |
| F9 | phán định so sánh `adaptive_sum` − `baseline`, toàn bộ | — | "được ủng hộ" | — | — |
| F10 | Δ = d̄_sparse(`adaptive_sum`, `personalized`) − d̄_dense(`adaptive_sum`, `personalized`); SE_Δ; s_Δ | — ; — ; — | Đúng nếu Δ > 2·SE_Δ; Sai nếu Δ < −2·SE_Δ | — | — |

## 12. Báo cáo cho GVHD (quyết định 8 của tác giả, README mục 13.3)

| Hạng mục | Giá trị |
|---|---|
| Ngày báo cáo gửi cô | — |
| Các phán định có trong báo cáo (H1 từng so sánh và toàn thể, H2, "Nơi đặt", sàn), kể cả phán định âm | — |
| Có phán định nào không được gửi? (phải: không) | — |

## 13. Sai lệch so với đăng ký (ghi trước khi trích bất kỳ ô nào; phán định theo quy tắc đã đăng ký luôn được báo cáo trước)

| # | Mục của README | Đã đăng ký | Đã xảy ra | Lý do | Viết trước / sau khi bảng tinh chỉnh có trên remote | Ảnh hưởng tới ô nào |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |
