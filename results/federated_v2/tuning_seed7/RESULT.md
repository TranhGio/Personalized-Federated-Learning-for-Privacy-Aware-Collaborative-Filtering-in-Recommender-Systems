# Kết quả tinh chỉnh trên mục validation — giao thức v2, seed 7

**Trạng thái: MẪU, CHƯA CHẠY.** Điền theo `README.md` phiên bản — (commit đăng ký —); mẫu tạo cùng README phiên bản 1.0 (sau
phản biện), 15/12/2026. Không thêm chỉ số, ô hay tiêu chí sau khi xem số liệu; ô nào không có trong mẫu thì không báo cáo.
Nguồn số: `runs/TUNING_TABLE.csv`, `runs/SELECTED.json` (và `runs/SELECTED_stage1.json`, `runs/TUNING_TABLE_stage1.csv`,
`runs/GRID_EXT.json` nếu quy tắc biên kích hoạt), `runs/VALID_RANKS.csv.gz`, `runs/RECHECK_*.json`, `runs/RUNS_SHA256.txt`,
nhật ký của wrapper và của từng điểm. Mọi số là số trên **mục validation**; không có số nào của mục test. Tài liệu nội bộ cho
đến khi GVHD đồng ý với chiến dịch (README, đầu tệp).

Phương án máy đã dùng (README mục 14.3):
- [ ] A — máy trạm, chỉ CPU: `scripts/remote/start_run.sh .bug-investigation/run_v2_tuning_seed7.sh v2tune`
- [ ] B — laptop: `TUNE_ADAPTIVE_WORKERS=2 TUNE_OTHER_WORKERS=1 TUNE_NO_COMMIT=1 bash .bug-investigation/run_v2_tuning_seed7.sh`

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Ngày giờ bắt đầu / kết thúc (theo nhật ký wrapper) | — / — |
| Máy (`provenance.hostname`, một giá trị) | — |
| Lõi, bộ nhớ khả dụng, số worker Adaptive + khác (dòng in ở bước 0 của wrapper) | — |
| Commit đăng ký (`git log -1 -- results/federated_v2/tuning_seed7/GRID.json`) | — |
| `provenance.git_commit` / `provenance.git_dirty` / `provenance.head_at_table` | — / — / — |
| `provenance.tool_sha256` / sha256 của `git show <commit đăng ký>:scripts/thesis/v2_tuning.py` | — / — |
| README dùng (phiên bản) | — |
| sha256 `GRID.json` (phải = `c7a04454dbc3782de418bb04898865b6444496fae27169ef799f2fe7caf53602`) | — |
| sha256 `GRID_EXT.json` (nếu có) | — |
| `provenance.bundle_contract` (phải = [`84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`]) | — |
| `provenance.source_sha256` theo phương pháp | baseline — / personalized — / pfedrec — / adaptive — |
| `provenance.torch_version` / `numpy_version` / `python_version`; `torch_threads` | — / — / —; — |
| Phiên bản pandas (dòng in ở bước 0) | — |
| `provenance.clients_per_round` / `rounds_recorded` / `never_sampled_max` / số giá trị `selection_sha256` | — / — / — / — |
| ItemPop validation trong `SELECTED.json` (phải = 0.24960448; HR@10 0.46109) | — |
| Thời gian tường toàn bộ (nhật ký) / tổng giờ CPU (Σ `wall_clock_seconds`) | — / — |
| Số điểm đã chạy: đăng ký / mở rộng thấp / mở rộng cao | — / — / — |
| Số điểm `invalid_nonfinite` (trong đó dừng trước vòng 100 = `provenance.diverged_points`; liệt kê điểm và `failed_round`) | — (—): — |
| Commit chứa các tệp kết quả | — |

### 0.1. Kiểm tra tin cậy (README mục 8)

| # | Điều kiện | Quan sát | ĐẠT / HỎNG |
|---|---|---|---|
| T0 | `test_v2_method.py` của 4 module, `test_v2_server.py`, `test_v2_tuning.py` (31 kiểm thử lúc đăng ký) qua tại commit đăng ký (laptop); số kiểm thử qua | — | — |
| T1 | mọi điểm có `status` ∈ {ok, invalid_nonfinite}, không thiếu, không hỏng (điểm phân kỳ tính là có mặt) | — | — |
| T2 | `targets == "valid"` mọi điểm; không cột `test_*` | — | — |
| T3 | seed, vòng, C, phương pháp, quy tắc gộp, siêu tham số = lưới; `hp_*` cố định = README 2.3; `eval_every` = 5; `device` = cpu | — | — |
| T4 | một `bundle_contract`, = giá trị ghim | — | — |
| T5 | một máy; `torch_threads` = 1; một bộ thư viện | — | — |
| T6 | một `source_sha256` mỗi phương pháp; `git_commit` = commit đăng ký hoặc không khác ở đường dẫn được kiểm; `git_dirty` = false mọi dòng; `tool_sha256` khớp | — | — |
| T7 | 604 client mỗi vòng; điểm chạy đủ: 100 vòng, điểm phân kỳ: đúng `failed_round` vòng; `selection_is_prefix` true mọi dòng; một `selection_sha256` và `never_sampled_max` = 0 (trên các điểm chạy đủ) | — | — |
| T8 | bốn `RECHECK_*.json` đều có ba phép so sánh true (bảng 0.2) | — | — |
| T9 | sha256 `GRID.json` đúng; `grid_sha256` của `SELECTED(_stage1).json` đúng; `GRID_EXT.json` dựng lại trùng từng byte (nếu có) | — | — |
| T10 | số điểm hợp lệ / không hợp lệ mỗi cấu hình (bảng 1); không cấu hình nào 0 điểm hợp lệ | — | — |

### 0.2. Chạy lại kiểm tra tất định (T8)

| Điểm | `second_run` | `per_user_csv_identical` | `final_global_sha256_equal` | `final_server_state_sha256_equal` | môi trường hai lần giống nhau | thời gian lần 1 / lần 2 (s) |
|---|---|---|---|---|---|---|
| `personalized/k1_lr0.005_mean` | — | — | — | — | — | — / — |
| `baseline/k1_lr0.005_mean` | — | — | — | — | — | — / — |
| `pfedrec/k1_lr0.1_eta80` | — | — | — | — | — | — / — |
| `adaptive_sum/k1_lr0.005_mean` | — | — | — | — | — | — / — |

### 0.3. Lần chạy bị hủy hoặc chạy lại (ghi cả khi không có ô nào được tạo ra)

| Ngày giờ | Bước của wrapper | Dòng báo lỗi / lý do | Điểm chạy lại (số dòng `[tuning] started` trong nhật ký điểm) | Có đổi gì ở mã, lưới hay wrapper không |
|---|---|---|---|---|
| — | — | — | — | — |

## 1. Lựa chọn theo cấu hình (nguồn: `SELECTED.json` bản cuối và `TUNING_TABLE.csv`)

*Mô phỏng học liên kết trong một tiến trình, cùng mã huấn luyện và gộp như bản Flower; một seed (7); chỉ mục validation; SE
theo người dùng (không gồm biến thiên do seed, khởi tạo hay lấy mẫu client); dùng để chọn siêu tham số, không phải kết quả so
sánh phương pháp.*

| Cấu hình | Điểm chọn | K | lr | gộp / lr_eta | vị trí trên trục lr / K / lr_eta (thấp nhất / bên trong / cao nhất) | V* (NDCG@10) ± SE | HR@10 | sparse ± SE | medium ± SE | dense ± SE | hiệu ghép cặp với ItemPop ± SE | vượt ItemPop (`above_itempop`) | không phân biệt với ItemPop (\|mean\| < 2 × se) | điểm thứ hai | hiệu với điểm thứ hai ± SE | hợp lệ / không hợp lệ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | — | — | — | — | — / — / không áp dụng | — ± — | — | — ± — | — ± — | — ± — | — ± — | — | — | — | — ± — | — / — |
| `personalized` | — | — | — | — | — / — / không áp dụng | — ± — | — | — ± — | — ± — | — ± — | — ± — | — | — | — | — ± — | — / — |
| `pfedrec` | — | — | — | — | — / — / — | — ± — | — | — ± — | — ± — | — ± — | — ± — | — | — | — | — ± — | — / — |
| `adaptive_sum` (chính) | — | — | — | — | — / — / không áp dụng | — ± — | — | — ± — | — ± — | — ± — | — ± — | — | — | — | — ± — | — / — |
| `adaptive_module` (như đã trích dẫn; mô tả) | — | — | — | — | — / — / không áp dụng | — ± — | — | — ± — | — ± — | — ± — | — ± — | — | — | — | — ± — | — / — |
| ItemPop (mốc, README 2.4) | — | — | — | — | — | 0.2496 ± 0.0041 | 0.4611 | 0.3009 ± — | 0.2722 ± — | 0.2173 ± — | 0 | — | — | — | — | — |

Với PFedRec, tốc độ học bảng phim của điểm chọn = lr × 3706 × lr_eta = —.

## 2. Toàn bộ lưới (nguồn: `TUNING_TABLE.csv`)

Cột: trạng thái (`status`), vòng dừng (`failed_round`, chỉ với điểm phân kỳ), V = `valid_ndcg10`, SE = `valid_ndcg10_se`,
HR@10 = `valid_hr10`, ba nhóm = `valid_ndcg10_{sparse,medium,dense}`, > IP = `above_itempop`, phút = `wall_clock_seconds` / 60,
loss cuối = `final_train_loss`. Dòng "mở rộng" chỉ điền nếu quy tắc biên kích hoạt phía đó; ngược lại ghi "không chạy".

### baseline

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |

### personalized

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |

### pfedrec

| Điểm | K | lr | lr_eta | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.025_eta80` | 1 | 0.025 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.025_eta20` | 1 | 0.025 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.1_eta80` (bài báo) | 1 | 0.1 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.1_eta20` | 1 | 0.1 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.4_eta80` | 1 | 0.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.4_eta20` | 1 | 0.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.6_eta80` | 1 | 1.6 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.6_eta20` | 1 | 1.6 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.025_eta80` | 4 | 0.025 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.025_eta20` | 4 | 0.025 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.1_eta80` | 4 | 0.1 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.1_eta20` | 4 | 0.1 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.4_eta80` | 4 | 0.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.4_eta20` | 4 | 0.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.6_eta80` | 4 | 1.6 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.6_eta20` | 4 | 1.6 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.025_eta80` | 16 | 0.025 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.025_eta20` | 16 | 0.025 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.1_eta80` | 16 | 0.1 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.1_eta20` | 16 | 0.1 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.4_eta80` | 16 | 0.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.4_eta20` | 16 | 0.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.6_eta80` | 16 | 1.6 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.6_eta20` | 16 | 1.6 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00625_eta80` (mở rộng thấp) | 1 | 0.00625 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00625_eta20` (mở rộng thấp) | 1 | 0.00625 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00625_eta80` (mở rộng thấp) | 4 | 0.00625 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00625_eta20` (mở rộng thấp) | 4 | 0.00625 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00625_eta80` (mở rộng thấp) | 16 | 0.00625 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00625_eta20` (mở rộng thấp) | 16 | 0.00625 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr6.4_eta80` (mở rộng cao) | 1 | 6.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr6.4_eta20` (mở rộng cao) | 1 | 6.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr6.4_eta80` (mở rộng cao) | 4 | 6.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr6.4_eta20` (mở rộng cao) | 4 | 6.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr6.4_eta80` (mở rộng cao) | 16 | 6.4 | 80 | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr6.4_eta20` (mở rộng cao) | 16 | 6.4 | 20 | — | — | — | — | — | — | — | — | — | — | — |

### adaptive_sum (biến thể chính, `fusion_init = sum`)

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |

### adaptive_module (như bản đã trích dẫn, `fusion_init = module`)

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | — | — | — | — | — | — | — | — | — | — | — |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | — | — | — | — | — | — | — | — | — | — | — |

## 3. Quy tắc biên (README mục 7.2)

Phía kích hoạt sau giai đoạn 1 (`SELECTED_stage1.json` → `selection_on_edge`, hoặc `SELECTED.json` nếu không mở rộng): thấp — /
cao —. `extension_sides` của bảng cuối: —. Số điểm đã thêm: — (mỗi cấu hình —). sha256 `GRID_EXT.json`: —.

| Cấu hình | Điểm chọn giai đoạn 1 | biên lr giai đoạn 1 (thấp nhất / bên trong / cao nhất) | Điểm chọn cuối | biên lr cuối | vị trí K cuối | vị trí lr_eta cuối | lựa chọn có đổi không |
|---|---|---|---|---|---|---|---|
| `baseline` | — | — | — | — | — | không áp dụng | — |
| `personalized` | — | — | — | — | — | không áp dụng | — |
| `pfedrec` | — | — | — | — | — | — | — |
| `adaptive_sum` | — | — | — | — | — | không áp dụng | — |
| `adaptive_module` | — | — | — | — | — | không áp dụng | — |

## 4. Đối chiếu dự đoán (README mục 9)

Quy tắc phán định: Đúng / Sai với biên 0.001 (quy ước, không phải ngưỡng nhiễu); "Không phân biệt" khi đại lượng quyết định nằm
trong ±0.001 quanh ngưỡng hoặc một điểm quyết định là `invalid_nonfinite` (trừ khi dự đoán nêu cách khác). Không viết lại dự
đoán. Cột cuối: SE ghép cặp của cặp quyết định (tính từ `VALID_RANKS.csv.gz`) khi có.

| # | Dự đoán | Quan sát | Đúng / Sai / Không phân biệt | SE ghép cặp |
|---|---|---|---|---|
| D1 | V(c, `k1_lr0.005_mean`) < IP cho `baseline`, `adaptive_sum`, `adaptive_module` (bảng 4.1) | — | — | — |
| D2 | d(c, lr) > +0.001 ở ≥ 7/8 so sánh, không so sánh nào < −0.001 (bảng 4.2) | số thỏa —/8; số ngược —/8; không xác định —/8 | — | bảng 4.2 |
| D3 | Personalized so với Baseline trên bảng tinh chỉnh (không phải kiểm định H2): V*(`personalized`) − V*(`baseline`) > 0.02 | — | — | — |
| D4a | V*(`adaptive_sum`) − V*(`adaptive_module`) ≥ −0.003 | — | — | — |
| D4b | Δ̄_thấp (6 điểm lr = 0.005) > +0.003 (bảng 4.3) | — (số cặp hợp lệ —) | — | — |
| D4 (kịch bản) | "artefact mạnh" (> 0.003) / "artefact yếu" (\|hiệu\| ≤ 0.003) / "ngược" (< −0.003); cơ chế khi Δ̄_thấp > 0.003: Δ̄_cao so với Δ̄_thấp / 2 | kịch bản —; Δ̄_thấp —, Δ̄_cao —; cơ chế — | ghi nhận (không phán định) | — |
| D5 | ở giai đoạn 1 không cấu hình họ BPR nào chọn lr = 0.32 hơn điểm tốt nhất có lr ≤ 0.08 quá 0.001 (bảng 4.4) | thỏa —/4; ngược —/4; trong biên —/4 | — | — |
| D6a | V(`pfedrec`, `k1_lr0.1_eta80`) > 0.2796 | — | — | — |
| D6b | V*(`pfedrec`) − V(`pfedrec`, `k1_lr0.1_eta80`) > 0.005 | — | — | — |
| D7 | \|V*(`baseline`) − IP\| ≤ 0.03 | — | — | — |
| D8 | điểm chọn của cả bốn cấu hình họ BPR có K ≥ 4 (bảng 4.5) | thỏa —/4; ngược —/4; trong biên —/4 | — | — |

### 4.1. D1 theo cấu hình

| Cấu hình | V(c, `k1_lr0.005_mean`) | V − IP | SE ghép cặp với ItemPop | Phán định |
|---|---|---|---|---|
| `baseline` | — | — | — | — |
| `adaptive_sum` | — | — | — | — |
| `adaptive_module` | — | — | — | — |
| `personalized` (đã biết, không phán định) | — | — | — | khai báo |

### 4.2. D2: d(c, lr) = V(rowwise) − V(mean), K = 1

| Cấu hình | lr | V(`mean`) | V(`rowwise`) | d | SE ghép cặp | thỏa (> +0.001) / ngược (< −0.001) / trong biên / không xác định (điểm không hợp lệ) |
|---|---|---|---|---|---|---|
| `baseline` | 0.005 | — | — | — | — | — |
| `baseline` | 0.02 | — | — | — | — | — |
| `personalized` | 0.005 | — | — | — | — | — |
| `personalized` | 0.02 | — | — | — | — | — |
| `adaptive_sum` | 0.005 | — | — | — | — | — |
| `adaptive_sum` | 0.02 | — | — | — | — | — |
| `adaptive_module` | 0.005 | — | — | — | — | — |
| `adaptive_module` | 0.02 | — | — | — | — | — |

### 4.3. D4: Δ(p) = V(`adaptive_sum`, p) − V(`adaptive_module`, p)

| Điểm | V(`adaptive_sum`) | V(`adaptive_module`) | Δ |
|---|---|---|---|
| `k1_lr0.005_mean` | — | — | — |
| `k1_lr0.005_rowwise` | — | — | — |
| `k1_lr0.02_mean` | — | — | — |
| `k1_lr0.02_rowwise` | — | — | — |
| `k1_lr0.08_mean` | — | — | — |
| `k1_lr0.08_rowwise` | — | — | — |
| `k1_lr0.32_mean` | — | — | — |
| `k1_lr0.32_rowwise` | — | — | — |
| `k4_lr0.005_mean` | — | — | — |
| `k4_lr0.005_rowwise` | — | — | — |
| `k4_lr0.02_mean` | — | — | — |
| `k4_lr0.02_rowwise` | — | — | — |
| `k4_lr0.08_mean` | — | — | — |
| `k4_lr0.08_rowwise` | — | — | — |
| `k4_lr0.32_mean` | — | — | — |
| `k4_lr0.32_rowwise` | — | — | — |
| `k16_lr0.005_mean` | — | — | — |
| `k16_lr0.005_rowwise` | — | — | — |
| `k16_lr0.02_mean` | — | — | — |
| `k16_lr0.02_rowwise` | — | — | — |
| `k16_lr0.08_mean` | — | — | — |
| `k16_lr0.08_rowwise` | — | — | — |
| `k16_lr0.32_mean` | — | — | — |
| `k16_lr0.32_rowwise` | — | — | — |
| **Δ̄_thấp** (6 điểm lr = 0.005; số cặp hợp lệ —) | | | — |
| **Δ̄_cao** (12 điểm lr ∈ {0.08, 0.32}; số cặp hợp lệ —) | | | — |
| V*(`adaptive_sum`) − V*(`adaptive_module`) | | | — |

### 4.4. D5: lr của điểm chọn giai đoạn 1 (họ BPR)

| Cấu hình | Điểm chọn giai đoạn 1 | lr | nếu lr = 0.32: V* − V tốt nhất với lr ≤ 0.08 | thỏa / ngược / trong biên |
|---|---|---|---|---|
| `baseline` | — | — | — | — |
| `personalized` | — | — | — | — |
| `adaptive_sum` | — | — | — | — |
| `adaptive_module` | — | — | — | — |

### 4.5. D8: K của điểm chọn cuối (họ BPR)

| Cấu hình | Điểm chọn cuối | K | nếu K = 1: V* − V tốt nhất với K ≥ 4 | thỏa / ngược / trong biên |
|---|---|---|---|---|
| `baseline` | — | — | — | — |
| `personalized` | — | — | — | — |
| `adaptive_sum` | — | — | — | — |
| `adaptive_module` | — | — | — | — |

## 5. Chẩn đoán ngoài lưới (README mục 10)

### 5.1. Đ1 — tái lập số đã biết của `personalized/k1_lr0.005_mean`

| Nguồn | V (NDCG@10) | HR@10 | sha256 `per_user.csv` | Trùng với lần chạy lưới |
|---|---|---|---|---|
| B2 (mã trước bản sửa M6, không kỳ vọng trùng) | 0.2347009 | 0.4334 | — | — |
| B3 (mã sau bản sửa, Flower, laptop) | 0.23478831 | 0.4333 | `279ab72b3de784ceeff54a171e8f4065f8f87f7cb3a4cf797a69edac16a05a7e` | — |
| Lần chạy lưới | — | — | — | — |
| Lần chạy lại T8 | — | — | — | — |

Nếu phương án B và lần chạy lưới không trùng từng byte với B3: nguyên nhân —.

### 5.2. Đ2 — thời gian

| Phương pháp | Σ phút thực tế, K = 1 / 4 / 16 | Ước lượng README mục 12 (phút mỗi lần, K = 1 / 4 / 16; K = 16 ngoại suy) |
|---|---|---|
| baseline | — / — / — | 18 / 43.5 / 145.5 |
| personalized | — / — / — | 8.4 / 17.6 / 54.5 |
| pfedrec | — / — / — | 15 / 33.9 / 109.4 |
| adaptive_sum | — / — / — | 50 / 88.8 / 244.0 |
| adaptive_module | — / — / — | 50 / 88.8 / 244.0 |

## 6. Câu báo cáo (README mục 7.6; chọn, không viết lại)

- [ ] Mọi cấu hình vượt ItemPop trên mục validation → không thêm câu.
- [ ] Cấu hình — không vượt → "Ở điểm tốt nhất của lưới, — không vượt mốc ItemPop trên mục validation (V* = —, IP = 0.2496)".
- [ ] \|hiệu ghép cặp với ItemPop\| < 2 × SE ở cấu hình — → "— không phân biệt được với ItemPop trên mục validation".
- [ ] Điểm chọn cuối của — nằm ở biên lr — → "Điểm chọn của — nằm ở biên của dải tốc độ học đã mở rộng một lần; tối ưu có
  thể nằm ngoài dải đã thử".
- [ ] Điểm chọn của — ở K = 16 → "Điểm chọn của — ở số epoch cục bộ lớn nhất của lưới (K = 16); K lớn hơn chưa được thử."
- [ ] Điểm chọn của PFedRec ở lr_eta = 20 → "Điểm chọn của PFedRec ở hệ số tốc độ học bảng phim nhỏ nhất của lưới (lr_eta =
  20); lr_eta nhỏ hơn chưa được thử."
- [ ] V*(`personalized`) < 0.3343 → "Điểm tốt nhất của lưới Personalized (V* = —) thấp hơn lần chạy thăm dò B2 ngoài lưới (K =
  5, lr 0.05, gộp theo hàng: 0.3343); lần chạy đó không thuộc lưới và không được chọn."
- [ ] Một kiểm tra tin cậy hỏng (T —) → bảng không được trích; không điền mục 1–5.

## 7. Giá trị chuyển sang đăng ký các lần chạy cuối (README mục 7.5)

| Cấu hình | `settings` | `item_aggregation` | cờ biên lr (`edge`) | vị trí K | vị trí lr_eta |
|---|---|---|---|---|---|
| `baseline` | — | — | — | — | không áp dụng |
| `personalized` | — | — | — | — | không áp dụng |
| `pfedrec` | — | — | — | — | — |
| `adaptive_sum` (chính; H1 chỉ phán định trên dòng này) | — | — | — | — | không áp dụng |
| `adaptive_module` (mô tả) | — | — | — | — | không áp dụng |

## 8. Sai lệch so với đăng ký

| # | Mục README | Đăng ký | Thực tế | Lý do | Ảnh hưởng tới lựa chọn |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

Người điền: — | Kiểm tra lại: — | Ngày: — | Commit kết quả: —
