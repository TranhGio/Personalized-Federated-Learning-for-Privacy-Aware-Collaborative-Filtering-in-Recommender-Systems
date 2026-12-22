# Kết quả tinh chỉnh trên mục validation — giao thức v2, seed 7

**Trạng thái: ĐÃ ĐIỀN** (ngày 17/12/2026, từ các tệp đã commit; mọi trust-check T0–T10 ĐẠT). Điền theo `README.md` phiên bản 1.0 (sau
phản biện, 15/12/2026), commit đăng ký `5a91cac`; mẫu tạo cùng phiên bản đó (không lệch phiên bản). Không thêm chỉ số, ô hay tiêu
chí sau khi xem số liệu; ô nào không có trong mẫu thì không báo cáo. Nguồn số: `runs/TUNING_TABLE.csv`, `runs/SELECTED.json`
(và `runs/SELECTED_stage1.json`, `runs/TUNING_TABLE_stage1.csv`, `runs/GRID_EXT.json`: quy tắc biên đã kích hoạt ở phía cao),
`runs/VALID_RANKS.csv.gz`, `runs/RECHECK_*.json`, `runs/RUNS_SHA256.txt`, nhật ký của wrapper (bản dán tay của tác giả, xem mục 0.3).
Mọi số là số trên **mục validation**; không có số nào của mục test. Mọi con số trong tệp này tính bằng các đoạn Python lưu ở
`_workspace/A-v2-tuning/05_trust.py`, `06_analysis.py`, `07_show.py`, `08_numbers.py`, `09_fill.py` (chạy ở gốc repo với `PYTHONPATH=scripts/foundation:scripts`);
mọi số đọc từ `TUNING_TABLE.csv` / `SELECTED*.json`, hoặc dựng lại từ `VALID_RANKS.csv.gz` bằng `fedrec_foundation.v2.ranking.ndcg_at_k` / `hit_at_k`
(kiểm: dựng lại NDCG@10, HR@10 và SE của cả 150 điểm từ hạng, lệch tối đa 1e-16 so với bảng). Tài liệu nội bộ cho đến khi GVHD đồng ý với chiến dịch
(README, đầu tệp). Các số ở đây là số **tinh chỉnh** trên một seed và một mục validation, V* là ước lượng sau chọn lọc; không phải so sánh giữa các phương pháp (README mục 1).

Phương án máy đã dùng (README mục 14.3):
- [x] A — máy trạm, chỉ CPU: `scripts/remote/start_run.sh .bug-investigation/run_v2_tuning_seed7.sh v2tune` (máy `bes-aimachine-02`; tác giả chọn trước khi chạy, README mục 15)
- [ ] B — laptop: `TUNE_ADAPTIVE_WORKERS=2 TUNE_OTHER_WORKERS=1 TUNE_NO_COMMIT=1 bash .bug-investigation/run_v2_tuning_seed7.sh`

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Ngày giờ bắt đầu / kết thúc (theo nhật ký wrapper) | bắt đầu lần khởi động đầu 2026-12-15 20:37:09 (bước 0), khởi động lại 2026-12-15 21:23:45 (bước 0; bước 1 lúc 21:24:09) / kết thúc: wrapper đẩy commit kết quả `8796f52` lúc 2026-12-17 04:18 (+07) — khoảng 31 giờ 41 phút từ lần khởi động đầu, nếu hai mốc cùng múi giờ (múi giờ của máy trạm không ghi trong tệp đã commit); dòng cuối của wrapper không được chụp (phiên tmux đóng khi wrapper kết thúc) |
| Máy (`provenance.hostname`, một giá trị) | `bes-aimachine-02` |
| Lõi, bộ nhớ khả dụng, số worker Adaptive + khác (dòng in ở bước 0 của wrapper) | lần khởi động đầu: 32 lõi, 38 GB khả dụng, 1 + 6 worker (≈ 26 GB), dự kiến ≈ 103 giờ (nhóm Adaptive) và ≈ 11 giờ (nhóm khác); lần khởi động lại: 32 lõi, 37 GB khả dụng, 3 + 2 worker (`TUNE_ADAPTIVE_WORKERS=3 TUNE_OTHER_WORKERS=2`, ≈ 30 GB), dự kiến ≈ 35 giờ và ≈ 31 giờ (nguồn: `_workspace/A-v2-tuning/04_workstation_start_20261215.txt`) |
| Commit đăng ký (`git log -1 -- results/federated_v2/tuning_seed7/GRID.json`) | `5a91cac` (`5a91cac64f4bc2a3af7cdf4bfba4ca2801709d1f`) |
| `provenance.git_commit` / `provenance.git_dirty` / `provenance.head_at_table` | `87c84afacfd871928549fb4b8e734f233ca2d47b` (= `87c84af`; `git diff 5a91cac 87c84af` rỗng trên runner, bốn gói phương pháp, `data/derived_v2`, `scripts/thesis/v2_tuning.py`, wrapper, `GRID.json`) / `false` (150/150 dòng) / `87c84afacfd871928549fb4b8e734f233ca2d47b` |
| `provenance.tool_sha256` / sha256 của `git show 5a91cac:scripts/thesis/v2_tuning.py` | `e74b4921aec31b37844b6c44839e0973ef9e9aed4eff14f2489d8971870814dd` / `e74b4921aec31b37844b6c44839e0973ef9e9aed4eff14f2489d8971870814dd` (bằng nhau) |
| README dùng (phiên bản) | 1.0 (sau phản biện), 15/12/2026; commit đăng ký `5a91cac` |
| sha256 `GRID.json` (phải = `c7a04454dbc3782de418bb04898865b6444496fae27169ef799f2fe7caf53602`) | `c7a04454dbc3782de418bb04898865b6444496fae27169ef799f2fe7caf53602` (`sha256sum`; bằng) |
| sha256 `GRID_EXT.json` (nếu có) | `7c97e03959bce0293e936a7adcdd5352dc12c0edbcc3900625ef9e039c7667e8` (= `grid_sha256` của `SELECTED.json`; dựng lại bằng `dump_grid(extend_grid(load_grid(GRID.json), select(TUNING_TABLE_stage1.csv)))` trùng từng byte) |
| `provenance.bundle_contract` (phải = [`84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`]) | [`84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`] (bằng) |
| `provenance.source_sha256` theo phương pháp | baseline `6abb0fa35e544e2362b21594fdef99b9438301c2f0ce29b2ef2d308392febca1` / personalized `7a499740cee93de75e3726f050d56c8e16af856033b24714c1474e0debe95e0f` / pfedrec `0125ba392c9e9bb03eb5769e97e203d9692783127d45586391338750db52e47d` / adaptive `9ac4559c580ce5909c34366af84aacaed7c3b0819032069e952f9e4b0a72587a` (mỗi phương pháp một giá trị; hai cấu hình Adaptive dùng chung) |
| `provenance.torch_version` / `numpy_version` / `python_version`; `torch_threads` | 2.9.1+cu128 / 2.2.6 / 3.13.5; 1 |
| Phiên bản pandas (dòng in ở bước 0) | 2.3.3 (dòng bước 0 của wrapper, cả hai lần khởi động; không có trong tệp đã commit) |
| `provenance.clients_per_round` / `rounds_recorded` / `never_sampled_max` / số giá trị `selection_sha256` | [604] / [100] / 0 / 1 (`5f8d684ae08f06cb1170bec257a5280a5868511585d5ece80290b64751c51483`) |
| ItemPop validation trong `SELECTED.json` (phải = 0.24960448; HR@10 0.46109) | NDCG@10 0.24960448; HR@10 0.46109 (bằng) |
| Thời gian tường toàn bộ (nhật ký) / tổng giờ CPU (Σ `wall_clock_seconds`) | ≈ 31.7 giờ (như dòng đầu; hai lần khởi động, lần đầu chạy ≈ 46 phút trước khi dừng) / 138.1 giờ cho 150 điểm của `TUNING_TABLE.csv` (không gồm bốn lần chạy lại T8 (1.23 giờ, cả hai lần của mỗi điểm); đo khi 3 + 2 worker chạy song song trên một máy) |
| Số điểm đã chạy: đăng ký / mở rộng thấp / mở rộng cao | 120 / 0 / 30 |
| Số điểm `invalid_nonfinite` (trong đó dừng trước vòng 100 = `provenance.diverged_points`; liệt kê điểm và `failed_round`) | 0 (0): không có điểm phân kỳ; 150/150 `status` = `ok`, cột `failed_round` trống |
| Commit chứa các tệp kết quả | `8796f52` (`chore(results): protocol v2 tuning, seed 7 — table and selection (validation item only)`, 2026-12-17 04:18 +07), đã nhập vào nhánh bằng merge `8db0f14` |

### 0.1. Kiểm tra tin cậy (README mục 8)

| # | Điều kiện | Quan sát | ĐẠT / HỎNG |
|---|---|---|---|
| T0 | `test_v2_method.py` của 4 module, `test_v2_server.py`, `test_v2_tuning.py` (31 kiểm thử lúc đăng ký) qua tại commit đăng ký (laptop); số kiểm thử qua | Chạy lại ngày 17/12/2026 trên laptop, ở HEAD (README mục 14.2; dữ liệu tổng hợp; `FEDREC_SKIP_SLOW=1`): `test_v2_method.py` baseline 9, personalized 11, pfedrec 12, adaptive 21 kiểm thử qua (tổng 53); `test_v2_server.py` + `test_v2_tuning.py`: 65 kiểm thử qua (34 của `test_v2_server.py` + 31 của `test_v2_tuning.py`, 151 s). Các tệp được kiểm (`scripts/thesis/v2_tuning.py`, `scripts/foundation/tests/test_v2_tuning.py`, runner, bốn gói phương pháp, `data/derived_v2`) **không khác** commit đăng ký: `git diff 5a91cac HEAD` rỗng trên các đường dẫn đó. Đây là lần chạy lại ở HEAD, không phải ở chính commit `5a91cac`. README mục 2.5 ghi, theo người điều phối, các số 48 / 62 / 123 / 53 (bộ kiểm thử của module) và 31 kiểm thử của công cụ; lệnh T0 của mục 14.2 chạy riêng `tests/test_v2_method.py` của mỗi module nên số 9 / 11 / 12 / 21 không so sánh trực tiếp được với các số đó | ĐẠT |
| T1 | mọi điểm có `status` ∈ {ok, invalid_nonfinite}, không thiếu, không hỏng (điểm phân kỳ tính là có mặt) | 150 dòng (120 đăng ký + 30 mở rộng cao), 30 mỗi cấu hình; `status` = `ok` ở cả 150; `provenance.diverged_points` = 0; `RUNS_SHA256.txt` 300 dòng = 150 × (`results.json`, `per_user.csv`) | ĐẠT |
| T2 | `targets == "valid"` mọi điểm; không cột `test_*` | `TUNING_TABLE.csv` và `VALID_RANKS.csv.gz` không có cột `test_*`; `config.targets` được `collect` kiểm (`v2_tuning.py` dòng 308) và `table` không chạy được nếu sai; `results.json` từng điểm không được commit nên tôi không đọc trực tiếp | ĐẠT |
| T3 | seed, vòng, C, phương pháp, quy tắc gộp, siêu tham số = lưới; `hp_*` cố định = README 2.3; `eval_every` = 5; `device` = cpu | đối chiếu từng dòng của 150 điểm với `GRID_EXT.json` (`item_aggregation`, mọi `hp_*` của điểm và cố định, cờ mở rộng): 0 lệch; `hp_*` cố định = README 2.3 (embedding_dim 64, dropout 0.1, batch 256, 1 mẫu âm cho họ BPR; PFedRec latent_dim 32, batch 256, 4 mẫu âm; Adaptive mạng riêng 512,256,128, momentum 0.9); `eval_every` = 5, `device` = cpu ở 150/150; `weight_policy` = `num_positives` (họ BPR) / `uniform` (PFedRec); 604 client mỗi vòng = C 0.1; seed, số vòng và C do `collect` kiểm | ĐẠT |
| T4 | một `bundle_contract`, = giá trị ghim | một giá trị `84c2ce45…8c64dd` ở 150/150, = `provenance.bundle_contract` | ĐẠT |
| T5 | một máy; `torch_threads` = 1; một bộ thư viện | một `hostname` (`bes-aimachine-02`); `torch_threads` = 1; torch 2.9.1+cu128, numpy 2.2.6, python 3.13.5 (một giá trị mỗi cột) | ĐẠT |
| T6 | một `source_sha256` mỗi phương pháp; `git_commit` = commit đăng ký hoặc không khác ở đường dẫn được kiểm; `git_dirty` = false mọi dòng; `tool_sha256` khớp | bốn giá trị `source_sha256` (một mỗi phương pháp); `git_commit` = `87c84af` ở 150/150, `git diff 5a91cac 87c84af` rỗng trên các đường dẫn wrapper kiểm (và `5a91cac` là tổ tiên của `87c84af`); `git_dirty` = false ở 150/150; `tool_sha256` = sha256 của `git show 5a91cac:scripts/thesis/v2_tuning.py`; `head_at_table` = `87c84af` | ĐẠT |
| T7 | 604 client mỗi vòng; điểm chạy đủ: 100 vòng, điểm phân kỳ: đúng `failed_round` vòng; `selection_is_prefix` true mọi dòng; một `selection_sha256` và `never_sampled_max` = 0 (trên các điểm chạy đủ) | `clients_per_round` = [604], `rounds_recorded` = [100] (150/150 điểm chạy đủ, không điểm phân kỳ); `selection_is_prefix` = true ở 150/150; một `selection_sha256` (`5f8d684a…1483`); `never_sampled` = 0 ở 150/150, `never_sampled_max` = 0 | ĐẠT |
| T8 | bốn `RECHECK_*.json` đều có ba phép so sánh true (bảng 0.2) | 4/4 có `second_run` = `ok`, `per_user_csv_identical`, `final_global_sha256_equal`, `final_server_state_sha256_equal` đều true (bảng 0.2); tương ứng dòng cuối `[OK]` của wrapper (dòng này không được chụp, đọc từ các tệp RECHECK) | ĐẠT |
| T9 | sha256 `GRID.json` đúng; `grid_sha256` của `SELECTED(_stage1).json` đúng; `GRID_EXT.json` dựng lại trùng từng byte (nếu có) | `GRID.json` `c7a04454…caf53602` (đúng); `SELECTED_stage1.json` `grid_sha256` = `c7a04454…caf53602` (đúng); `SELECTED.json` `grid_sha256` = sha256 của `GRID_EXT.json` (`7c97e039…7667e8`); `GRID_EXT.json` dựng lại từ `TUNING_TABLE_stage1.csv` trùng từng byte | ĐẠT |
| T10 | số điểm hợp lệ / không hợp lệ mỗi cấu hình (bảng 1); không cấu hình nào 0 điểm hợp lệ | bảng cuối: 30 / 0 ở cả năm cấu hình; giai đoạn 1: 24 / 0 ở cả năm | ĐẠT |

### 0.2. Chạy lại kiểm tra tất định (T8)

| Điểm | `second_run` | `per_user_csv_identical` | `final_global_sha256_equal` | `final_server_state_sha256_equal` | môi trường hai lần giống nhau | thời gian lần 1 / lần 2 (s) |
|---|---|---|---|---|---|---|
| `personalized/k1_lr0.005_mean` | ok | true | true | true | có | 301.2 / 238.9 |
| `baseline/k1_lr0.005_mean` | ok | true | true | true | có | 779.0 / 533.3 |
| `pfedrec/k1_lr0.1_eta80` | ok | true | true | true | có | 351.9 / 266.6 |
| `adaptive_sum/k1_lr0.005_mean` | ok | true | true | true | có | 1164.1 / 796.1 |

### 0.3. Lần chạy bị hủy hoặc chạy lại (ghi cả khi không có ô nào được tạo ra)

| Ngày giờ | Bước của wrapper | Dòng báo lỗi / lý do | Điểm chạy lại (số dòng `[tuning] started` trong nhật ký điểm) | Có đổi gì ở mã, lưới hay wrapper không |
|---|---|---|---|---|
| 2026-12-15 ≈ 21:23 (dừng phiên tmux `v2tune` của lần khởi động đầu 20:37; chạy lại cùng wrapper 21:23:45) | 1 (chạy 120 điểm đăng ký) | không có dòng báo lỗi; lý do: lần khởi động đầu theo quy tắc bộ nhớ của wrapper chỉ cho 1 worker Adaptive (≈ 103 giờ), tác giả đổi số worker từ 1 + 6 sang 3 + 2 (`TUNE_ADAPTIVE_WORKERS=3 TUNE_OTHER_WORKERS=2`) | 10 điểm đã xong ở lần đầu được giữ (bỏ qua: `baseline/k1_lr{0.005,0.02,0.08,0.32}_{mean,rowwise}` và `adaptive_sum/k1_lr0.005_{mean,rowwise}`, theo bản dán tay); các điểm đang chạy lúc dừng (không có `results.json`) chạy lại từ đầu — **không điền được**: không xác định được điểm nào và số dòng `[tuning] started`, vì nhật ký từng điểm (`runs/<cấu hình>/<điểm>.log`) chỉ nằm trên máy trạm (git-ignore) và không được commit | không: cả hai lần khởi động in `code=87c84af, registered commit=5a91cac`; không đổi mã, lưới hay wrapper; chỉ đổi biến môi trường số worker |

## 1. Lựa chọn theo cấu hình (nguồn: `SELECTED.json` bản cuối và `TUNING_TABLE.csv`)

*Mô phỏng học liên kết trong một tiến trình, cùng mã huấn luyện và gộp như bản Flower; một seed (7); chỉ mục validation; SE
theo người dùng (không gồm biến thiên do seed, khởi tạo hay lấy mẫu client); dùng để chọn siêu tham số, không phải kết quả so
sánh phương pháp.*

| Cấu hình | Điểm chọn | K | lr | gộp / lr_eta | vị trí trên trục lr / K / lr_eta (thấp nhất / bên trong / cao nhất) | V* (NDCG@10) ± SE | HR@10 | sparse ± SE | medium ± SE | dense ± SE | hiệu ghép cặp với ItemPop ± SE | vượt ItemPop (`above_itempop`) | không phân biệt với ItemPop (\|mean\| < 2 × se) | điểm thứ hai | hiệu với điểm thứ hai ± SE | hợp lệ / không hợp lệ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | `k1_lr1.28_rowwise` | 1 | 1.28 | rowwise | cao nhất / thấp nhất / không áp dụng | 0.2504 ± 0.0041 | 0.4661 | 0.2769 ± 0.0117 | 0.2646 ± 0.0068 | 0.2318 ± 0.0057 | +0.0008 ± 0.0019 | có | có | `k16_lr1.28_rowwise` | +0.0030 ± 0.0014 | 30 / 0 |
| `personalized` | `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | bên trong / cao nhất / không áp dụng | 0.3601 ± 0.0045 | 0.6255 | 0.4196 ± 0.0124 | 0.4143 ± 0.0073 | 0.3003 ± 0.0062 | +0.1105 ± 0.0042 | có | không | `k16_lr0.32_mean` | +0.0059 ± 0.0037 | 30 / 0 |
| `pfedrec` | `k1_lr0.4_eta20` | 1 | 0.4 | lr_eta 20 | bên trong / thấp nhất / thấp nhất | 0.4037 ± 0.0045 | 0.6889 | 0.5398 ± 0.0122 | 0.4610 ± 0.0071 | 0.3202 ± 0.0062 | +0.1541 ± 0.0048 | có | không | `k4_lr0.4_eta20` | +0.0004 ± 0.0011 | 30 / 0 |
| `adaptive_sum` (chính) | `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | bên trong / cao nhất / không áp dụng | 0.3324 ± 0.0044 | 0.5887 | 0.3916 ± 0.0125 | 0.3824 ± 0.0071 | 0.2760 ± 0.0060 | +0.0828 ± 0.0044 | có | không | `k16_lr0.02_mean` | +0.0038 ± 0.0035 | 30 / 0 |
| `adaptive_module` (như đã trích dẫn; mô tả) | `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | bên trong / cao nhất / không áp dụng | 0.3203 ± 0.0044 | 0.5740 | 0.3796 ± 0.0128 | 0.3566 ± 0.0072 | 0.2748 ± 0.0059 | +0.0707 ± 0.0042 | có | không | `k16_lr0.005_rowwise` | +0.0009 ± 0.0028 | 30 / 0 |
| ItemPop (mốc, README 2.4) | — | — | — | — | — | 0.2496 ± 0.0041 | 0.4611 | 0.3009 ± 0.0121 | 0.2722 ± 0.0067 | 0.2173 ± 0.0057 | 0 | — | — | — | — | — |

Với PFedRec  tốc độ học bảng phim của điểm chọn = lr × 3706 × lr_eta = 0.4 × 3706 × 20 = 29 648 (bằng tốc độ học bảng phim của cấu hình bài báo, 29 648).

Ghi chú (không có ô trong mẫu): bảng 1 là bảng **cuối** (150 điểm, sau khi mở rộng một lần ở phía lr cao). Ở giai đoạn 1 (120 điểm), điểm chọn của `baseline` là `k16_lr0.32_mean` với V = 0.2387 (< IP 0.2496); điểm chọn của bốn cấu hình còn lại không đổi (bảng 3). Nguồn: khóa `selected.<cấu hình>` của `SELECTED.json`, cột `valid_ndcg10_{sparse,medium,dense}(_se)` của `TUNING_TABLE.csv`; ItemPop: `SELECTED.json` → `itempop`, SE dựng lại từ cột `itempop` của `VALID_RANKS.csv.gz` (bằng `itempop_frame`).

## 2. Toàn bộ lưới (nguồn: `TUNING_TABLE.csv`)

Cột: trạng thái (`status`), vòng dừng (`failed_round`, chỉ với điểm phân kỳ), V = `valid_ndcg10`, SE = `valid_ndcg10_se`,
HR@10 = `valid_hr10`, ba nhóm = `valid_ndcg10_{sparse,medium,dense}`, > IP = `above_itempop`, phút = `wall_clock_seconds` / 60,
loss cuối = `final_train_loss`. Dòng "mở rộng" chỉ điền nếu quy tắc biên kích hoạt phía đó; ngược lại ghi "không chạy". Quy tắc biên
chỉ kích hoạt phía **cao** (mục 3): các dòng "mở rộng thấp" ghi "không chạy". Nguồn: `runs/TUNING_TABLE.csv` (120 dòng đăng ký giống hệt `TUNING_TABLE_stage1.csv`, trừ cột `extension`).

### baseline

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | ok | — | 0.2352 | 0.0041 | 0.4338 | 0.2752 | 0.2592 | 0.2050 | không | 13.0 | 0.6212 |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | ok | — | 0.2268 | 0.0040 | 0.4283 | 0.2617 | 0.2493 | 0.1993 | không | 13.5 | 0.4834 |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | ok | — | 0.2355 | 0.0041 | 0.4343 | 0.2770 | 0.2586 | 0.2055 | không | 13.0 | 0.4507 |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | ok | — | 0.2286 | 0.0040 | 0.4296 | 0.2664 | 0.2510 | 0.2002 | không | 13.6 | 0.3422 |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | ok | — | 0.2360 | 0.0041 | 0.4359 | 0.2784 | 0.2584 | 0.2063 | không | 13.1 | 0.4411 |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | ok | — | 0.2313 | 0.0040 | 0.4328 | 0.2683 | 0.2546 | 0.2025 | không | 13.5 | 0.5812 |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | ok | — | 0.2376 | 0.0041 | 0.4391 | 0.2792 | 0.2605 | 0.2077 | không | 13.3 | 0.6250 |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | ok | — | 0.2370 | 0.0041 | 0.4401 | 0.2755 | 0.2589 | 0.2088 | không | 14.1 | 1.0477 |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | ok | — | 0.2352 | 0.0041 | 0.4334 | 0.2756 | 0.2584 | 0.2054 | không | 29.6 | 0.4067 |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | ok | — | 0.2332 | 0.0041 | 0.4316 | 0.2711 | 0.2556 | 0.2048 | không | 30.2 | 0.3452 |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | ok | — | 0.2355 | 0.0041 | 0.4344 | 0.2786 | 0.2582 | 0.2053 | không | 29.9 | 0.3260 |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | ok | — | 0.2331 | 0.0041 | 0.4316 | 0.2713 | 0.2552 | 0.2049 | không | 30.3 | 0.3778 |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | ok | — | 0.2365 | 0.0041 | 0.4366 | 0.2781 | 0.2584 | 0.2073 | không | 29.9 | 0.4014 |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | ok | — | 0.2356 | 0.0041 | 0.4361 | 0.2750 | 0.2571 | 0.2075 | không | 30.2 | 0.5832 |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | ok | — | 0.2386 | 0.0041 | 0.4389 | 0.2778 | 0.2600 | 0.2107 | không | 34.8 | 0.3664 |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | ok | — | 0.2377 | 0.0041 | 0.4394 | 0.2749 | 0.2582 | 0.2110 | không | 36.3 | 0.7200 |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | ok | — | 0.2360 | 0.0041 | 0.4356 | 0.2790 | 0.2576 | 0.2068 | không | 157.8 | 0.2882 |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | ok | — | 0.2352 | 0.0041 | 0.4346 | 0.2774 | 0.2565 | 0.2065 | không | 158.7 | 0.2714 |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | ok | — | 0.2369 | 0.0041 | 0.4381 | 0.2786 | 0.2580 | 0.2085 | không | 101.0 | 0.2743 |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | ok | — | 0.2371 | 0.0041 | 0.4382 | 0.2765 | 0.2583 | 0.2092 | không | 101.5 | 0.3544 |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | ok | — | 0.2372 | 0.0041 | 0.4382 | 0.2759 | 0.2582 | 0.2096 | không | 98.9 | 0.1956 |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | ok | — | 0.2373 | 0.0041 | 0.4377 | 0.2746 | 0.2589 | 0.2096 | không | 99.7 | 0.2729 |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | ok | — | 0.2387 | 0.0041 | 0.4407 | 0.2773 | 0.2592 | 0.2117 | không | 99.0 | 0.1374 |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | ok | — | 0.2374 | 0.0041 | 0.4411 | 0.2729 | 0.2577 | 0.2113 | không | 99.0 | 0.3499 |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | ok | — | 0.2435 | 0.0041 | 0.4515 | 0.2805 | 0.2629 | 0.2178 | không | 12.3 | 1.4534 |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | ok | — | 0.2504 | 0.0041 | 0.4661 | 0.2769 | 0.2646 | 0.2318 | có | 12.8 | 3.7729 |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | ok | — | 0.2423 | 0.0041 | 0.4475 | 0.2813 | 0.2629 | 0.2151 | không | 39.1 | 0.9370 |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | ok | — | 0.2459 | 0.0041 | 0.4583 | 0.2808 | 0.2633 | 0.2223 | không | 39.4 | 3.7900 |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | ok | — | 0.2451 | 0.0041 | 0.4555 | 0.2871 | 0.2660 | 0.2167 | không | 131.9 | 0.4379 |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | ok | — | 0.2474 | 0.0041 | 0.4601 | 0.2852 | 0.2656 | 0.2223 | không | 132.7 | 2.5792 |

### personalized

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | ok | — | 0.2348 | 0.0041 | 0.4333 | 0.2763 | 0.2582 | 0.2046 | không | 5.0 | 0.4967 |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | ok | — | 0.2249 | 0.0040 | 0.4268 | 0.2530 | 0.2479 | 0.1988 | không | 5.2 | 0.3509 |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | ok | — | 0.2373 | 0.0041 | 0.4392 | 0.2768 | 0.2600 | 0.2083 | không | 4.8 | 0.3538 |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | ok | — | 0.2508 | 0.0041 | 0.4669 | 0.2855 | 0.2777 | 0.2198 | có | 5.2 | 0.2940 |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | ok | — | 0.2644 | 0.0042 | 0.4863 | 0.3021 | 0.2893 | 0.2340 | có | 4.8 | 0.3300 |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | ok | — | 0.3066 | 0.0043 | 0.5579 | 0.3464 | 0.3428 | 0.2666 | có | 5.2 | 0.3690 |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | ok | — | 0.3136 | 0.0043 | 0.5672 | 0.3719 | 0.3480 | 0.2700 | có | 4.8 | 0.3828 |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | ok | — | 0.3151 | 0.0042 | 0.5796 | 0.3766 | 0.3538 | 0.2672 | có | 5.2 | 0.6466 |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | ok | — | 0.2371 | 0.0041 | 0.4387 | 0.2789 | 0.2595 | 0.2077 | không | 10.9 | 0.3291 |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | ok | — | 0.2420 | 0.0041 | 0.4483 | 0.2768 | 0.2650 | 0.2140 | không | 11.5 | 0.3043 |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | ok | — | 0.2824 | 0.0042 | 0.5220 | 0.3306 | 0.3130 | 0.2447 | có | 11.0 | 0.2112 |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | ok | — | 0.3198 | 0.0043 | 0.5753 | 0.3772 | 0.3525 | 0.2777 | có | 11.4 | 0.1785 |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | ok | — | 0.3279 | 0.0043 | 0.5881 | 0.3905 | 0.3684 | 0.2781 | có | 11.0 | 0.1260 |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | ok | — | 0.3446 | 0.0044 | 0.6104 | 0.4088 | 0.3863 | 0.2934 | có | 11.4 | 0.2318 |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | ok | — | 0.3323 | 0.0043 | 0.5974 | 0.3990 | 0.3750 | 0.2796 | có | 11.0 | 0.1977 |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | ok | — | 0.3248 | 0.0043 | 0.5858 | 0.3862 | 0.3602 | 0.2795 | có | 11.4 | 0.5601 |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | ok | — | 0.2882 | 0.0042 | 0.5268 | 0.3383 | 0.3178 | 0.2507 | có | 34.4 | 0.1880 |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | ok | — | 0.3009 | 0.0042 | 0.5500 | 0.3550 | 0.3339 | 0.2596 | có | 34.9 | 0.1879 |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | ok | — | 0.3252 | 0.0044 | 0.5813 | 0.3900 | 0.3655 | 0.2750 | có | 34.4 | 0.1122 |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | ok | — | 0.3347 | 0.0044 | 0.5955 | 0.4052 | 0.3770 | 0.2814 | có | 34.6 | 0.1006 |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | ok | — | 0.3387 | 0.0044 | 0.6023 | 0.4071 | 0.3869 | 0.2813 | có | 35.0 | 0.0445 |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | ok | — | 0.3601 | 0.0045 | 0.6255 | 0.4196 | 0.4143 | 0.3003 | có | 35.4 | 0.0741 |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | ok | — | 0.3543 | 0.0044 | 0.6262 | 0.4225 | 0.4037 | 0.2958 | có | 35.4 | 0.1044 |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | ok | — | 0.3436 | 0.0044 | 0.6098 | 0.4218 | 0.3864 | 0.2877 | có | 35.4 | 0.4407 |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | ok | — | 0.3046 | 0.0043 | 0.5535 | 0.3545 | 0.3394 | 0.2629 | có | 6.1 | 0.9458 |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | ok | — | 0.2439 | 0.0040 | 0.4613 | 0.2747 | 0.2679 | 0.2163 | không | 6.5 | 3.1450 |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | ok | — | 0.3337 | 0.0044 | 0.5967 | 0.3916 | 0.3731 | 0.2861 | có | 12.2 | 1.1351 |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | ok | — | 0.2533 | 0.0041 | 0.4730 | 0.2889 | 0.2842 | 0.2188 | có | 12.2 | 3.0469 |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | ok | — | 0.3496 | 0.0044 | 0.6131 | 0.4297 | 0.3958 | 0.2904 | có | 35.4 | 1.1704 |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | ok | — | 0.2656 | 0.0041 | 0.4919 | 0.3127 | 0.2931 | 0.2306 | có | 35.6 | 2.9061 |

### pfedrec

| Điểm | K | lr | lr_eta | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.025_eta80` | 1 | 0.025 | 80 | ok | — | 0.2328 | 0.0040 | 0.4326 | 0.2602 | 0.2498 | 0.2115 | không | 5.9 | 0.3533 |
| `k1_lr0.025_eta20` | 1 | 0.025 | 20 | ok | — | 0.1622 | 0.0035 | 0.3164 | 0.1456 | 0.1525 | 0.1746 | không | 5.9 | 0.4302 |
| `k1_lr0.1_eta80` (bài báo) | 1 | 0.1 | 80 | ok | — | 0.3468 | 0.0044 | 0.6180 | 0.4187 | 0.3832 | 0.2978 | có | 5.9 | 0.2361 |
| `k1_lr0.1_eta20` | 1 | 0.1 | 20 | ok | — | 0.2991 | 0.0043 | 0.5449 | 0.3465 | 0.3243 | 0.2658 | có | 6.0 | 0.2840 |
| `k1_lr0.4_eta80` | 1 | 0.4 | 80 | ok | — | 0.2725 | 0.0039 | 0.5318 | 0.3111 | 0.2947 | 0.2440 | có | 12.5 | 10.1843 |
| `k1_lr0.4_eta20` | 1 | 0.4 | 20 | ok | — | 0.4037 | 0.0045 | 0.6889 | 0.5398 | 0.4610 | 0.3202 | có | 22.6 | 0.1771 |
| `k1_lr1.6_eta80` | 1 | 1.6 | 80 | ok | — | 0.1571 | 0.0032 | 0.3381 | 0.1856 | 0.1650 | 0.1429 | không | 21.3 | 24.2866 |
| `k1_lr1.6_eta20` | 1 | 1.6 | 20 | ok | — | 0.1289 | 0.0032 | 0.2588 | 0.1270 | 0.1317 | 0.1272 | không | 11.6 | 29.5041 |
| `k4_lr0.025_eta80` | 4 | 0.025 | 80 | ok | — | 0.2354 | 0.0040 | 0.4381 | 0.2657 | 0.2538 | 0.2122 | không | 17.7 | 0.0916 |
| `k4_lr0.025_eta20` | 4 | 0.025 | 20 | ok | — | 0.2129 | 0.0039 | 0.4017 | 0.2262 | 0.2270 | 0.1979 | không | 16.6 | 0.1183 |
| `k4_lr0.1_eta80` | 4 | 0.1 | 80 | ok | — | 0.3445 | 0.0044 | 0.6151 | 0.4174 | 0.3801 | 0.2958 | có | 17.1 | 0.0602 |
| `k4_lr0.1_eta20` | 4 | 0.1 | 20 | ok | — | 0.2936 | 0.0043 | 0.5351 | 0.3446 | 0.3189 | 0.2592 | có | 17.7 | 0.0738 |
| `k4_lr0.4_eta80` | 4 | 0.4 | 80 | ok | — | 0.2954 | 0.0041 | 0.5523 | 0.3400 | 0.3235 | 0.2607 | có | 20.3 | 8.9016 |
| `k4_lr0.4_eta20` | 4 | 0.4 | 20 | ok | — | 0.4034 | 0.0045 | 0.6881 | 0.5384 | 0.4567 | 0.3233 | có | 20.3 | 0.0452 |
| `k4_lr1.6_eta80` | 4 | 1.6 | 80 | ok | — | 0.1695 | 0.0033 | 0.3629 | 0.1881 | 0.1785 | 0.1571 | không | 19.0 | 24.1102 |
| `k4_lr1.6_eta20` | 4 | 1.6 | 20 | ok | — | 0.2035 | 0.0038 | 0.3969 | 0.2177 | 0.2151 | 0.1902 | không | 19.0 | 22.7623 |
| `k16_lr0.025_eta80` | 16 | 0.025 | 80 | ok | — | 0.2365 | 0.0041 | 0.4382 | 0.2713 | 0.2551 | 0.2119 | không | 66.2 | 0.0238 |
| `k16_lr0.025_eta20` | 16 | 0.025 | 20 | ok | — | 0.2215 | 0.0040 | 0.4159 | 0.2461 | 0.2398 | 0.2001 | không | 65.3 | 0.0309 |
| `k16_lr0.1_eta80` | 16 | 0.1 | 80 | ok | — | 0.3405 | 0.0044 | 0.6088 | 0.4129 | 0.3737 | 0.2940 | có | 56.8 | 0.0154 |
| `k16_lr0.1_eta20` | 16 | 0.1 | 20 | ok | — | 0.2885 | 0.0042 | 0.5276 | 0.3344 | 0.3148 | 0.2548 | có | 57.0 | 0.0193 |
| `k16_lr0.4_eta80` | 16 | 0.4 | 80 | ok | — | 0.2954 | 0.0041 | 0.5599 | 0.3420 | 0.3250 | 0.2587 | có | 57.3 | 9.3194 |
| `k16_lr0.4_eta20` | 16 | 0.4 | 20 | ok | — | 0.4032 | 0.0045 | 0.6892 | 0.5381 | 0.4556 | 0.3239 | có | 57.1 | 0.0116 |
| `k16_lr1.6_eta80` | 16 | 1.6 | 80 | ok | — | 0.1757 | 0.0034 | 0.3677 | 0.1877 | 0.1851 | 0.1648 | không | 57.0 | 23.8600 |
| `k16_lr1.6_eta20` | 16 | 1.6 | 20 | ok | — | 0.2104 | 0.0038 | 0.4035 | 0.2198 | 0.2173 | 0.2022 | không | 56.8 | 22.6031 |
| `k1_lr0.00625_eta80` (mở rộng thấp) | 1 | 0.00625 | 80 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00625_eta20` (mở rộng thấp) | 1 | 0.00625 | 20 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00625_eta80` (mở rộng thấp) | 4 | 0.00625 | 80 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00625_eta20` (mở rộng thấp) | 4 | 0.00625 | 20 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00625_eta80` (mở rộng thấp) | 16 | 0.00625 | 80 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00625_eta20` (mở rộng thấp) | 16 | 0.00625 | 20 | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr6.4_eta80` (mở rộng cao) | 1 | 6.4 | 80 | ok | — | 0.1273 | 0.0032 | 0.2573 | 0.1270 | 0.1361 | 0.1204 | không | 5.8 | 36.9708 |
| `k1_lr6.4_eta20` (mở rộng cao) | 1 | 6.4 | 20 | ok | — | 0.1548 | 0.0033 | 0.3233 | 0.1642 | 0.1654 | 0.1437 | không | 5.8 | 27.9412 |
| `k4_lr6.4_eta80` (mở rộng cao) | 4 | 6.4 | 80 | ok | — | 0.1236 | 0.0032 | 0.2464 | 0.1240 | 0.1278 | 0.1202 | không | 16.1 | 37.2346 |
| `k4_lr6.4_eta20` (mở rộng cao) | 4 | 6.4 | 20 | ok | — | 0.1474 | 0.0032 | 0.3106 | 0.1583 | 0.1571 | 0.1367 | không | 16.1 | 28.4687 |
| `k16_lr6.4_eta80` (mở rộng cao) | 16 | 6.4 | 80 | ok | — | 0.1200 | 0.0031 | 0.2439 | 0.1232 | 0.1213 | 0.1181 | không | 55.2 | 37.6900 |
| `k16_lr6.4_eta20` (mở rộng cao) | 16 | 6.4 | 20 | ok | — | 0.1532 | 0.0033 | 0.3177 | 0.1603 | 0.1653 | 0.1416 | không | 54.7 | 28.6296 |

### adaptive_sum (biến thể chính, `fusion_init = sum`)

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | ok | — | 0.2356 | 0.0041 | 0.4339 | 0.2779 | 0.2585 | 0.2055 | không | 19.4 | 0.3580 |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | ok | — | 0.2286 | 0.0040 | 0.4285 | 0.2634 | 0.2511 | 0.2009 | không | 20.4 | 0.3450 |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | ok | — | 0.2333 | 0.0041 | 0.4296 | 0.2747 | 0.2531 | 0.2059 | không | 17.1 | 0.3798 |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | ok | — | 0.2378 | 0.0041 | 0.4432 | 0.2732 | 0.2597 | 0.2105 | không | 17.6 | 0.3302 |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | ok | — | 0.2297 | 0.0041 | 0.4225 | 0.2774 | 0.2514 | 0.1992 | không | 17.0 | 0.6158 |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | ok | — | 0.2391 | 0.0040 | 0.4515 | 0.2695 | 0.2594 | 0.2145 | không | 17.6 | 0.6241 |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | ok | — | 0.1551 | 0.0036 | 0.2854 | 0.2062 | 0.1759 | 0.1242 | không | 17.1 | 10.9288 |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | ok | — | 0.0640 | 0.0022 | 0.1425 | 0.0635 | 0.0622 | 0.0656 | không | 17.4 | 11.4345 |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | ok | — | 0.2385 | 0.0041 | 0.4404 | 0.2788 | 0.2577 | 0.2119 | không | 51.2 | 0.2899 |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | ok | — | 0.2522 | 0.0041 | 0.4694 | 0.2805 | 0.2704 | 0.2298 | có | 51.6 | 0.2688 |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | ok | — | 0.2809 | 0.0042 | 0.5127 | 0.3218 | 0.3076 | 0.2482 | có | 51.3 | 0.2108 |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | ok | — | 0.3077 | 0.0043 | 0.5558 | 0.3553 | 0.3402 | 0.2685 | có | 65.7 | 0.1877 |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | ok | — | 0.2899 | 0.0042 | 0.5331 | 0.3239 | 0.3166 | 0.2590 | có | 65.4 | 0.3805 |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | ok | — | 0.2887 | 0.0043 | 0.5265 | 0.3036 | 0.3109 | 0.2668 | có | 65.7 | 0.5613 |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | ok | — | 0.1198 | 0.0033 | 0.2214 | 0.1533 | 0.1297 | 0.1025 | không | 80.8 | 11.6777 |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | ok | — | 0.0746 | 0.0026 | 0.1478 | 0.0736 | 0.0769 | 0.0731 | không | 80.5 | 11.3654 |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | ok | — | 0.2951 | 0.0043 | 0.5377 | 0.3448 | 0.3295 | 0.2539 | có | 230.4 | 0.1429 |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | ok | — | 0.3072 | 0.0043 | 0.5594 | 0.3604 | 0.3457 | 0.2617 | có | 200.6 | 0.1541 |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | ok | — | 0.3286 | 0.0044 | 0.5795 | 0.3867 | 0.3682 | 0.2807 | có | 200.0 | 0.0929 |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | ok | — | 0.3324 | 0.0044 | 0.5887 | 0.3916 | 0.3824 | 0.2760 | có | 182.1 | 0.1035 |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | ok | — | 0.2687 | 0.0042 | 0.4836 | 0.3112 | 0.3107 | 0.2234 | có | 180.5 | 3.0163 |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | ok | — | 0.2651 | 0.0042 | 0.4801 | 0.2973 | 0.2989 | 0.2292 | có | 181.2 | 3.7030 |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | ok | — | 0.1140 | 0.0031 | 0.2180 | 0.1303 | 0.1183 | 0.1060 | không | 171.8 | 10.8876 |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | ok | — | 0.0622 | 0.0023 | 0.1285 | 0.0630 | 0.0588 | 0.0647 | không | 171.1 | 11.7804 |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | ok | — | 0.1124 | 0.0032 | 0.2104 | 0.1355 | 0.1259 | 0.0952 | không | 19.1 | 12.2802 |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | ok | — | 0.0757 | 0.0027 | 0.1460 | 0.0818 | 0.0820 | 0.0690 | không | 19.7 | 11.8000 |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | ok | — | 0.1154 | 0.0032 | 0.2123 | 0.1241 | 0.1284 | 0.1025 | không | 63.3 | 11.7894 |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | ok | — | 0.0837 | 0.0028 | 0.1611 | 0.0942 | 0.0880 | 0.0774 | không | 66.8 | 11.7363 |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | ok | — | 0.1148 | 0.0032 | 0.2119 | 0.1345 | 0.1268 | 0.0998 | không | 217.5 | 11.4065 |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | ok | — | 0.0929 | 0.0029 | 0.1745 | 0.1201 | 0.0950 | 0.0836 | không | 205.6 | 11.6865 |

### adaptive_module (như bản đã trích dẫn, `fusion_init = module`)

| Điểm | K | lr | gộp | trạng thái | vòng dừng | V | SE | HR@10 | sparse | medium | dense | > IP | phút | loss cuối |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1_lr0.005_mean` | 1 | 0.005 | mean | ok | — | 0.2164 | 0.0039 | 0.4046 | 0.2321 | 0.2275 | 0.2032 | không | 15.7 | 0.4630 |
| `k1_lr0.005_rowwise` | 1 | 0.005 | rowwise | ok | — | 0.2121 | 0.0038 | 0.4106 | 0.2226 | 0.2250 | 0.1990 | không | 16.2 | 0.3743 |
| `k1_lr0.02_mean` | 1 | 0.02 | mean | ok | — | 0.2360 | 0.0041 | 0.4353 | 0.2760 | 0.2578 | 0.2075 | không | 15.8 | 0.3958 |
| `k1_lr0.02_rowwise` | 1 | 0.02 | rowwise | ok | — | 0.2257 | 0.0040 | 0.4267 | 0.2593 | 0.2418 | 0.2036 | không | 16.2 | 0.4019 |
| `k1_lr0.08_mean` | 1 | 0.08 | mean | ok | — | 0.1937 | 0.0038 | 0.3608 | 0.2322 | 0.2033 | 0.1754 | không | 15.8 | 0.8635 |
| `k1_lr0.08_rowwise` | 1 | 0.08 | rowwise | ok | — | 0.1524 | 0.0034 | 0.3093 | 0.1705 | 0.1542 | 0.1458 | không | 16.1 | 1.6488 |
| `k1_lr0.32_mean` | 1 | 0.32 | mean | ok | — | 0.0899 | 0.0029 | 0.1724 | 0.1035 | 0.1005 | 0.0777 | không | 15.8 | 11.4335 |
| `k1_lr0.32_rowwise` | 1 | 0.32 | rowwise | ok | — | 0.0418 | 0.0018 | 0.0940 | 0.0446 | 0.0383 | 0.0438 | không | 16.1 | 11.3918 |
| `k4_lr0.005_mean` | 4 | 0.005 | mean | ok | — | 0.2494 | 0.0041 | 0.4603 | 0.2842 | 0.2678 | 0.2249 | không | 46.9 | 0.2557 |
| `k4_lr0.005_rowwise` | 4 | 0.005 | rowwise | ok | — | 0.2514 | 0.0041 | 0.4680 | 0.2812 | 0.2699 | 0.2283 | có | 47.4 | 0.2738 |
| `k4_lr0.02_mean` | 4 | 0.02 | mean | ok | — | 0.2731 | 0.0042 | 0.5033 | 0.3125 | 0.2988 | 0.2417 | có | 69.0 | 0.2283 |
| `k4_lr0.02_rowwise` | 4 | 0.02 | rowwise | ok | — | 0.2740 | 0.0042 | 0.5096 | 0.3038 | 0.2996 | 0.2454 | có | 69.7 | 0.2491 |
| `k4_lr0.08_mean` | 4 | 0.08 | mean | ok | — | 0.2502 | 0.0041 | 0.4672 | 0.2901 | 0.2758 | 0.2186 | có | 69.1 | 1.0893 |
| `k4_lr0.08_rowwise` | 4 | 0.08 | rowwise | ok | — | 0.2453 | 0.0041 | 0.4551 | 0.2653 | 0.2724 | 0.2182 | không | 53.2 | 2.1095 |
| `k4_lr0.32_mean` | 4 | 0.32 | mean | ok | — | 0.0894 | 0.0028 | 0.1712 | 0.1104 | 0.0944 | 0.0796 | không | 52.8 | 11.1970 |
| `k4_lr0.32_rowwise` | 4 | 0.32 | rowwise | ok | — | 0.0445 | 0.0019 | 0.0974 | 0.0443 | 0.0423 | 0.0462 | không | 53.4 | 11.5142 |
| `k16_lr0.005_mean` | 16 | 0.005 | mean | ok | — | 0.3031 | 0.0043 | 0.5457 | 0.3601 | 0.3386 | 0.2589 | có | 174.2 | 0.1210 |
| `k16_lr0.005_rowwise` | 16 | 0.005 | rowwise | ok | — | 0.3194 | 0.0044 | 0.5712 | 0.3797 | 0.3565 | 0.2730 | có | 175.1 | 0.1374 |
| `k16_lr0.02_mean` | 16 | 0.02 | mean | ok | — | 0.3098 | 0.0043 | 0.5565 | 0.3543 | 0.3399 | 0.2734 | có | 175.1 | 0.1136 |
| `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | ok | — | 0.3203 | 0.0044 | 0.5740 | 0.3796 | 0.3566 | 0.2748 | có | 199.6 | 0.1398 |
| `k16_lr0.08_mean` | 16 | 0.08 | mean | ok | — | 0.2334 | 0.0041 | 0.4278 | 0.2590 | 0.2696 | 0.1973 | không | 201.3 | 3.5756 |
| `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | ok | — | 0.2389 | 0.0041 | 0.4346 | 0.2681 | 0.2809 | 0.1972 | không | 200.0 | 4.4542 |
| `k16_lr0.32_mean` | 16 | 0.32 | mean | ok | — | 0.0865 | 0.0028 | 0.1690 | 0.0959 | 0.1007 | 0.0725 | không | 165.4 | 11.3497 |
| `k16_lr0.32_rowwise` | 16 | 0.32 | rowwise | ok | — | 0.0453 | 0.0020 | 0.0967 | 0.0446 | 0.0456 | 0.0452 | không | 164.3 | 11.4305 |
| `k1_lr0.00125_mean` (mở rộng thấp) | 1 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr0.00125_rowwise` (mở rộng thấp) | 1 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_mean` (mở rộng thấp) | 4 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k4_lr0.00125_rowwise` (mở rộng thấp) | 4 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_mean` (mở rộng thấp) | 16 | 0.00125 | mean | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k16_lr0.00125_rowwise` (mở rộng thấp) | 16 | 0.00125 | rowwise | không chạy | — | — | — | — | — | — | — | — | — | — |
| `k1_lr1.28_mean` (mở rộng cao) | 1 | 1.28 | mean | ok | — | 0.0786 | 0.0027 | 0.1545 | 0.0704 | 0.0888 | 0.0728 | không | 22.7 | 11.4149 |
| `k1_lr1.28_rowwise` (mở rộng cao) | 1 | 1.28 | rowwise | ok | — | 0.0434 | 0.0019 | 0.0940 | 0.0408 | 0.0430 | 0.0445 | không | 22.7 | 11.4283 |
| `k4_lr1.28_mean` (mở rộng cao) | 4 | 1.28 | mean | ok | — | 0.0772 | 0.0027 | 0.1503 | 0.0953 | 0.0806 | 0.0694 | không | 61.1 | 11.4844 |
| `k4_lr1.28_rowwise` (mở rộng cao) | 4 | 1.28 | rowwise | ok | — | 0.0439 | 0.0019 | 0.0987 | 0.0419 | 0.0408 | 0.0469 | không | 47.8 | 11.4888 |
| `k16_lr1.28_mean` (mở rộng cao) | 16 | 1.28 | mean | ok | — | 0.0675 | 0.0024 | 0.1382 | 0.0802 | 0.0661 | 0.0650 | không | 150.0 | 11.5474 |
| `k16_lr1.28_rowwise` (mở rộng cao) | 16 | 1.28 | rowwise | ok | — | 0.0450 | 0.0019 | 0.0998 | 0.0465 | 0.0472 | 0.0428 | không | 148.9 | 11.4867 |

## 3. Quy tắc biên (README mục 7.2)

Phía kích hoạt sau giai đoạn 1 (`SELECTED_stage1.json` → `selection_on_edge`, hoặc `SELECTED.json` nếu không mở rộng): thấp **không** /
cao **có** (chỉ `baseline` mang cờ `high`: điểm chọn giai đoạn 1 `k16_lr0.32_mean`, lr = 0.32 = lr lớn nhất của lưới đăng ký; bốn cấu hình còn lại `interior`). `extension_sides` của bảng cuối: [`high`]. Số điểm đã thêm: 30 (mỗi cấu hình 6: các điểm ở lr lớn nhất, 3 giá trị K × 2 quy tắc gộp, hoặc 3 K × 2 lr_eta với PFedRec; lr 1.28, PFedRec 6.4). sha256 `GRID_EXT.json`: `7c97e03959bce0293e936a7adcdd5352dc12c0edbcc3900625ef9e039c7667e8`. Nguồn: `SELECTED_stage1.json`, `SELECTED.json`, `GRID_EXT.json`.

| Cấu hình | Điểm chọn giai đoạn 1 | biên lr giai đoạn 1 (thấp nhất / bên trong / cao nhất) | Điểm chọn cuối | biên lr cuối | vị trí K cuối | vị trí lr_eta cuối | lựa chọn có đổi không |
|---|---|---|---|---|---|---|---|
| `baseline` | `k16_lr0.32_mean` (V = 0.2387) | cao nhất | `k1_lr1.28_rowwise` (V = 0.2504) | cao nhất (biên của dải đã mở rộng, lr 1.28) | thấp nhất (K = 1) | không áp dụng | có |
| `personalized` | `k16_lr0.08_rowwise` (V = 0.3601) | bên trong | `k16_lr0.08_rowwise` (V = 0.3601) | bên trong | cao nhất (K = 16) | không áp dụng | không |
| `pfedrec` | `k1_lr0.4_eta20` (V = 0.4037) | bên trong | `k1_lr0.4_eta20` (V = 0.4037) | bên trong | thấp nhất (K = 1) | thấp nhất (lr_eta = 20) | không |
| `adaptive_sum` | `k16_lr0.02_rowwise` (V = 0.3324) | bên trong | `k16_lr0.02_rowwise` (V = 0.3324) | bên trong | cao nhất (K = 16) | không áp dụng | không |
| `adaptive_module` | `k16_lr0.02_rowwise` (V = 0.3203) | bên trong | `k16_lr0.02_rowwise` (V = 0.3203) | bên trong | cao nhất (K = 16) | không áp dụng | không |

## 4. Đối chiếu dự đoán (README mục 9)

Quy tắc phán định: Đúng / Sai với biên 0.001 (quy ước, không phải ngưỡng nhiễu); "Không phân biệt" khi đại lượng quyết định nằm
trong ±0.001 quanh ngưỡng hoặc một điểm quyết định là `invalid_nonfinite` (trừ khi dự đoán nêu cách khác). Không viết lại dự
đoán. Cột cuối: SE ghép cặp của cặp quyết định (tính từ `VALID_RANKS.csv.gz`) khi có. Bảng quyết định theo từng dự đoán như README mục 9: D1, D2, D4b, D4 (kịch bản, Δ̄) đọc từ `TUNING_TABLE.csv` (các điểm này đều là điểm đăng ký, số giống hệt bảng giai đoạn 1); D3, D4a, D6b, D7, D8 từ `SELECTED.json` bản cuối (và `TUNING_TABLE.csv`); D5 từ `SELECTED_stage1.json` và `TUNING_TABLE_stage1.csv`; D6a từ `TUNING_TABLE.csv`.

| # | Dự đoán | Quan sát | Đúng / Sai / Không phân biệt | SE ghép cặp |
|---|---|---|---|---|
| D1 | V(c, `k1_lr0.005_mean`) < IP cho `baseline`, `adaptive_sum`, `adaptive_module` (bảng 4.1) | baseline 0.2352 (-0.0144), adaptive_sum 0.2356 (-0.0140), adaptive_module 0.2164 (-0.0332) so với IP = 0.2496; cả ba < IP − 0.001 | Đúng | 0.0016 / 0.0016 / 0.0022 |
| D2 | d(c, lr) > +0.001 ở ≥ 7/8 so sánh, không so sánh nào < −0.001 (bảng 4.2) | số thỏa 2/8; số ngược 6/8; không xác định 0/8 | Sai | bảng 4.2 |
| D3 | Personalized so với Baseline trên bảng tinh chỉnh (không phải kiểm định H2): V*(`personalized`) − V*(`baseline`) > 0.02 | 0.3601 − 0.2504 = +0.1097 (điểm chọn: `k16_lr0.08_rowwise` / `k1_lr1.28_rowwise`) | Đúng | 0.0041 |
| D4a | V*(`adaptive_sum`) − V*(`adaptive_module`) ≥ −0.003 | 0.3324 − 0.3203 = +0.0121 (cùng điểm `k16_lr0.02_rowwise`) | Đúng | 0.0037 |
| D4b | Δ̄_thấp (6 điểm lr = 0.005) > +0.003 (bảng 4.3) | +0.0009 (số cặp hợp lệ 6); < +0.003 − 0.001 | Sai | 0.0011 (SE của trung bình theo người dùng của Δ trung bình 6 cặp) |
| D4 (kịch bản) | "artefact mạnh" (> 0.003) / "artefact yếu" (\|hiệu\| ≤ 0.003) / "ngược" (< −0.003); cơ chế khi Δ̄_thấp > 0.003: Δ̄_cao so với Δ̄_thấp / 2 | kịch bản artefact mạnh (V* − V* = +0.0121); Δ̄_thấp +0.0009, Δ̄_cao +0.0383; cơ chế không xác định (Δ̄_thấp ≤ 0.003) | ghi nhận (không phán định) | 0.0037 |
| D5 | ở giai đoạn 1 không cấu hình họ BPR nào chọn lr = 0.32 hơn điểm tốt nhất có lr ≤ 0.08 quá 0.001 (bảng 4.4) | thỏa 3/4; ngược 1/4; trong biên 0/4 (`baseline` chọn `k16_lr0.32_mean`, hơn điểm tốt nhất lr ≤ 0.08 +0.0015) | Sai | 0.0006 (baseline) |
| D6a | V(`pfedrec`, `k1_lr0.1_eta80`) > 0.2796 | 0.3468 (+0.0672 so với IP + 0.03 = 0.2796) | Đúng | — (so với hằng số; SE của trung bình 0.0044) |
| D6b | V*(`pfedrec`) − V(`pfedrec`, `k1_lr0.1_eta80`) > 0.005 | 0.4037 − 0.3468 = +0.0569 (điểm chọn `k1_lr0.4_eta20`) | Đúng | 0.0034 |
| D7 | \|V*(`baseline`) − IP\| ≤ 0.03 | \|0.2504 − 0.2496\| = 0.0008 (điểm chọn `k1_lr1.28_rowwise`) | Đúng | 0.0019 (ghép cặp với ItemPop) |
| D8 | điểm chọn của cả bốn cấu hình họ BPR có K ≥ 4 (bảng 4.5) | thỏa 3/4; ngược 1/4; trong biên 0/4 (`baseline` chọn K = 1, hơn điểm tốt nhất có K ≥ 4 +0.0030) | Sai | 0.0014 (baseline) |

### 4.1. D1 theo cấu hình

| Cấu hình | V(c, `k1_lr0.005_mean`) | V − IP | SE ghép cặp với ItemPop | Phán định |
|---|---|---|---|---|
| `baseline` | 0.2352 | -0.0144 | 0.0016 | Đúng |
| `adaptive_sum` | 0.2356 | -0.0140 | 0.0016 | Đúng |
| `adaptive_module` | 0.2164 | -0.0332 | 0.0022 | Đúng |
| `personalized` (đã biết, không phán định) | 0.2348 | -0.0148 | 0.0016 | khai báo |

### 4.2. D2: d(c, lr) = V(rowwise) − V(mean), K = 1

| Cấu hình | lr | V(`mean`) | V(`rowwise`) | d | SE ghép cặp | thỏa (> +0.001) / ngược (< −0.001) / trong biên / không xác định (điểm không hợp lệ) |
|---|---|---|---|---|---|---|
| `baseline` | 0.005 | 0.2352 | 0.2268 | -0.0084 | 0.0011 | ngược |
| `baseline` | 0.02 | 0.2355 | 0.2286 | -0.0069 | 0.0011 | ngược |
| `personalized` | 0.005 | 0.2348 | 0.2249 | -0.0099 | 0.0013 | ngược |
| `personalized` | 0.02 | 0.2373 | 0.2508 | +0.0135 | 0.0022 | thỏa |
| `adaptive_sum` | 0.005 | 0.2356 | 0.2286 | -0.0070 | 0.0012 | ngược |
| `adaptive_sum` | 0.02 | 0.2333 | 0.2378 | +0.0045 | 0.0017 | thỏa |
| `adaptive_module` | 0.005 | 0.2164 | 0.2121 | -0.0043 | 0.0016 | ngược |
| `adaptive_module` | 0.02 | 0.2360 | 0.2257 | -0.0103 | 0.0017 | ngược |

### 4.3. D4: Δ(p) = V(`adaptive_sum`, p) − V(`adaptive_module`, p)

| Điểm | V(`adaptive_sum`) | V(`adaptive_module`) | Δ |
|---|---|---|---|
| `k1_lr0.005_mean` | 0.2356 | 0.2164 | +0.0192 |
| `k1_lr0.005_rowwise` | 0.2286 | 0.2121 | +0.0165 |
| `k1_lr0.02_mean` | 0.2333 | 0.2360 | -0.0027 |
| `k1_lr0.02_rowwise` | 0.2378 | 0.2257 | +0.0121 |
| `k1_lr0.08_mean` | 0.2297 | 0.1937 | +0.0360 |
| `k1_lr0.08_rowwise` | 0.2391 | 0.1524 | +0.0868 |
| `k1_lr0.32_mean` | 0.1551 | 0.0899 | +0.0652 |
| `k1_lr0.32_rowwise` | 0.0640 | 0.0418 | +0.0223 |
| `k4_lr0.005_mean` | 0.2385 | 0.2494 | -0.0109 |
| `k4_lr0.005_rowwise` | 0.2522 | 0.2514 | +0.0008 |
| `k4_lr0.02_mean` | 0.2809 | 0.2731 | +0.0078 |
| `k4_lr0.02_rowwise` | 0.3077 | 0.2740 | +0.0336 |
| `k4_lr0.08_mean` | 0.2899 | 0.2502 | +0.0397 |
| `k4_lr0.08_rowwise` | 0.2887 | 0.2453 | +0.0433 |
| `k4_lr0.32_mean` | 0.1198 | 0.0894 | +0.0304 |
| `k4_lr0.32_rowwise` | 0.0746 | 0.0445 | +0.0301 |
| `k16_lr0.005_mean` | 0.2951 | 0.3031 | -0.0079 |
| `k16_lr0.005_rowwise` | 0.3072 | 0.3194 | -0.0122 |
| `k16_lr0.02_mean` | 0.3286 | 0.3098 | +0.0187 |
| `k16_lr0.02_rowwise` | 0.3324 | 0.3203 | +0.0121 |
| `k16_lr0.08_mean` | 0.2687 | 0.2334 | +0.0354 |
| `k16_lr0.08_rowwise` | 0.2651 | 0.2389 | +0.0262 |
| `k16_lr0.32_mean` | 0.1140 | 0.0865 | +0.0275 |
| `k16_lr0.32_rowwise` | 0.0622 | 0.0453 | +0.0169 |
| **Δ̄_thấp** (6 điểm lr = 0.005; số cặp hợp lệ 6) |  |  | **+0.0009** |
| **Δ̄_cao** (12 điểm lr ∈ {0.08, 0.32}; số cặp hợp lệ 12) |  |  | **+0.0383** |
| V*(`adaptive_sum`) − V*(`adaptive_module`) |  |  | **+0.0121** |

### 4.4. D5: lr của điểm chọn giai đoạn 1 (họ BPR)

| Cấu hình | Điểm chọn giai đoạn 1 | lr | nếu lr = 0.32: V* − V tốt nhất với lr ≤ 0.08 | thỏa / ngược / trong biên |
|---|---|---|---|---|
| `baseline` | `k16_lr0.32_mean` | 0.32 | +0.0015 | ngược |
| `personalized` | `k16_lr0.08_rowwise` | 0.08 | — (lr chọn ≠ 0.32) | thỏa |
| `adaptive_sum` | `k16_lr0.02_rowwise` | 0.02 | — (lr chọn ≠ 0.32) | thỏa |
| `adaptive_module` | `k16_lr0.02_rowwise` | 0.02 | — (lr chọn ≠ 0.32) | thỏa |

### 4.5. D8: K của điểm chọn cuối (họ BPR)

| Cấu hình | Điểm chọn cuối | K | nếu K = 1: V* − V tốt nhất với K ≥ 4 | thỏa / ngược / trong biên |
|---|---|---|---|---|
| `baseline` | `k1_lr1.28_rowwise` | 1 | +0.0030 | ngược |
| `personalized` | `k16_lr0.08_rowwise` | 16 | — (K chọn ≥ 4) | thỏa |
| `adaptive_sum` | `k16_lr0.02_rowwise` | 16 | — (K chọn ≥ 4) | thỏa |
| `adaptive_module` | `k16_lr0.02_rowwise` | 16 | — (K chọn ≥ 4) | thỏa |

Ghi chú (không có ô trong mẫu): D8 đọc trên bảng **cuối** (README mục 9: "Quyết định bởi `SELECTED.json` + `TUNING_TABLE.csv`"), trong đó điểm tốt nhất có K ≥ 4 của `baseline` là `k16_lr1.28_rowwise` (điểm mở rộng) và điểm chọn là `k1_lr1.28_rowwise`. Trên bảng giai đoạn 1, điểm chọn của `baseline` (`k16_lr0.32_mean`) có K = 16 và D8 sẽ là 4/4 thỏa. Tôi áp đúng bảng đã ghi; xem mục 8 (ghi chú về quy tắc).

## 5. Chẩn đoán ngoài lưới (README mục 10)

### 5.1. Đ1 — tái lập số đã biết của `personalized/k1_lr0.005_mean`

| Nguồn | V (NDCG@10) | HR@10 | sha256 `per_user.csv` | Trùng với lần chạy lưới |
|---|---|---|---|---|
| B2 (mã trước bản sửa M6, không kỳ vọng trùng) | 0.2347009 | 0.4334 | — | không (+0.0000874; không kỳ vọng trùng) |
| B3 (mã sau bản sửa, Flower, laptop) | 0.23478831 | 0.4333 | `279ab72b3de784ceeff54a171e8f4065f8f87f7cb3a4cf797a69edac16a05a7e` | có — trùng từng byte (sha256 bằng nhau; V bằng đến 8 chữ số) |
| Lần chạy lưới | 0.23478831 | 0.4333 | `279ab72b3de784ceeff54a171e8f4065f8f87f7cb3a4cf797a69edac16a05a7e` (`RUNS_SHA256.txt`) | — |
| Lần chạy lại T8 | 0.23478831 (`per_user_csv_identical` = true) | 0.4333 | không có trong tệp đã commit (thư mục chạy lại chỉ nằm trên máy trạm); bằng sha của lần lưới theo `per_user_csv_identical` = true | có (theo `RECHECK_personalized__k1_lr0.005_mean.json`) |

Nếu phương án B và lần chạy lưới không trùng từng byte với B3: nguyên nhân — không áp dụng (phương án A). Ghi nhận: lần chạy lưới trên máy trạm (thư viện torch 2.9.1, numpy 2.2.6, python 3.13.5) vẫn trùng từng byte với B3 trên laptop; Đ1 không phải kiểm tra tin cậy.

### 5.2. Đ2 — thời gian

Σ phút thực tế = tổng `wall_clock_seconds` / 60 của các điểm theo K trong `TUNING_TABLE.csv`, mỗi cấu hình 10 điểm ở mỗi K (8 điểm đăng ký + 2 điểm mở rộng cao); trong ngoặc: trung bình phút mỗi lần chạy (để so với ước lượng README mục 12, tính theo mỗi lần chạy). Đo trên máy trạm khi 3 + 2 worker chạy song song, một luồng mỗi lần chạy; ước lượng của README đo trên laptop một lần chạy một mình.

| Phương pháp | Σ phút thực tế, K = 1 / 4 / 16 | Ước lượng README mục 12 (phút mỗi lần, K = 1 / 4 / 16; K = 16 ngoại suy) |
|---|---|---|
| baseline | 132.3 (13.2) / 329.9 (33.0) / 1180.2 (118.0) | 18 / 43.5 / 145.5 |
| personalized | 52.9 (5.3) / 114.0 (11.4) / 350.5 (35.0) | 8.4 / 17.6 / 54.5 |
| pfedrec | 103.1 (10.3) / 179.9 (18.0) / 583.6 (58.4) | 15 / 33.9 / 109.4 |
| adaptive_sum | 182.5 (18.2) / 642.3 (64.2) / 1940.6 (194.1) | 50 / 88.8 / 244.0 |
| adaptive_module | 173.0 (17.3) / 570.2 (57.0) / 1753.9 (175.4) | 50 / 88.8 / 244.0 |

Tổng giờ CPU (Σ `wall_clock_seconds` / 3600), 150 điểm: 138.1 giờ — baseline 27.4, personalized 8.6, pfedrec 14.4, adaptive_sum 46.1, adaptive_module 41.6; trong đó 120 điểm đăng ký 110.2 giờ và 30 điểm mở rộng 27.9 giờ (README mục 12 ước lượng ≈ 161.5 và ≈ 40.4 giờ). Ghi chú: mẫu có cột "Σ phút" nhưng ước lượng của README là phút mỗi lần chạy; tôi ghi cả hai (tổng, và trung bình trong ngoặc) và không so sánh thêm.

## 6. Câu báo cáo (README mục 7.6; chọn, không viết lại)

- [ ] Mọi cấu hình vượt ItemPop trên mục validation → không thêm câu. (Cả năm cấu hình có `above_itempop` = true ở điểm chọn cuối, nhưng `baseline` không phân biệt được với ItemPop — xem dòng 3 — nên câu này không được dùng một mình: README 7.4 quyết định "không phân biệt" trên hiệu ghép cặp "dù cờ là true hay false".)
- [ ] Cấu hình — không vượt → "Ở điểm tốt nhất của lưới, — không vượt mốc ItemPop trên mục validation (V* = —, IP = 0.2496)". (Không áp dụng: không cấu hình nào có điểm chọn cuối với `above_itempop` = false.)
- [x] |hiệu ghép cặp với ItemPop| < 2 × SE ở cấu hình `baseline` → "`baseline` không phân biệt được với ItemPop trên mục validation". (|0.0008| < 2 × 0.0019 = 0.0037; bốn cấu hình còn lại: hiệu ghép cặp +0.1105 / +0.1541 / +0.0828 / +0.0707 (personalized / pfedrec / adaptive_sum / adaptive_module), đều > 2 × SE.)
- [x] Điểm chọn cuối của `baseline` nằm ở biên lr cao (lr = 1.28) → "Điểm chọn của `baseline` nằm ở biên của dải tốc độ học đã mở rộng một lần; tối ưu có thể nằm ngoài dải đã thử". (Bốn cấu hình còn lại: lr `interior`.)
- [x] Điểm chọn của `personalized`, `adaptive_sum` và `adaptive_module` ở K = 16 → "Điểm chọn của `personalized` ở số epoch cục bộ lớn nhất của lưới (K = 16); K lớn hơn chưa được thử." — và tương tự, cùng câu cố định, cho `adaptive_sum` và `adaptive_module`. (`baseline` và `pfedrec` chọn K = 1: không có câu.)
- [x] Điểm chọn của PFedRec ở lr_eta = 20 → "Điểm chọn của PFedRec ở hệ số tốc độ học bảng phim nhỏ nhất của lưới (lr_eta = 20); lr_eta nhỏ hơn chưa được thử." (`k1_lr0.4_eta20`, `lr_eta` thấp nhất.)
- [ ] V*(`personalized`) < 0.3343 → "Điểm tốt nhất của lưới Personalized (V* = —) thấp hơn lần chạy thăm dò B2 ngoài lưới (K = 5, lr 0.05, gộp theo hàng: 0.3343); lần chạy đó không thuộc lưới và không được chọn." (Không áp dụng: V*(`personalized`) = 0.3601 ≥ 0.3343.)
- [ ] Một kiểm tra tin cậy hỏng (T —) → bảng không được trích; không điền mục 1–5. (Không áp dụng: T0–T10 đều ĐẠT.)

## 7. Giá trị chuyển sang đăng ký các lần chạy cuối (README mục 7.5)

Nguồn: `SELECTED.json` bản cuối → `selected.<cấu hình>.settings`, `.item_aggregation`, `.edge`, `.axes`.

| Cấu hình | `settings` | `item_aggregation` | cờ biên lr (`edge`) | vị trí K | vị trí lr_eta |
|---|---|---|---|---|---|
| `baseline` | local_epochs = 1, lr = 1.28 | `rowwise` | `high` (biên của dải mở rộng, lr 1.28) | thấp nhất (K = 1) | không áp dụng |
| `personalized` | local_epochs = 16, lr = 0.08 | `rowwise` | `interior` | cao nhất (K = 16) | không áp dụng |
| `pfedrec` | local_epochs = 1, lr = 0.4, lr_eta = 20 | `mean` | `interior` | thấp nhất (K = 1) | thấp nhất (lr_eta = 20) |
| `adaptive_sum` (chính; H1 chỉ phán định trên dòng này) | fusion_init = sum, local_epochs = 16, lr = 0.02 | `rowwise` | `interior` | cao nhất (K = 16) | không áp dụng |
| `adaptive_module` (mô tả) | fusion_init = module, local_epochs = 16, lr = 0.02 | `rowwise` | `interior` | cao nhất (K = 16) | không áp dụng |

## 8. Sai lệch so với đăng ký

| # | Mục README | Đăng ký | Thực tế | Lý do | Ảnh hưởng tới lựa chọn |
|---|---|---|---|---|---|
| 1 | 14.4 bước 0 (số worker); 12 (thời gian tường) | số worker do quy tắc bộ nhớ của wrapper (ví dụ phương án A 6 + 4); lần khởi động đầu 1 Adaptive + 6 khác (≈ 103 giờ Adaptive) | tác giả dừng lần khởi động đầu sau ≈ 46 phút và chạy lại cùng wrapper với `TUNE_ADAPTIVE_WORKERS=3 TUNE_OTHER_WORKERS=2` (3 + 2 worker) | một worker Adaptive mất ≈ 103 giờ; wrapper cho phép ghi đè số worker (README 14.4 bước 0) | không: số worker không vào kết quả (mỗi điểm một luồng, tất định, T8 đạt); 10 điểm xong ở lần đầu được giữ, điểm đang chạy chạy lại từ đầu |
| 2 | 12 (tổng giờ CPU) | ≈ 161.5 giờ (120 điểm) + ≈ 40.4 giờ (mở rộng mỗi phía), K = 16 ngoại suy | 110.2 giờ (120 điểm) + 27.9 giờ (30 điểm mở rộng cao) = 138.1 giờ trên máy trạm | ước lượng đo trên laptop (README mục 12); nguyên nhân của chênh lệch không được kiểm | không |
| 3 | 8 (T0, "tại commit đăng ký") | T0 chạy tại commit đăng ký `5a91cac` | T0 chạy lại ở HEAD (17/12/2026); các tệp được kiểm không khác commit đăng ký (`git diff 5a91cac HEAD` rỗng trên các đường dẫn đó) | yêu cầu của người điều phối; kiểm thử dùng dữ liệu tổng hợp | không |
| 4 | 14.4 bước 5; 14.5 | dòng cuối `[OK]` / `[CHECK]` của wrapper | không được chụp (phiên tmux đóng khi wrapper kết thúc); đọc từ bốn `RECHECK_*.json`: cả bốn đều true | — | không |
| 5 | 8 (T2) | kiểm `targets == "valid"` ở mọi điểm | `results.json` từng điểm không được commit nên không đọc trực tiếp; dựa vào `collect` của công cụ (từ chối nếu sai) và việc `TUNING_TABLE.csv` không có cột `test_*` | `runs/<cấu hình>/<điểm>/` chỉ ở máy trạm (git-ignore, README mục 11) | không |
| 6 | 0.3 (điểm chạy lại sau khi dừng) | mỗi lần khởi động lại ghi ngày, bước, lỗi, điểm chạy lại | không liệt kê được điểm chạy lại và số dòng `[tuning] started` của từng điểm: nhật ký từng điểm không được commit | nhật ký từng điểm chỉ ở máy trạm | không |

Ghi chú về các chỗ quy tắc README cần đọc theo chữ (không có ô trong mẫu; xem thêm báo cáo của người điền):
- D8 (`baseline`): README mục 9 ghi bảng quyết định là `SELECTED.json` + `TUNING_TABLE.csv` (bản cuối). Đọc theo chữ, điểm chọn cuối của `baseline` là `k1_lr1.28_rowwise` (K = 1), hơn điểm tốt nhất có K ≥ 4 (`k16_lr1.28_rowwise`) +0.0030 > 0.001 → "ngược" → D8 Sai. Ở bảng giai đoạn 1, điểm chọn có K = 16 và D8 sẽ Đúng; README không nói D8 dùng bảng giai đoạn 1 (khác D5).
- D4a: README viết "≥ −0.003" kèm biên 0.001 ở mục 9 chung; hiệu quan sát +0.0121 cách xa ngưỡng nên cách áp biên không đổi phán định. Tương tự D3 (+0.1097 so với 0.02), D6a, D6b, D7.
- D4b: Δ̄_thấp = +0.0009 < 0.003 − 0.001 → Sai theo quy tắc chung ("chiều ngược lại thỏa với biên 0.001" được đọc là Δ̄_thấp < +0.002). Cơ chế của D4 "không xác định" vì Δ̄_thấp ≤ 0.003 (đúng như mẫu quy định); Δ̄_cao vẫn được ghi.
- D6a: ngưỡng ghi "0.2796" trong dự đoán và mẫu; dùng IP + 0.03 = 0.27960448 (không đổi phán định).
- Mục 7.6: điểm chọn cuối của `baseline` ở biên lr cao của dải đã mở rộng và không phân biệt được với ItemPop; cả hai câu cố định được chọn (mục 6). Dòng "mọi cấu hình vượt ItemPop → không thêm câu" không dùng vì `baseline` có `above_itempop` = true nhưng 7.4 quyết định "không phân biệt" trên hiệu ghép cặp.

Người điền: results-analyst (Claude) | Kiểm tra lại: — (chờ numbers-auditor) | Ngày: 17/12/2026 | Commit kết quả: `8796f52` (merge `8db0f14`)
