# Kết quả các lần chạy cuối — giao thức v2, 5 cấu hình × 3 seed, mục test

**Trạng thái: ĐÃ ĐIỀN (2026-12-18), CHỜ PHẢN BIỆN** (methodology-critic + numbers-auditor; README 14.6 bước 4). Điền theo `README.md` phiên bản 1.2 (`REG` = `0eca653`); mẫu tạo cùng README phiên bản 1.0, sửa cùng phiên
bản 1.1 (sau phản biện, 15/12/2026) và 1.2 (công cụ đã xây, 16/12/2026); mẫu và README cùng phiên bản, không lệch. Không thêm chỉ số, ô hay tiêu chí sau khi xem số liệu; ô
nào không có trong mẫu thì không báo cáo. Cả 15 mục đã được phân loại (07:56:43 +07, 2026-12-18) và các tệp chứa số test đã được
commit trong một commit (`348f6c2`, 07:56:56 +07) trước khi bất kỳ ô nào được điền (README mục 7.11).
Số liệu: tệp đã commit tại HEAD `348f6c2`; `analyse` chạy 2026-12-18 15:45 +07 (thoát 0). Mọi số test và phán định lấy từ `analysis/`; mọi kiểm tra tin cậy tính lại được từ các tệp đã commit: tổ tiên và thời điểm đẩy (`git merge-base --is-ancestor`, lịch sử hoạt động của kho), `git diff --quiet <commit> <commit> -- CODE_PATHS` / `BOUND_PATHS`, hash mục 5–9 (`v2_final.readme_rules`), `sha256sum -c runs/RUNS_SHA256.txt`, `v2_final.py plan` rồi `cmp` với `PLAN.json`, `v2_final.py analyse`.
Nguồn số: `PLAN.json`, `QUEUE.json` (mỗi lần khởi động), `runs/<cấu hình>/seed<S>/{RUN.json, CROSSCHECK.json, flower/…/results.json,
flower/…/per_user.csv, lean/results.json, lean/per_user.csv, lean.aborted.*/…}`, `superseded/runs/…`, `GATE_WORKSTATION/*/GATE.json`
(và `GATE_WORKSTATION/superseded/…`), `analysis/{MAIN_TABLE.csv, COMPARISONS.csv, PER_USER_MEAN.csv.gz, LEARNING_CURVES.csv,
ANALYSIS.json}`, `runs/RUNS_SHA256.txt`, `MANIFEST.sha256` của từng mục trên ổ lưu trữ, nhật ký của wrapper và hàng đợi
(`wrapper.log`, `runs/queue_crash.log`), lịch sử hoạt động (push) của kho trên GitHub. Các mục có ghi "(chỉ khi GVHD đồng ý)" là văn bản có thể vào luận văn: không thuật ngữ hạ tầng.
Một so sánh đơn lẻ dùng "không kết luận"; chỉ H1 toàn thể dùng "không phân định".

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Ngày giờ bắt đầu mục 1 / phân loại xong mục 15 / commit các tệp chứa số test (nhật ký wrapper, `git log`) | 2026-12-17 15:46:41 +07 (`RUN.json` mục 1, `created_at`; hàng đợi khởi động 15:32:42, bốn cổng chạy 15:32–15:46) / 2026-12-18 07:56:43 +07 (`RUN.json` mục 15, `classified_at`) / `348f6c2`, 2026-12-18 07:56:56 +07 (`git log`; `ANALYSIS.json` → `test_files_added_in`: một commit, 90 tệp). Nhật ký wrapper không được commit (git bỏ qua); thời điểm khởi động và kết thúc hàng đợi (15:32:42 – 07:57:01) theo terminal, do điều phối cung cấp |
| Máy (`environment.hostname`, một giá trị cho 30 lần chạy và bốn cổng); số lõi; bộ nhớ (`QUEUE.json`) | `bes-aimachine-02` ; 32 lõi ; 62.5 GB tổng (54.7 GB khả dụng lúc khởi động) |
| `REG` (phiên bản có hiệu lực khi mục 1 bắt đầu) / phiên bản README | `0eca653` (`0eca65346b41db56e720dbc00dc56f21286ef679`) / 1.2 (cộng dòng mục 15 ngày 2026-12-17 và 2026-12-18; mục 5–9 không đổi) |
| `readme_rules_sha256` (`PLAN.json`) / mục 5–9 tại `REG_RUN` của mục 1 và tại HEAD khi chạy `analyse` có cùng hash? (phải: có) / sai lệch mục 5–9 ghi trong `QUEUE.json` (`checks.K0`; phải: không có) | `0fb8d6fee17fb9113862061157e110f092326094f42c1dba55d881f3f28b3041` / có (tính lại: tại `REG` = `0eca653`, tại `REG_RUN` = `3af9eef` và tại HEAD `348f6c2`, cùng hash; `analyse`: K0 pass) / không có (`QUEUE.json` → `checks.K0` = "pass") |
| `S_ADD` (commit đầu tiên thêm `tuning_seed7/runs/SELECTED.json`) | `8796f520e2bb26ba620212ca1bb8d5e34dfa005d` (2026-12-17 04:18:31 +07) |
| K0 (a): `S_ADD` là tổ tiên của `REG`? (phải: không) / `REG` là tổ tiên của `REG_RUN` của mục 1? (phải: có) | không (`git merge-base --is-ancestor`, mã 1) / có (mã 0) |
| K0 (a): mọi commit đã đổi mục 5–9 của README trước mục 1 (mã; `S_ADD` là tổ tiên?) | `69e2e87` (v1.0), `43bbd8a` (v1.1), `0eca653` (v1.2) — ba commit cho ba hash mục 5–9: `69e2e87` = `03f13c7f…`, `43bbd8a` = `43b274ef…` (`e62b572` giữ `43b274ef…`), `0eca653` = `0fb8d6fe…` (`d95db53`, `3af9eef` giữ `0fb8d6fe…`); `S_ADD` là tổ tiên của từng cái: không (cả ba) |
| K0 (b): thời điểm đẩy lên `origin/registration/v2-final-runs` của `69e2e87`, của v1.1 và của mọi commit trên / thời điểm `S_ADD` lên `origin/feat/clean-retraining-campaign` (lịch sử hoạt động của kho) | `69e2e87`: 2026-12-15 13:38:35 UTC (tạo nhánh); `43bbd8a` (cùng lần đẩy với `e62b572`): 2026-12-15 13:56:31 UTC; `0eca653` (cùng lần đẩy với `d95db53`): 2026-12-15 17:07:33 UTC; cả ba có trên nhánh (`git merge-base --is-ancestor` → 0) / `8796f52`: 2026-12-16 21:18:35 UTC. Mọi lần đẩy của mục 5–9 trước `S_ADD`. Lịch sử hoạt động chỉ có `push` và `branch_creation`, mỗi `before` = `after` của lần trước (không rebase) |
| `REG_RUN` theo mục (giá trị khác nhau trong 15 `RUN.json`; mỗi giá trị không khác nhau ở `BOUND_PATHS`?) | một giá trị cho cả 15 mục: `3af9eef86c0abfceb0c455b3784d15912dd6f140`; `git log -1 -- BOUND_PATHS` tính lại = `3af9eef`; `git_commit` của các lần chạy là commit kết quả đứng trước mỗi mục (15 commit khác nhau, từ `6a87dbd` (mục 1) đến `5ec547e` (mục 15)); `git diff --quiet 3af9eef <commit> -- BOUND_PATHS` đúng ở cả 15, và ở HEAD |
| sha256 `SELECTED.json` / sha256 `PLAN.json` | `dbb52e602fc33f759b6b6f8daecab2ca542455e501a1e92a9dfa56a11edb6dff` / `7b15756762fda55aedafb30d91c4a7eb85720957f994b982187d45fec07b36b2` |
| `grid_sha256` trong `SELECTED.json`; `extension_sides` | `7c97e03959bce0293e936a7adcdd5352dc12c0edbcc3900625ef9e039c7667e8` ; ['high'] (`selection_on_edge`: thấp = False, cao = True) |
| `bundle_contract` (phải = `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`) | `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd` (`ANALYSIS.json`; K8 pass) |
| `source_sha256` của lần chạy lean theo phương pháp / `SELECTED.json` → `provenance.source_sha256` | baseline 6abb0fa35e544e23… / 6abb0fa35e544e23…; personalized 7a499740cee93de7… / 7a499740cee93de7…; pfedrec 0125ba392c9e9bb0… / 0125ba392c9e9bb0…; adaptive 9ac4559c580ce590… / 9ac4559c580ce590… (bằng nhau ở cả bốn; cả `adaptive_sum` và `adaptive_module` cùng giá trị) |
| `source_sha256` của lần chạy Flower theo phương pháp | baseline 5feae122aabe11db…; personalized da14a7f60c239767…; pfedrec c1796dc1f31cafc8…; adaptive 11b4460f0d1a97b1… (một giá trị mỗi phương pháp ở cả 15 lần chạy) |
| `torch_version` / `numpy_version` / `python_version`; `flwr_version` / `ray_version` (`results.json`); pandas / wandb / scipy (`versions` của `QUEUE.json` và `RUN.json`) | 2.9.1+cu128 / 2.2.6 / 3.13.5; 1.24.0 / 2.51.1; 2.3.3 / 0.23.1 / 1.16.2 |
| So với `provenance` của tinh chỉnh (máy, torch, numpy, python): giống / khác (khai báo, không dừng; K10) | giống ở cả bốn: `bes-aimachine-02`, 2.9.1+cu128, 2.2.6, 3.13.5 (pandas, wandb, scipy, flwr, ray không có trong `provenance` của tinh chỉnh) |
| `torch_threads`; luồng client và `message-timeout` trong `transport`; W&B project / entity | 1 ; 1 / 1800.0 s (`results.json` → `transport`: `client_threads` = 1, `message_timeout` = 1800.0 ở cả 15 lần chạy Flower) ; `federated-cf-protocol-v2` / `vinh-federated-learning` (theo `flower_run_config` của `PLAN.json`, đúng lệnh hàng đợi chạy; K2) |
| `tool_sha256` / `gate_stats_sha256` (`ANALYSIS.json`); thời điểm chạy `analyse`; scipy / numpy khi phân tích | `e875ad61809c34edeb85c91265a9dae20788b2b0ca8d342d7d285fe510fa3681` / `0ea2e0caf46ea0c0a552ca84fe6a2ee0679ba7ed811801e6440a0e60f950c738` (bằng giá trị đang chạy) ; 2026-12-18T15:45:01+0700 ; 1.18.1 / 2.4.1 (laptop) |
| ItemPop test, danh sách v2, tái lập: NDCG@10 / HR@10 (phải = 0.2397 / 0.4444 làm tròn 4 chữ số) | 0.2397 / 0.4444 |
| ItemPop validation tái lập: NDCG@10 / HR@10 (phải = 0.24960448 / 0.461093) | 0.24960448 / 0.461093 |
| Tổng thời gian tường: Flower (Σ `wall_clock_seconds`) / lean / cả hàng đợi | 19344.1 s (5.37 giờ) / 57051.1 s (15.85 giờ) / 59059 s (16 giờ 24 phút 19 giây; 2026-12-17 15:32:42 – 2026-12-18 07:57:01, kể cả bốn cổng, theo terminal) |
| Số mục: (a) hợp lệ / (b) phân kỳ / (c) hủy do hạ tầng — tổng số lần thử / thay bằng lean / (d) lệch / (e) lean bị hủy / (f) cả hai bị hủy | 15 / 0 / 0 (30 lần thử = 15 Flower + 15 lean, mỗi đường một lần) / 0 / 0 / 0 / 0 |
| Số kiểm thử qua ở tiền kiểm trên laptop (README 14.2): bốn module / runner / `federated-v2` / `test_v2_final.py` (98) / `test_v2_final_queue.py` (121) / `test_v2_equivalence_gate.py` (20); ba ca chậm có chạy không; `bash -n` của wrapper | trước bàn giao: không chạy (chỉ dựng lại `PLAN.json` hai lần, trùng từng byte; K0 / K3 / K11 qua các hàm của hàng đợi; kiểm khóa cấu hình của kế hoạch; lần qua cuối cùng trước đó theo thông điệp commit `5a91cac` (module, runner), `acb2ca5` (`federated-v2`), `659b46e` (ba tệp công cụ: 98 / 121 / 20)) / sau khi chạy (HEAD `348f6c2`, 2026-12-18 15:58–16:02 +07, đúng lệnh README 14.2, `FEDREC_SKIP_SLOW=1` cho mọi bộ; `git diff --quiet 3af9eef HEAD` sạch trên mã, kiểm thử và wrapper): bốn module 9 / 11 / 12 / 21 qua; runner (`test_v2_server.py` + `test_v2_tuning.py`) 65 qua; `federated-v2` 52 qua; ba tệp công cụ 236 qua, 3 bỏ qua (98 + 121 + 20 = 239; số theo từng tệp không tách); ba ca chậm (chạy Flower thật): bỏ qua, không chạy; `bash -n` của wrapper: ok. Nhật ký không được commit; đếm tái lập bằng lệnh README 14.2 (mục 13, dòng 1) |
| Trạng thái riêng và trạng thái chung: hành động theo mục (`private_state.action`: lưu trữ / giữ / lưu trữ hỏng), nơi lưu trữ, tổng dung lượng; `MANIFEST.sha256` của 15 mục khớp (`sha256sum -c`) | `archived` ở cả 15 mục, `private_state.complete` = true (6040/6040 tệp) ; `/mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/<cấu hình>/seed<S>` ; 30696276300 byte (30.70 GB; `RUN.json` → `private_state.bytes`, 92 700 tệp) ; `manifest_sha256` ghi trong từng `RUN.json` ; `sha256sum -c --quiet MANIFEST.sha256` trong thư mục lưu trữ của từng mục trên máy trạm: 15/15 khớp (tác giả chạy; kết quả dán cho điều phối ngày 2026-12-21; mục 13, dòng 2) |
| Mục đã dừng rồi làm lại (`superseded/runs/…`: mục, chữ, dòng mục 15 ghi nguyên nhân) / cổng bị thay (`GATE_WORKSTATION/superseded/…`: cổng, lý do) | không có (không thư mục `superseded/` nào, ở `runs/` hay `GATE_WORKSTATION/`) / không có |
| Lần dừng của hàng đợi không phải phân loại (README 7.7: môi trường, K10, K11, K13, K17; mã 1 / 2 / 3 / 130, ngày, lý do) | không có: hàng đợi khởi động một lần (`QUEUE.json` chỉ có một commit, `6a87dbd`; không `queue_crash.log` được theo dõi), không lần thử nào `interrupted` / `timed_out`, mã thoát 0 ở cả 30 lần thử; terminal kết thúc "[final] [DONE] 15/15 classified" và "[final] [OK] queue finished …" (theo điều phối) |
| **Ai đã thấy số test nào trước khi việc phân loại hoàn tất** (người, số, kênh, thời điểm; "không ai" nếu không). Ghi cả: thông báo cuối W&B của **mọi** lần chạy (kể cả bốn lần chạy Flower của cổng thứ tư) hiển thị NDCG@10 và HR@10 **validation** ở vòng cuối của toàn bộ người dùng và của người dùng sparse — một đại diện gần của kết quả test; đã đăng ký (quyết định 7, README 7.11); ai đã đọc các thông báo đó, khi nào | mốc thời gian: trước 2026-12-18 07:56:56 +07 (mục 15 phân loại lúc 07:56:43; commit các tệp chứa số test lúc 07:56:56). (1) Người chạy phân tích (điều phối, trên laptop, không truy cập máy trạm): không thấy số test nào của các lần chạy này trước khi `analyse` đăng ký chạy trên laptop khoảng 15:45 (+07) ngày 2026-12-18, sau `git pull`; nguồn: lời khai của điều phối, 18/12/2026. (2) Tác giả: trong lúc hàng đợi chạy đã dán bốn đoạn trích nhật ký terminal của hàng đợi cho điều phối (ba đoạn ngày 2026-12-17, một đoạn sau khi kết thúc ngày 2026-12-18); chỉ chứa dòng trạng thái (mục, lần thử, trạng thái, phân loại, lưu trữ), không có số nào. (3) Tác giả (lời khai ngày 2026-12-21): **có** đọc thông báo và bảng W&B trong lúc hàng đợi chạy — số validation vòng cuối của các lần chạy (một đại diện gần của kết quả test; kênh và việc hiển thị đã đăng ký, README 7.11). (4) Có ai mở `results.json`, `per_user.csv` hay `*.log` trên máy trạm trước mốc đó hay không — tác giả (2026-12-21), nguyên văn: "không chắc, có chắc chỉ là tôi thôi" (cách đọc của điều phối: tác giả không chắc mình có mở hay không; nếu có người mở thì chỉ là tác giả) → **không xác định**: không loại trừ được việc tác giả đã thấy một số test trước mốc đó (mục 13, dòng 3). Các tệp đã nằm trên đĩa máy trạm từ khi mỗi mục xong; git chỉ chứng minh không commit nào trước `348f6c2` chứa số test. Số validation của tinh chỉnh đã được biết từ 2026-12-17 |

### 0.1. Kiểm tra tin cậy (README mục 8)

| # | Điều kiện | Quan sát | ĐẠT / HỎNG |
|---|---|---|---|
| K0 | (a) `S_ADD` không là tổ tiên của `REG` và của mọi commit đổi mục 5–9 trước mục 1; `REG` là tổ tiên của `REG_RUN`; (b) các commit đó có trên `origin/registration/v2-final-runs`, được đẩy trước `S_ADD`; (c) không rebase; (d) mục 5–9 tại `REG`, tại `REG_RUN` của mục 1 và tại HEAD khi chạy `analyse` có hash = `readme_rules_sha256` của `PLAN.json` (`plan`, hàng đợi, `analyse` đã từ chối nếu không) | Quan sát: (a) `S_ADD` = `8796f52` không là tổ tiên của `REG` = `0eca653` và của `69e2e87`, `43bbd8a` (các commit đổi mục 5–9); `REG` là tổ tiên của `REG_RUN` = `3af9eef`; (b) cả ba có trên `origin/registration/v2-final-runs`, đẩy 2026-12-15 (13:38, 13:56, 17:07 UTC) trước `S_ADD` (2026-12-16 21:18 UTC); (c) chuỗi `before`→`after` của nhánh đăng ký liên tục, không `force_push`; (d) hash mục 5–9 = `0fb8d6fe…3041` tại `REG`, `REG_RUN`, HEAD. Công cụ: `ANALYSIS.json` K0 = "pass (README sections 5-9 at item 1's REG_RUN = at REG)"; `QUEUE.json` K0 = "pass" | ĐẠT |
| K1 | README tinh chỉnh `ĐÃ CHẠY`; T0–T10 của `tuning_seed7/RESULT.md` đều ĐẠT; `SELECTED.json` đã commit; mọi cấu hình có điểm hợp lệ | README tinh chỉnh `ĐÃ CHẠY` (dòng 3); `tuning_seed7/RESULT.md`: T0–T10 đều ĐẠT; `SELECTED.json` đã commit (`8796f52`); `valid_points` = 30, `invalid_points` = 0 ở cả năm cấu hình | ĐẠT |
| K2 | `PLAN.json` dựng lại trùng từng byte; 15 mục đúng thứ tự; `hparams` / `item_aggregation` = `SELECTED.json`; `selected_sha256` đúng; `wandb-entity` đúng; lệnh Flower và lean của mọi mục = lệnh `v2_final.py` dựng (hàng đợi đã từ chối nếu không) | `v2_final.py plan --registration 0eca653` chạy lại từ `SELECTED.json` và `TUNING_TABLE.csv` đã commit cho `PLAN.json` trùng từng byte (`cmp`); 15 mục đúng thứ tự mục 4; `selected_sha256` = sha256 của `SELECTED.json` (`dbb52e60…6dff`); `wandb-entity` = `vinh-federated-learning` trong 15 `flower_run_config`; hàng đợi bước 0 đã chạy (`QUEUE.json`: `K0`, `K3`, `K4`, `K11` pass) | ĐẠT |
| K3 | `git diff 5a91cac REG_RUN -- CODE_PATHS` rỗng; `source_sha256` của lean = `provenance.source_sha256` của tinh chỉnh | `git diff --quiet 5a91cac 3af9eef -- CODE_PATHS` đúng (rỗng; cũng đúng đến HEAD); `source_sha256` của 15 lần chạy lean = `provenance.source_sha256[<method>]` ở cả bốn phương pháp | ĐẠT |
| K4 | bốn cổng trên máy trạm `passed = true`, ≥ 5 người dùng tham gia hơn một lần, cùng máy, commit không khác `REG_RUN` ở `BOUND_PATHS`, đúng thiết lập đăng ký, `save_states` đúng từng phía (cổng thứ tư: Flower `all`), chỉ validation, cây sạch (bảng 0.2) | bốn cổng `passed = true` (bảng 0.2); mỗi phương pháp 12 người dùng tham gia hơn một lần (≥ 5); một máy `bes-aimachine-02`; `git_commit` của cổng = `3af9eef` = `REG_RUN`, `git_dirty` = false; đúng thiết lập (seed 38, 3 vòng, 2% client, `min_repeats` 5, `--set` / `--flower-config` như bảng 0.2); `save_states`: lean `none`, Flower `none` (ba cổng đầu) và `all` (cổng thứ tư); `targets` = valid, không khóa `test_` nào; `status` = ok; không thư mục `superseded/` | ĐẠT |
| K5 | cấu hình của 30 lần chạy đúng PLAN và giao thức; `hparams` Flower = lean = dòng điểm chọn của `TUNING_TABLE.csv` (`tuning_hparams` của `PLAN.json`) | `ANALYSIS.json`: K5 = "pass"; người phân tích: `config` Flower: `save_states` = all, `transport` = flower, lean `none`; `hparams` Flower = lean (cả 15 `compare`) | ĐẠT |
| K6 | phân loại (a)–(f) khớp các `results.json`; ≤ 3 lần thử mỗi đường; không mục (d) nào còn mở; mỗi thay thế bằng lean có đúng ba lần Flower bị hủy, không mang dấu hiệu tất định của README mục 3 điểm 4 (cả ba đã tạo thư mục và cùng một vòng lưu cao nhất) | `ANALYSIS.json`: K6 = "pass"; `RUN.json`: 15 mục loại (a), mỗi đường đúng một lần thử, `results_status` = ok, không thay bằng lean, không mục (b)–(f) | ĐẠT |
| K7 | `per_user.csv` (cả hai đường): 6040 dòng, 8 cột, `user_idx` 0…6039, không thiếu, nhóm 809 / 2322 / 2909; `summary` = tính lại | `ANALYSIS.json`: K7 = "pass"; người phân tích tính lại bảng chính (120 dòng) và 36 dòng ràng buộc / mô tả của `COMPARISONS.csv` (d̄, SE_ng, s_D, [L, U], D_s) từ `per_user.csv` của 15 lần chạy Flower: 0 lệch (≤ 1e-9) | ĐẠT |
| K8 | `bundle_contract` của mọi `results.json` và `.meta.json` đúng | `ANALYSIS.json`: K8 = "pass"; `bundle_contract` = `84c2ce45…8c64dd` | ĐẠT |
| K9 | 604 client × 100 vòng; sha256 chọn client = giá trị đăng ký của seed; `never_sampled_users = []`; 100 loss hữu hạn; 20 dòng `in_loop` | cả 15 lần chạy Flower và lean: 100 danh sách × 604 người dùng khác nhau; sha256 chọn client = giá trị của seed ở README 2.2.1 (42: `6c03de4e…`, 43: `1548e4fb…`, 44: `2171b92b…`); `never_sampled_users` = []; `train_loss_per_round` 100 giá trị hữu hạn; `in_loop` 20 dòng | ĐẠT |
| K10 | một máy; một bộ thư viện (kể cả pandas, wandb, scipy của `versions`); một `flwr_version` / `ray_version`; một luồng; `message-timeout` = 1800; so với tinh chỉnh được ghi | một `hostname` (`bes-aimachine-02`) cho cả 30 lần chạy và bốn cổng; torch 2.9.1+cu128, numpy 2.2.6, python 3.13.5 mỗi cái một giá trị; flwr 1.24.0 / ray 2.51.1 ở 15 lần chạy Flower (và ở bốn cổng); `torch_threads` = 1; luồng client = 1; `message-timeout` = 1800; `versions` giống nhau ở 15 `RUN.json` và `QUEUE.json`. So với `provenance` của tinh chỉnh: giống (máy, torch, numpy, python) | ĐẠT |
| K11 | `git_dirty` = false mọi lần chạy; `git_commit` = `REG_RUN` của mục hoặc không khác ở `BOUND_PATHS` (danh sách v1.2); một `source_sha256` mỗi phương pháp mỗi đường (`run_environment` của từng lần thử) | `git_dirty` = false ở 30 lần chạy và 30 lần thử; `git_commit` là commit kết quả đứng trước mỗi mục (15 giá trị), không khác `REG_RUN` = `3af9eef` ở `BOUND_PATHS` (`git diff --quiet`, 15/15); `git status` sạch ở `BOUND_PATHS`; một `source_sha256` mỗi phương pháp mỗi đường (bảng 0) | ĐẠT |
| K12 | 15 `CROSSCHECK.json` có `identical = true` (trừ mục thay bằng lean); không `crosscheck_error`; `compare` chạy lại trên laptop từ các tệp đã commit cho cùng kết quả | `ANALYSIS.json`: K12 = "pass (compare re-run on the committed files of every item (a))"; người phân tích chạy lại `compare` (`v2_equivalence_gate.py`, `min_repeats` = 5) trên các tệp đã commit: 15/15 `identical` = true, `per_user_csv_identical` = true, 6038 người dùng tham gia hơn một lần; `CROSSCHECK.json`: 15/15 `identical` = true, không `crosscheck_error` | ĐẠT |
| K13 | dung lượng trống (GB = 10⁹ byte) trước mỗi mục và mỗi lần thử ≥ ngưỡng; 6040 tệp trạng thái riêng mỗi mục hợp lệ (`private_state.complete`); `MANIFEST.sha256` được kiểm trước khi thay bản gốc bằng liên kết; mọi lần hết thời gian được ghi, không tiến trình mồ côi (`leftover_processes` rỗng) | `free_gb_before` nhỏ nhất 192.5 GB (ngưỡng 10 GB cho Adaptive, 3 GB còn lại); 15/15 `private_state.complete` = true (6040/6040 tệp `user_<u>.pt`); không khóa `problems` (chỉ được ghi khi lỗi); `action = archived` chỉ được ghi sau khi mọi bản sao được đọc lại và khớp manifest (`scripts/thesis/v2_final_queue.py`, hàm lưu trữ); `manifest_sha256` ghi trong `RUN.json`; không lần hết thời gian (`timed_out` = false), `leftover_processes` rỗng ở 30 lần thử. `sha256sum -c MANIFEST.sha256` của 15 mục trên máy trạm: 15/15 khớp (tác giả chạy, 2026-12-21; mục 13, dòng 2) | ĐẠT |
| K14 | ItemPop test và validation tái lập đúng (bảng 0) | `ANALYSIS.json`: K14 = "pass"; test 0.2397 / 0.4444, validation 0.24960448 / 0.461093 (bảng 0) | ĐẠT |
| K15 | 15 mục có phân loại, đúng thứ tự; một `results.json` mỗi thư mục lần chạy; `results.json`, `per_user.csv`, `.meta.json`, `CROSSCHECK.json` ở đường dẫn cuối không bao giờ bị sửa sau khi thêm (bản cũ của mục làm lại nằm dưới `superseded/`); `RUNS_SHA256.txt` khớp | 15 mục có phân loại; `created_at` tăng theo đúng thứ tự mục 4 (15:46:41 → 2026-12-18 05:41:44); mỗi thư mục `flower/<method>/<run_id>/` có đúng một `results.json` (15 thư mục); 90 tệp chứa số test thêm đúng một lần ở `348f6c2`, `git log --diff-filter=M` rỗng cho `results.json`, `per_user.csv`, `per_user.csv.meta.json`, `CROSSCHECK.json`; `sha256sum -c RUNS_SHA256.txt`: 120/120 OK | ĐẠT |
| K16 | `v2_final.py` và `gate_stats.py` commit trước mục 1; `tool_sha256` = `tool_sha256_running`, `gate_stats_sha256` = `gate_stats_sha256_running`; mọi thay đổi mục 5–8 hoặc công cụ sau mục 1 được ghi, kết quả theo bản gốc báo cáo trước | `ANALYSIS.json`: K16 = "pass (v2_final.py and gate_stats.py at item 1's REG_RUN are the running files)"; `tool_sha256` = `tool_sha256_running` = `e875ad61…3681`, `gate_stats_sha256` = running = `0ea2e0ca…c738`; `tool_commit` = `3af9eef` (`REG_RUN` của mục 1); không thay đổi mục 5–8 hay công cụ sau mục 1 (`git diff 3af9eef HEAD -- BOUND_PATHS` rỗng; hash mục 5–9 không đổi) | ĐẠT |
| K17 | trước khi phân loại xong, các commit của hàng đợi chỉ chứa `RUN.json`, `CROSSCHECK.json`, `QUEUE.json`, tệp cổng (và các lần chuyển sang `superseded/`); các tệp chứa số test (kể cả `lean.aborted.*`, `superseded/runs/`) trong một commit sau đó (`test_files_added_in` của `ANALYSIS.json` có đúng một commit); không khóa "test" trong `RUN.json` / `CROSSCHECK.json`; không nhật ký nào được git theo dõi; `analyse` chạy sau commit đó; dòng "ai đã thấy số test nào" được điền | `ANALYSIS.json`: K17 = "pass (15 items classified; files holding test numbers committed in one commit; no test key in RUN.json / CROSSCHECK.json; no tracked log)"; người phân tích: các commit của hàng đợi trước `348f6c2` chỉ chứa `RUN.json`, `CROSSCHECK.json`, `QUEUE.json` và tệp cổng (45 `RUN.json`, 15 `CROSSCHECK.json`; commit `6a87dbd`: `QUEUE.json`, `GATE.json` + `results.json` của cổng, chỉ validation); `test_files_added_in` có đúng một commit (`348f6c2`, 90 tệp); không khóa chứa "test" trong `RUN.json`, `CROSSCHECK.json`, `QUEUE.json`; không `*.log`, `*.pt`, `*.npz` nào được theo dõi; `analyse` chạy 15:45 sau commit 07:56; mã của `federated-v2` ở `REG_RUN` có thay đổi "chỉ validation": `git diff --quiet acb2ca5 3af9eef -- federated-v2` sạch; kiểm thử của ứng dụng qua ở `acb2ca5` (thông điệp commit) và 52 qua lại sau khi chạy (§13 dòng 1); dòng "ai đã thấy" điền theo lời khai của điều phối (2026-12-18) và của tác giả (2026-12-21) (bảng 0, §13 dòng 3) | ĐẠT (phần commit; kiểm bằng git); dòng "ai đã thấy": đã điền theo lời khai — tác giả đã xem số validation qua W&B (đã đăng ký); việc tác giả mở tệp chứa số test trước khi phân loại xong: **không xác định** (sai lệch, §13 dòng 3) |

Kết luận: K0–K16 ĐẠT; K17 ĐẠT ở phần commit (kiểm bằng git). Dòng "ai đã thấy" được điền ngày 2026-12-21: không loại trừ được việc tác giả đã mở một tệp chứa số test trên máy trạm trước khi phân loại xong (không xác định; sai lệch, §13 dòng 3). Trong khoảng đó không quyết định nào được đưa ra (hàng đợi khởi động một lần, 15/15 mục loại (a) ngay lần thử đầu, đúng thứ tự đăng ký) và quy tắc mục 5–9 đã khoá bằng hash từ trước bảng tinh chỉnh. Không kiểm tra nào hỏng, nên các bảng kết quả được điền.

### 0.2. Cổng tương đương trên máy trạm (K4)

| Cổng | phương pháp | `identical` | `per_user_csv_identical` | khóa khác nhau | người dùng tham gia hơn một lần | `hostname` / `git_commit` |
|---|---|---|---|---|---|---|
| `default` | baseline | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `default` | personalized | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `default` | pfedrec | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `default` | adaptive | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `adaptive_sum` (`fusion_init=sum`) | adaptive | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `rowwise` (K = 2, lr 0.05) | baseline | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `rowwise` | personalized | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `rowwise` | pfedrec | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `rowwise` | adaptive | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `final_keys` (lưu trạng thái mỗi vòng, W&B bật) | baseline | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `final_keys` | personalized | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `final_keys` | pfedrec | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |
| `final_keys` | adaptive | true | true | 0 | 12 | `bes-aimachine-02` / `3af9eef` |

Cả bốn `GATE.json` có `passed` = true; `flwr_version` 1.24.0, `ray_version` 2.51.1 ở các lần chạy Flower của cổng (trùng `QUEUE.json`). "khóa khác nhau" = số phần tử của `different_result_keys` (rỗng).

### 0.3. Mười lăm mục

| # | Cấu hình | Seed | `REG_RUN` | `run_id` Flower (lần thử thành công) | số lần thử Flower / lean | `status` Flower / lean | phân loại (a–f) | thay bằng lean | `CROSSCHECK.identical` | thời gian tường Flower / lean (s) | `never_sampled_users` | sha256 chọn client khớp | trống trước (GB) | trạng thái riêng: hành động |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `baseline` | 42 | `3af9eef` | `20261217-084644-295fb7` | 1 / 1 | ok / ok | a | không | true | 662.7 / 623.8 | [] | có | 194.24 | archived (6040/6040) |
| 2 | `personalized` | 42 | `3af9eef` | `20261217-085845-64b550` | 1 / 1 | ok / ok | a | không | true | 847.9 / 1875.2 | [] | có | 194.22 | archived (6040/6040) |
| 3 | `pfedrec` | 42 | `3af9eef` | `20261217-093017-b430a2` | 1 / 1 | ok / ok | a | không | true | 519.2 / 318.9 | [] | có | 194.15 | archived (6040/6040) |
| 4 | `adaptive_sum` | 42 | `3af9eef` | `20261217-093949-f986cf` | 1 / 1 | ok / ok | a | không | true | 2190.3 / 8043.6 | [] | có | 194.1 | archived (6040/6040) |
| 5 | `adaptive_module` | 42 | `3af9eef` | `20261217-115415-634f31` | 1 / 1 | ok / ok | a | không | true | 2201.0 / 8038.5 | [] | có | 194.09 | archived (6040/6040) |
| 6 | `baseline` | 43 | `3af9eef` | `20261217-140832-d54083` | 1 / 1 | ok / ok | a | không | true | 671.8 / 638.4 | [] | có | 194.09 | archived (6040/6040) |
| 7 | `personalized` | 43 | `3af9eef` | `20261217-142028-00a288` | 1 / 1 | ok / ok | a | không | true | 846.4 / 1859.2 | [] | có | 193.98 | archived (6040/6040) |
| 8 | `pfedrec` | 43 | `3af9eef` | `20261217-145146-5c5340` | 1 / 1 | ok / ok | a | không | true | 517.5 / 320.1 | [] | có | 194.02 | archived (6040/6040) |
| 9 | `adaptive_sum` | 43 | `3af9eef` | `20261217-150108-7570a3` | 1 / 1 | ok / ok | a | không | true | 2211.4 / 8255.1 | [] | có | 193.98 | archived (6040/6040) |
| 10 | `adaptive_module` | 43 | `3af9eef` | `20261217-171905-391926` | 1 / 1 | ok / ok | a | không | true | 2199.0 / 8093.9 | [] | có | 192.62 | archived (6040/6040) |
| 11 | `baseline` | 44 | `3af9eef` | `20261217-193421-fcc76f` | 1 / 1 | ok / ok | a | không | true | 682.0 / 648.4 | [] | có | 192.56 | archived (6040/6040) |
| 12 | `personalized` | 44 | `3af9eef` | `20261217-194628-2cd2f2` | 1 / 1 | ok / ok | a | không | true | 850.5 / 1874.0 | [] | có | 192.55 | archived (6040/6040) |
| 13 | `pfedrec` | 44 | `3af9eef` | `20261217-201759-15a266` | 1 / 1 | ok / ok | a | không | true | 518.9 / 322.1 | [] | có | 192.59 | archived (6040/6040) |
| 14 | `adaptive_sum` | 44 | `3af9eef` | `20261217-202720-26c57d` | 1 / 1 | ok / ok | a | không | true | 2217.6 / 8048.3 | [] | có | 192.54 | archived (6040/6040) |
| 15 | `adaptive_module` | 44 | `3af9eef` | `20261217-224147-621afd` | 1 / 1 | ok / ok | a | không | true | 2207.9 / 8091.6 | [] | có | 192.5 | archived (6040/6040) |

Mục phân kỳ (b): cấu hình, seed, `failed_round`, `failure` — không có (0 mục loại (b); `ANALYSIS.json` → `adaptive_sum_diverged_seeds` = []).

### 0.4. Lần chạy bị hủy hoặc chạy lại (ghi cả khi không có ô nào được tạo ra)

| Ngày giờ | Mục (#, cấu hình, seed) | Đường (Flower / lean) | Lần thử | Dòng báo lỗi / lý do | `interrupted` / `timed_out` | Flower: thư mục đã tạo / vòng lưu cao nhất | Nhóm tiến trình đã giết, không mồ côi | Xử lý (chạy lại sau 30 phút / phân loại / thay bằng lean / (d) vì cùng vòng) | Có đổi gì ở mã, PLAN hay wrapper không |
|---|---|---|---|---|---|---|---|---|---|
| không có lần chạy bị hủy hay chạy lại: 15 mục × (1 Flower + 1 lean), mỗi lần thử `results_status` = ok, mã thoát 0 | — | — | — | — | không / không (30 lần thử) | — | không có (`leftover_processes` rỗng) | phân loại (a) ngay lần thử đầu | không (`git diff --quiet 3af9eef HEAD -- BOUND_PATHS`) |

### 0.5. Chiến dịch bị dừng (chỉ điền nếu dừng sau khi mục 1 đã bắt đầu; README mục 7.7)

| Ngày | Lý do | Mục đã phân loại | Báo cáo theo seed, mô tả, không phán định (tệp) | Đã gửi GVHD (ngày) |
|---|---|---|---|---|
| không áp dụng: chiến dịch không bị dừng (15/15 mục đã phân loại) | — | — | — | — |

## 1. Siêu tham số đã dùng (nguồn: `SELECTED.json` → `PLAN.json`; không đổi gì)

| Cấu hình | điểm chọn | K | lr | gộp / lr_eta | chuỗi `hparams` | cờ lr (`edge`) | K thấp nhất / cao nhất | lr_eta thấp nhất / cao nhất | `above_itempop` (validation, tinh chỉnh) | V* validation, seed 7 (tinh chỉnh) | thời gian tường của điểm chọn trong tinh chỉnh (s) | thời gian dự kiến Flower (phút) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | `k1_lr1.28_rowwise` | 1 | 1.28 | rowwise | `local_epochs=1 lr=1.28` | biên trên | có / không | không áp dụng | true (hiệu với ItemPop +0.0008, SE 0.0019) | 0.2504 | 766.3 | 22.3 |
| `personalized` | `k16_lr0.08_rowwise` | 16 | 0.08 | rowwise | `local_epochs=16 lr=0.08` | bên trong | không / có | không áp dụng | true (hiệu với ItemPop +0.1105, SE 0.0042) | 0.3601 | 2126.9 | 62.0 |
| `pfedrec` | `k1_lr0.4_eta20` | 1 | 0.4 | mean / 20 | `local_epochs=1 lr=0.4 lr_eta=20` | bên trong | có / không | có / không | true (hiệu với ItemPop +0.1541, SE 0.0048) | 0.4037 | 1353.1 | 39.4 |
| `adaptive_sum` (chính) | `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | `fusion_init=sum local_epochs=16 lr=0.02` | bên trong | không / có | không áp dụng | true (hiệu với ItemPop +0.0828, SE 0.0044) | 0.3324 | 10923.1 | 318.3 |
| `adaptive_module` (như đã trích dẫn; mô tả) | `k16_lr0.02_rowwise` | 16 | 0.02 | rowwise | `fusion_init=module local_epochs=16 lr=0.02` | bên trong | không / có | không áp dụng | true (hiệu với ItemPop +0.0707, SE 0.0042) | 0.3203 | 11976.5 | 349.0 |

Ghi chú (chẩn đoán thời gian, README mục 10 / 12): thời gian tường thực tế của lần chạy Flower, trung bình ba seed (phút) so với dự kiến của `PLAN.json`: `baseline` 11.2 so với 22.3; `personalized` 14.1 so với 62.0; `pfedrec` 8.6 so với 39.4; `adaptive_sum` 36.8 so với 318.3; `adaptive_module` 36.7 so với 349.0. Tổng Flower 5.37 giờ so với dự kiến 39.55 giờ (`QUEUE.json`: 2373.0 phút (39.55 giờ)). Cờ đăng ký (README 7.8 và mục 15, dòng 2026-12-17): Baseline lr ở biên trên của dải đã mở rộng; Personalized, `adaptive_sum`, `adaptive_module` ở K = 16; PFedRec ở lr_eta = 20. K = 1 là giá trị thấp nhất của trục K ở Baseline và PFedRec (cột K) nhưng không phải cờ đã đăng ký.

Kết quả của D1, D3, D7 của tinh chỉnh (README sai lệch Q9; nếu một cái Sai, tiền đề của F1, F3 đã bị bác bỏ trên validation):
D1 Đúng, D3 Đúng, D7 Đúng (`tuning_seed7/RESULT.md`: D1 baseline 0.2352, adaptive_sum 0.2356, adaptive_module 0.2164 đều dưới ItemPop 0.2496 − 0.001; D3 V*(personalized) − V*(baseline) = +0.1097; D7 |V*(baseline) − IP| = 0.0008). Tiền đề của F1, F3 không bị bác bỏ.

## 2. Bảng chính — mục test, trung bình ± độ lệch chuẩn qua ba seed (chỉ khi GVHD đồng ý; nguồn: `MAIN_TABLE.csv`, `target = test`)

*Giao thức v2: 6040 client (1 người dùng = 1 client), 604 client mỗi vòng, 100 vòng; mọi người dùng được chấm ở vòng cuối với
trạng thái riêng họ giữ lúc đó; mỗi người dùng một danh sách cố định gồm mục test và 99 mục âm, chung cho mọi phương pháp và seed;
trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44); siêu tham số chọn trên mục validation với seed 7 từ một lưới đã đăng ký.*

| Cấu hình | NDCG@10 toàn bộ | sparse (809) | medium (2322) | dense (2909) | HR@10 toàn bộ | MRR toàn bộ | seed hợp lệ / nhãn |
|---|---|---|---|---|---|---|---|
| Baseline | 0.2354 ± 0.0014 | 0.2671 ± 0.0029 | 0.2432 ± 0.0016 | 0.2204 ± 0.0015 | 0.4461 ± 0.0017 | 0.1952 ± 0.0017 | 3 / không có nhãn |
| Personalized | 0.3318 ± 0.0013 | 0.3981 ± 0.0082 | 0.3729 ± 0.0025 | 0.2805 ± 0.0021 | 0.5856 ± 0.0062 | 0.2738 ± 0.0012 | 3 / không có nhãn |
| PFedRec | 0.3713 ± 0.0038 | 0.4809 ± 0.0087 | 0.4256 ± 0.0036 | 0.2974 ± 0.0037 | 0.6459 ± 0.0051 | 0.3043 ± 0.0033 | 3 / không có nhãn |
| Adaptive (khởi tạo fusion đã sửa) | 0.3106 ± 0.0033 | 0.3697 ± 0.0039 | 0.3499 ± 0.0036 | 0.2629 ± 0.0054 | 0.5597 ± 0.0029 | 0.2535 ± 0.0033 | 3 / không có nhãn |
| Adaptive (như bản đã trích dẫn; mô tả) | 0.2982 ± 0.0057 | 0.3461 ± 0.0092 | 0.3326 ± 0.0087 | 0.2575 ± 0.0033 | 0.5410 ± 0.0045 | 0.2455 ± 0.0057 | 3 / không có nhãn |
| ItemPop (mốc, không seed) | 0.2397 | 0.2924 | 0.2566 | 0.2115 | 0.4444 | 0.2005 | không áp dụng |

### 2.1. HR@10 và MRR theo nhóm (phụ lục, chỉ khi GVHD đồng ý)

| Cấu hình | HR@10 sparse | HR@10 medium | HR@10 dense | MRR sparse | MRR medium | MRR dense |
|---|---|---|---|---|---|---|
| Baseline | 0.4767 ± 0.0056 | 0.4627 ± 0.0032 | 0.4244 ± 0.0009 | 0.2262 ± 0.0029 | 0.1995 ± 0.0018 | 0.1832 ± 0.0016 |
| Personalized | 0.6642 ± 0.0079 | 0.6507 ± 0.0007 | 0.5117 ± 0.0112 | 0.3326 ± 0.0086 | 0.3049 ± 0.0031 | 0.2327 ± 0.0013 |
| PFedRec | 0.7647 ± 0.0099 | 0.7234 ± 0.0028 | 0.5510 ± 0.0057 | 0.4049 ± 0.0089 | 0.3479 ± 0.0044 | 0.2415 ± 0.0030 |
| Adaptive (khởi tạo fusion đã sửa) | 0.6333 ± 0.0031 | 0.6235 ± 0.0100 | 0.4884 ± 0.0114 | 0.3047 ± 0.0042 | 0.2824 ± 0.0034 | 0.2163 ± 0.0032 |
| Adaptive (như bản đã trích dẫn; mô tả) | 0.6012 ± 0.0089 | 0.6003 ± 0.0069 | 0.4769 ± 0.0044 | 0.2864 ± 0.0091 | 0.2701 ± 0.0090 | 0.2145 ± 0.0026 |
| ItemPop | 0.5179 | 0.4755 | 0.3991 | 0.2445 | 0.2127 | 0.1786 |

## 3. Theo seed — mục test (phụ lục, chỉ khi GVHD đồng ý; nguồn: `MAIN_TABLE.csv`, cột `value_seed*`)

| Cấu hình | Seed | NDCG@10 toàn bộ | sparse | medium | dense | HR@10 toàn bộ | MRR toàn bộ | nhãn |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 42 | 0.2366 | 0.2704 | 0.2451 | 0.2205 | 0.4478 | 0.1962 | không có |
| `baseline` | 43 | 0.2339 | 0.2647 | 0.2421 | 0.2188 | 0.4462 | 0.1933 | không có |
| `baseline` | 44 | 0.2357 | 0.2662 | 0.2424 | 0.2218 | 0.4444 | 0.1962 | không có |
| `personalized` | 42 | 0.3304 | 0.3889 | 0.3751 | 0.2783 | 0.5790 | 0.2744 | không có |
| `personalized` | 43 | 0.3329 | 0.4045 | 0.3733 | 0.2807 | 0.5866 | 0.2747 | không có |
| `personalized` | 44 | 0.3322 | 0.4010 | 0.3702 | 0.2826 | 0.5912 | 0.2724 | không có |
| `pfedrec` | 42 | 0.3748 | 0.4839 | 0.4298 | 0.3005 | 0.6508 | 0.3072 | không có |
| `pfedrec` | 43 | 0.3672 | 0.4712 | 0.4237 | 0.2933 | 0.6406 | 0.3007 | không có |
| `pfedrec` | 44 | 0.3718 | 0.4877 | 0.4234 | 0.2985 | 0.6464 | 0.3049 | không có |
| `adaptive_sum` | 42 | 0.3143 | 0.3735 | 0.3505 | 0.2689 | 0.5629 | 0.2570 | không có |
| `adaptive_sum` | 43 | 0.3077 | 0.3657 | 0.3461 | 0.2610 | 0.5575 | 0.2504 | không có |
| `adaptive_sum` | 44 | 0.3099 | 0.3699 | 0.3532 | 0.2587 | 0.5588 | 0.2532 | không có |
| `adaptive_module` | 42 | 0.3017 | 0.3535 | 0.3394 | 0.2571 | 0.5434 | 0.2489 | không có |
| `adaptive_module` | 43 | 0.3014 | 0.3490 | 0.3356 | 0.2609 | 0.5439 | 0.2487 | không có |
| `adaptive_module` | 44 | 0.2916 | 0.3358 | 0.3229 | 0.2545 | 0.5358 | 0.2390 | không có |

## 4. So sánh của H1 (nguồn: `COMPARISONS.csv`, `family` = H1; A = `adaptive_sum`)

Hiệu = A − X trên s(m, u) (trung bình ba seed). SE_ng = sd(d)/√n; s_D = độ lệch chuẩn (ddof 1) của D_42, D_43, D_44. **[L, U] =
khoảng ràng buộc** d̄ ± 1.96·√(SE_ng² + s_D²/3). [bootstrap] = khoảng phân vị 95% chỉ theo người dùng (10 000 lần, seed 42; mô tả).
p⁺ / p⁻ = Wilcoxon một phía A > X / A < X (`zero_method="wilcox"`, xấp xỉ chuẩn); Holm trên 6 cho từng chiều (chỉ các dòng ràng
buộc). Pratt = p⁺ theo Pratt (đọc thứ hai). t = t ghép cặp trên ba D (2 bậc tự do; **ba seed không đủ để mang một kiểm định; t chỉ
để mô tả**). Điều kiện không thỏa: (i), (ii), (iii) theo chiều của d̄. ±0.01: khoảng ràng buộc nằm trong (−0.01, 0.01), hoặc |d̄| <
0.01 với một phán định có hướng (chỉ đổi câu chữ).

| X | nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ | Holm p⁻ | Pratt | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | ±0.01 | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | có | 6040 | +0.0752 | 0.0035 | 0.0021 | [+0.0680, +0.0824] | [+0.0686, +0.0820] | +0.1136 [+0.1025, +0.1250] | +0.0583 [+0.0522, +0.0645] | 4552 | +0.3785 | 1.156e-108 | 1.0000 | 6.933e-108 | 1.0000 | 1.941e-118 | +0.0777 / +0.0738 / +0.0742 | 61.57 (2.637e-04) | không có | không | được ủng hộ |
| `baseline` | sparse | có | 809 | +0.1026 | 0.0092 | 0.0014 | [+0.0846, +0.1206] | [+0.0845, +0.1203] | +0.1566 [+0.1265, +0.1867] | +0.0784 [+0.0616, +0.0951] | 638 | +0.4888 | 5.243e-27 | 1.0000 | 2.622e-26 | 1.0000 | 4.898e-28 | +0.1031 / +0.1009 / +0.1037 | 122.62 (6.650e-05) | không có | không | được ủng hộ |
| `personalized` | toàn bộ | có | 6040 | -0.0211 | 0.0023 | 0.0046 | [-0.0281, -0.0142] | [-0.0257, -0.0165] | -0.0259 [-0.0335, -0.0184] | -0.0203 [-0.0249, -0.0157] | 4646 | -0.1348 | 1.0000 | 8.674e-16 | 1.0000 | 3.469e-15 | 1.0000 | -0.0161 / -0.0251 / -0.0222 | -7.92 (0.0156) | không có | không | bị bác bỏ |
| `personalized` | sparse | có | 809 | -0.0284 | 0.0066 | 0.0119 | [-0.0471, -0.0097] | [-0.0415, -0.0154] | -0.0309 [-0.0499, -0.0119] | -0.0279 [-0.0410, -0.0149] | 654 | -0.1737 | 0.9999 | 5.962e-05 | 1.0000 | 1.789e-04 | 0.9999 | -0.0154 / -0.0388 / -0.0311 | -4.13 (0.0540) | không có | không | bị bác bỏ |
| `pfedrec` | toàn bộ | có | 6040 | -0.0606 | 0.0029 | 0.0012 | [-0.0664, -0.0549] | [-0.0663, -0.0550] | -0.0862 [-0.0946, -0.0778] | -0.0508 [-0.0563, -0.0452] | 4861 | -0.3312 | 1.0000 | 2.655e-89 | 1.0000 | 1.593e-88 | 1.0000 | -0.0605 / -0.0595 / -0.0619 | -87.77 (1.298e-04) | không có | không | bị bác bỏ |
| `pfedrec` | sparse | có | 809 | -0.1113 | 0.0091 | 0.0062 | [-0.1304, -0.0921] | [-0.1291, -0.0934] | -0.1314 [-0.1549, -0.1079] | -0.1002 [-0.1183, -0.0821] | 695 | -0.4936 | 1.0000 | 8.799e-30 | 1.0000 | 4.399e-29 | 1.0000 | -0.1105 / -0.1055 / -0.1178 | -31.13 (0.0010) | không có | không | bị bác bỏ |
| `baseline` | medium | không (mô tả) | 2322 | +0.1067 | 0.0059 | 0.0036 | [+0.0944, +0.1190] | [+0.0948, +0.1186] | +0.1608 [+0.1414, +0.1803] | +0.0828 [+0.0719, +0.0938] | 1842 | +0.4709 | 6.448e-69 | 1.0000 | không áp dụng | không áp dụng | 5.112e-73 | +0.1054 / +0.1040 / +0.1108 | 52.01 (3.694e-04) | không áp dụng | không | không áp dụng |
| `baseline` | dense | không (mô tả) | 2909 | +0.0425 | 0.0047 | 0.0058 | [+0.0312, +0.0538] | [+0.0331, +0.0514] | +0.0639 [+0.0485, +0.0793] | +0.0331 [+0.0245, +0.0414] | 2072 | +0.2543 | 5.766e-24 | 1.0000 | không áp dụng | không áp dụng | 1.248e-28 | +0.0485 / +0.0421 / +0.0369 | 12.70 (0.0061) | không áp dụng | không | không áp dụng |
| `personalized` | medium | không (mô tả) | 2322 | -0.0230 | 0.0039 | 0.0053 | [-0.0326, -0.0133] | [-0.0304, -0.0154] | -0.0273 [-0.0393, -0.0148] | -0.0225 [-0.0301, -0.0148] | 1887 | -0.1368 | 1.0000 | 1.331e-07 | không áp dụng | không áp dụng | 1.0000 | -0.0247 / -0.0272 / -0.0170 | -7.52 (0.0172) | không áp dụng | không | không áp dụng |
| `personalized` | dense | không (mô tả) | 2909 | -0.0177 | 0.0033 | 0.0075 | [-0.0283, -0.0071] | [-0.0241, -0.0112] | -0.0234 [-0.0345, -0.0124] | -0.0164 [-0.0226, -0.0103] | 2105 | -0.1210 | 1.0000 | 7.677e-07 | không áp dụng | không áp dụng | 1.0000 | -0.0094 / -0.0197 / -0.0239 | -4.10 (0.0546) | không áp dụng | không | không áp dụng |
| `pfedrec` | medium | không (mô tả) | 2322 | -0.0757 | 0.0048 | 0.0049 | [-0.0866, -0.0648] | [-0.0851, -0.0662] | -0.0999 [-0.1134, -0.0860] | -0.0655 [-0.0751, -0.0560] | 1983 | -0.3819 | 1.0000 | 2.019e-49 | không áp dụng | không áp dụng | 1.0000 | -0.0794 / -0.0776 / -0.0702 | -26.86 (0.0014) | không áp dụng | không | không áp dụng |
| `pfedrec` | dense | không (mô tả) | 2909 | -0.0345 | 0.0037 | 0.0045 | [-0.0435, -0.0256] | [-0.0417, -0.0271] | -0.0627 [-0.0746, -0.0506] | -0.0252 [-0.0320, -0.0182] | 2183 | -0.2236 | 1.0000 | 7.355e-20 | không áp dụng | không áp dụng | 1.0000 | -0.0316 / -0.0323 / -0.0398 | -13.21 (0.0057) | không áp dụng | không | không áp dụng |

Kích thước họ Holm dùng (phải = 6 cho mỗi chiều): 6 / 6. So sánh không hợp lệ (README mục 7.7, p = 1.0): không có.
t chỉ để mô tả: ba seed không đủ để mang một kiểm định. Nguồn: `analysis/COMPARISONS.csv`.

## 5. H1 toàn thể (README mục 7.2)

| Hạng mục | Giá trị |
|---|---|
| `adaptive_sum` có seed phân kỳ? (seed, vòng) | không (0 lần chạy loại (b); `adaptive_sum_diverged_seeds` = []) |
| Số so sánh: được ủng hộ / bị bác bỏ / không kết luận / không hợp lệ | 2 / 4 / 0 / 0 |
| **Phán định H1 toàn thể** (không được ủng hộ — Adaptive phân kỳ / bị bác bỏ / được ủng hộ / không phân định) | **bị bác bỏ** (`refuted`; quy tắc 7.2, điểm 2: ít nhất một trong sáu so sánh bị bác bỏ — ở đây bốn: Adaptive thấp hơn Personalized và PFedRec, trên toàn bộ và trên sparse; hai so sánh với Baseline được ủng hộ) |
| Cờ của tinh chỉnh liên quan (cấu hình, cờ) | `baseline`: lr ở biên trên của dải đã mở rộng (K = 1 thấp nhất, không phải cờ đã đăng ký); `personalized`: K = 16; `pfedrec`: lr_eta = 20 (K = 1 thấp nhất, không phải cờ đã đăng ký); `adaptive_sum`: K = 16; `adaptive_module`: K = 16 |
| Kịch bản F8 theo d̄_toàn bộ(`adaptive_sum`, `personalized`) (A: \|d̄\| ≤ 0.005; B: d̄ < −0.005; C: d̄ > 0.005) | B (d̄ = -0.0211, khoảng ràng buộc [-0.0281, -0.0142]) |
| ItemPop trên 809 người dùng sparse (cho câu sàn sparse) | 0.2924 (NDCG@10, mục test) |

**Câu báo cáo (chỉ khi GVHD đồng ý).** "Ở cấu hình đã chọn" = "ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký,
trên MovieLens 1M". Đánh dấu đúng một câu H1 chính; thêm các câu phụ khi áp dụng; điền {…} từ bảng 4 và 8.
- [ ] H1 được ủng hộ: "Ở cấu hình đã chọn, trên ba seed này, Adaptive (khởi tạo fusion đã sửa) có NDCG@10 trên mục test cao hơn
  Baseline ({d̄} [{L}, {U}] trên toàn bộ; {d̄} [{L}, {U}] trên sparse), Personalized ({d̄} [{L}, {U}]; {d̄} [{L}, {U}]) và PFedRec
  ({d̄} [{L}, {U}]; {d̄} [{L}, {U}]), trên toàn bộ 6040 người dùng và trên 809 người dùng sparse (18–28 mục huấn luyện; không phải
  người dùng khởi đầu lạnh); điểm theo người dùng trung bình ba seed; Wilcoxon một phía, Holm trên sáu so sánh, p < 0.05; khoảng 95%
  gồm biến thiên giữa các seed nằm trên 0; hiệu dương ở cả ba seed."
  (không áp dụng: chỉ hai trong sáu so sánh được ủng hộ)
- [x] H1 bị bác bỏ: "H1 bị bác bỏ ở cấu hình đã chọn: Adaptive (khởi tạo fusion đã sửa) thấp hơn {X} trên {nhóm} (hiệu {d̄} [{L},
  {U}], p sau Holm {p̃⁻}, âm ở cả ba seed)." — một câu cho mỗi so sánh bị bác bỏ:
  - "H1 bị bác bỏ ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký, trên MovieLens 1M: Adaptive (khởi tạo fusion đã sửa) thấp hơn Personalized trên toàn bộ 6040 người dùng (hiệu -0.0211 [-0.0281, -0.0142], p sau Holm 3.469e-15, âm ở cả ba seed)."
  - "H1 bị bác bỏ ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký, trên MovieLens 1M: Adaptive (khởi tạo fusion đã sửa) thấp hơn Personalized trên 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu -0.0284 [-0.0471, -0.0097], p sau Holm 1.789e-04, âm ở cả ba seed)."
  - "H1 bị bác bỏ ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký, trên MovieLens 1M: Adaptive (khởi tạo fusion đã sửa) thấp hơn PFedRec trên toàn bộ 6040 người dùng (hiệu -0.0606 [-0.0664, -0.0549], p sau Holm 1.593e-88, âm ở cả ba seed)."
  - "H1 bị bác bỏ ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký, trên MovieLens 1M: Adaptive (khởi tạo fusion đã sửa) thấp hơn PFedRec trên 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu -0.1113 [-0.1304, -0.0921], p sau Holm 4.399e-29, âm ở cả ba seed)."
- [ ] H1 không phân định: "H1 không được ủng hộ ở cấu hình đã chọn." — và cho mỗi so sánh "không kết luận", đúng một câu theo điều
  kiện không thỏa: (không áp dụng: không so sánh nào "không kết luận")
  - [ ] (ii) không thỏa: "Dữ liệu không phân biệt được Adaptive với {X} trên {nhóm} (hiệu {d̄} [{L}, {U}])." — không áp dụng
  - [ ] chỉ (i) không thỏa: "Adaptive {cao hơn / thấp hơn} {X} trên {nhóm} theo khoảng ({d̄} [{L}, {U}]) và ở cả ba seed, nhưng p
    sau Holm theo chiều đó là {p̃⁺ / p̃⁻} (≥ 0.05): không kết luận." (chiều = chiều của d̄) — không áp dụng
  - [ ] chỉ (iii) không thỏa: "Khoảng của hiệu giữa Adaptive và {X} trên {nhóm} nằm {trên / dưới} 0 ({d̄} [{L}, {U}]), nhưng hiệu
    ngược dấu ở seed {S} (D = {D_S}): không kết luận." — không áp dụng
  - [ ] (i) và (iii) cùng không thỏa: ghép hai câu trên. — không áp dụng
  - [ ] (luôn có khi có câu "không kết luận") độ nhạy: "Với ba seed, quy tắc này chỉ ủng hộ được một hiệu trên người dùng sparse cỡ
    0.03 NDCG@10 trở lên; 'không kết luận' không phải bằng chứng là không có hiệu." — không áp dụng (không có câu "không kết luận")
- [ ] Adaptive phân kỳ: "H1 không được ủng hộ: ở cấu hình đã chọn, Adaptive (khởi tạo fusion đã sửa) phân kỳ ở seed {S}." (không áp dụng)
- [ ] (phụ) So sánh không hợp lệ vì đối thủ: "So sánh với {X} không phán định được vì {X} phân kỳ ở seed {S}." — không áp dụng
- [x] (luôn có, cạnh mọi phán định sparse) "Trên 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh), ItemPop đạt 0.2924; Adaptive ở trên mốc này (hiệu +0.0772 [+0.0590, +0.0955])."
- [ ] (phụ) Biên diễn đạt: "(hiệu nhỏ hơn 0.01 NDCG@10)" / "nếu có khác biệt thì nhỏ hơn 0.01 NDCG@10" cho: không áp dụng — không so sánh nào của H1 có |d̄| < 0.01 hay khoảng ràng buộc trong (−0.01, 0.01) (`within_margin` = False ở cả sáu)
- [x] (phụ) Cờ: "Siêu tham số của {X} nằm ở {biên dưới / biên trên} của dải tốc độ học đã thử (hoặc ở K = 16, hoặc ở lr_eta = 20); tối ưu
  có thể nằm ngoài dải." — cho từng cấu hình mang cờ (mọi so sánh của H1 có ít nhất một):
  - "Siêu tham số của Baseline nằm ở biên trên của dải tốc độ học đã thử; tối ưu có thể nằm ngoài dải."
  - "Siêu tham số của Personalized nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "Siêu tham số của PFedRec nằm ở lr_eta = 20; tối ưu có thể nằm ngoài dải."
  - "Siêu tham số của Adaptive (khởi tạo fusion đã sửa) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "Siêu tham số của Adaptive (như bản đã trích dẫn) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
- [x] (luôn có) Phạm vi: "Phép thử theo người dùng đo biến thiên giữa người dùng với ba seed và cách lấy mẫu client này; biến thiên
  giữa các lần huấn luyện chỉ được mô tả bằng khoảng có tính ba seed và dấu theo seed; không câu nào nói về tập dữ liệu, siêu tham
  số hay kiến trúc khác."
- [x] (luôn có, mô tả) "Với khởi tạo fusion của module như bản đã trích dẫn, NDCG@10 trên mục test là 0.2982 ± 0.0057 (hiệu với biến thể chính +0.0124 [+0.0041, +0.0207]); đây là mô tả, không phải kiểm định." (Dấu theo README 7.6: hiệu = `adaptive_sum` − `adaptive_module`.)

Ghi chú: hai so sánh được ủng hộ của H1 (Adaptive so với Baseline, toàn bộ và sparse): xem bảng 4, dòng 1–2. Nguồn: `analysis/COMPARISONS.csv`, `analysis/MAIN_TABLE.csv`, `analysis/ANALYSIS.json` → `verdicts.H1`.

## 6. H2: `personalized` − `baseline` (nguồn: `COMPARISONS.csv`, `family` ∈ {H2, H2_group})

| nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | n ≠ 0 | r | p⁺ | p⁻ | Holm p⁺ / p⁻ (nhóm, trên 3) | Pratt | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | phán định |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toàn bộ | có | 6040 | +0.0964 | 0.0033 | 0.0026 | [+0.0893, +0.1035] | [+0.0901, +0.1030] | +0.1395 [+0.1292, +0.1499] | +0.0786 [+0.0726, +0.0850] | 4408 | +0.4819 | 2.608e-169 | 1.0000 | không áp dụng (họ một phần tử) | 2.164e-174 | +0.0937 / +0.0989 / +0.0965 | 64.30 (2.418e-04) | không có | được ủng hộ |
| sparse | báo cáo | 809 | +0.1310 | 0.0097 | 0.0111 | [+0.1082, +0.1538] | [+0.1120, +0.1502] | +0.1875 [+0.1590, +0.2163] | +0.1063 [+0.0878, +0.1250] | 631 | +0.5615 | 1.213e-34 | 1.0000 | 1.213e-34 / 1.0000 | 1.638e-35 | +0.1185 / +0.1398 / +0.1348 | 20.38 (0.0024) | không có | được ủng hộ |
| medium | báo cáo | 2322 | +0.1297 | 0.0056 | 0.0017 | [+0.1184, +0.1409] | [+0.1186, +0.1411] | +0.1881 [+0.1705, +0.2059] | +0.1053 [+0.0944, +0.1164] | 1813 | +0.5719 | 4.699e-99 | 1.0000 | 1.410e-98 / 1.0000 | 2.104e-98 | +0.1301 / +0.1312 / +0.1278 | 128.68 (6.039e-05) | không có | được ủng hộ |
| dense | báo cáo | 2909 | +0.0602 | 0.0043 | 0.0021 | [+0.0514, +0.0689] | [+0.0515, +0.0685] | +0.0873 [+0.0732, +0.1012] | +0.0495 [+0.0413, +0.0576] | 1964 | +0.3644 | 9.206e-45 | 1.0000 | 1.841e-44 / 1.0000 | 2.188e-50 | +0.0579 / +0.0618 / +0.0608 | 50.64 (3.898e-04) | không có | được ủng hộ |

t chỉ để mô tả: ba seed không đủ để mang một kiểm định. Nguồn: `analysis/COMPARISONS.csv`.

Câu báo cáo (chỉ khi GVHD đồng ý; đánh dấu đúng một, luôn kèm câu hệ quả):
- [x] "Personalized cao hơn Baseline trên toàn bộ người dùng (hiệu +0.0964 [+0.0893, +0.1035], p 2.608e-169)."
- [x] (phụ) Cờ: "Siêu tham số của Baseline nằm ở biên trên của dải tốc độ học đã thử; tối ưu có thể nằm ngoài dải." "Siêu tham số của Personalized nằm ở K = 16; tối ưu có thể nằm ngoài dải."
- [ ] "Personalized thấp hơn Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁻})."
- [ ] "Personalized không kết luận được so với Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}]; điều kiện không thỏa: {…})."
- [ ] "So sánh không phán định được vì {cấu hình} phân kỳ ở seed {S}."
- [x] (luôn có) Hệ quả: "Bảng người dùng của Baseline được gộp trung bình trên mọi client của vòng, nên Baseline gần như không có phần
  riêng cho người dùng: H2 so sánh một vector người dùng riêng với một mô hình gần như không cá nhân hóa, không phải với một vector
  chung đã học."
- [ ] (phụ) Biên diễn đạt 0.01: không áp dụng (|d̄| = 0.0964 ≥ 0.01)

Ghi chú: Phán định theo nhóm (báo cáo, không đổi phán định H2): sparse, medium, dense đều "được ủng hộ" (Holm trên 3). Nguồn: `analysis/COMPARISONS.csv`.

## 7. Nơi đặt: `pfedrec` so với hai phương pháp họ BPR (nguồn: `COMPARISONS.csv`, `family` ∈ {placement, placement_group})

| So sánh | nhóm | ràng buộc | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía | Holm (trên 2) | D_42 / D_43 / D_44 | t (p) | điều kiện không thỏa | phán định (PFedRec cao hơn / thấp hơn / không kết luận) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pfedrec` − `personalized` | toàn bộ | có | 6040 | +0.0395 | 0.0026 | 0.0050 | [+0.0318, +0.0471] | [+0.0344, +0.0446] | +0.0603 [+0.0523, +0.0685] | +0.0305 [+0.0254, +0.0356] | +0.2457 | 1.729e-48 | 1.729e-48 | +0.0444 / +0.0344 / +0.0397 | 13.61 (0.0054) | không có | PFedRec cao hơn |
| `pfedrec` − `baseline` | toàn bộ | có | 6040 | +0.1359 | 0.0040 | 0.0024 | [+0.1276, +0.1442] | [+0.1282, +0.1438] | +0.1998 [+0.1874, +0.2120] | +0.1091 [+0.1019, +0.1165] | +0.5348 | 3.532e-226 | 7.064e-226 | +0.1382 / +0.1333 / +0.1361 | 96.45 (1.075e-04) | không có | PFedRec cao hơn |
| `pfedrec` − `personalized` | sparse / medium / dense | mô tả | 809 / 2322 / 2909 | +0.0828 / +0.0528 / +0.0169 | 0.0083 / 0.0044 / 0.0034 | 0.0146 / 0.0021 / 0.0049 | [+0.0597, +0.1059] / [+0.0438, +0.0618] / [+0.0083, +0.0255] | [+0.0667, +0.0990] / [+0.0440, +0.0613] / [+0.0102, +0.0235] | +0.1005 [+0.0766, +0.1248] / +0.0726 [+0.0599, +0.0853] / +0.0393 [+0.0276, +0.0508] | +0.0723 [+0.0562, +0.0883] / +0.0431 [+0.0342, +0.0518] / +0.0088 [+0.0027, +0.0149] | +0.4064 / +0.3010 / +0.1352 | 4.510e-20 / 1.483e-30 / 7.679e-08 | không áp dụng | +0.0951 / +0.0667 / +0.0867 / +0.0547 / +0.0504 / +0.0531 / +0.0222 / +0.0126 / +0.0158 | 9.85 (0.0102) / 42.55 (5.518e-04) / 5.99 (0.0268) | không áp dụng | không áp dụng |
| `pfedrec` − `baseline` | sparse / medium / dense | mô tả | 809 / 2322 / 2909 | +0.2138 / +0.1824 / +0.0770 | 0.0118 / 0.0067 / 0.0052 | 0.0075 / 0.0020 / 0.0028 | [+0.1893, +0.2384] / [+0.1692, +0.1957] / [+0.0663, +0.0877] | [+0.1910, +0.2363] / [+0.1692, +0.1957] / [+0.0668, +0.0870] | +0.2880 [+0.2530, +0.3218] / +0.2607 [+0.2403, +0.2808] / +0.1266 [+0.1095, +0.1436] | +0.1787 [+0.1569, +0.2002] / +0.1484 [+0.1361, +0.1611] / +0.0583 [+0.0490, +0.0676] | +0.6804 / +0.6318 / +0.3831 | 6.544e-55 / 4.367e-131 / 9.879e-53 | không áp dụng | +0.2135 / +0.2065 / +0.2215 / +0.1848 / +0.1816 / +0.1809 / +0.0800 / +0.0744 / +0.0766 | 49.13 (4.141e-04) / 154.87 (4.169e-05) / 47.05 (4.515e-04) | không áp dụng | không áp dụng |

t chỉ để mô tả: ba seed không đủ để mang một kiểm định. Nguồn: `analysis/COMPARISONS.csv`.

Câu báo cáo (chỉ khi GVHD đồng ý; một câu cho mỗi so sánh ràng buộc):
- [x] "Ở cấu hình mặc định của từng phương pháp (kiến trúc, hàm mất mát, số mẫu âm, chiều nhúng và bộ tối ưu khác nhau; chỉ ba trục được tinh chỉnh), PFedRec cao hơn Personalized trên toàn bộ người dùng (hiệu +0.0395 [+0.0318, +0.0471], p sau Holm 1.729e-48); hiệu này không quy được cho riêng vị trí đặt phần riêng."
- [x] (phụ) Cờ: "Siêu tham số của PFedRec nằm ở lr_eta = 20; tối ưu có thể nằm ngoài dải." "Siêu tham số của Personalized nằm ở K = 16; tối ưu có thể nằm ngoài dải."
- [x] Câu tương tự với Baseline: "Ở cấu hình mặc định của từng phương pháp (kiến trúc, hàm mất mát, số mẫu âm, chiều nhúng và bộ tối ưu khác nhau; chỉ ba trục được tinh chỉnh), PFedRec cao hơn Baseline trên toàn bộ người dùng (hiệu +0.1359 [+0.1276, +0.1442], p sau Holm 7.064e-226); hiệu này không quy được cho riêng vị trí đặt phần riêng."
- [x] (phụ) Cờ: "Siêu tham số của PFedRec nằm ở lr_eta = 20; tối ưu có thể nằm ngoài dải." "Siêu tham số của Baseline nằm ở biên trên của dải tốc độ học đã thử; tối ưu có thể nằm ngoài dải."
- [ ] (phụ) Biên diễn đạt 0.01: không áp dụng (|d̄| ≥ 0.0395 ở cả hai)

Ghi chú: Nguồn: `analysis/COMPARISONS.csv`. Cột D của hai dòng mô tả: chín giá trị = sparse (ba seed), medium (ba seed), dense (ba seed).

## 8. Sàn: mỗi cấu hình so với ItemPop trên mục test (nguồn: `COMPARISONS.csv`, `family` ∈ {floor_all, floor_sparse, floor_group})

| Cấu hình | họ | n | d̄ NDCG | SE_ng | s_D | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía | Holm (trên 5, trong họ) | D_42 / D_43 / D_44 | điều kiện không thỏa | phán định (trên / thấp hơn / không kết luận) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | toàn bộ | 6040 | -0.0043 | 0.0017 | 0.0014 | [-0.0079, -0.0006] | [-0.0077, -0.0009] | +0.0018 [-0.0048, +0.0083] | -0.0053 [-0.0086, -0.0020] | -0.0545 | 0.0169 | 0.0169 | -0.0031 / -0.0058 / -0.0040 | không có | thấp hơn ItemPop |
| `personalized` | toàn bộ | 6040 | +0.0921 | 0.0035 | 0.0013 | [+0.0852, +0.0991] | [+0.0854, +0.0990] | +0.1412 [+0.1302, +0.1528] | +0.0733 [+0.0670, +0.0799] | +0.4475 | 5.770e-145 | 2.308e-144 | +0.0907 / +0.0932 / +0.0925 | không có | trên ItemPop |
| `pfedrec` | toàn bộ | 6040 | +0.1316 | 0.0042 | 0.0038 | [+0.1223, +0.1409] | [+0.1234, +0.1398] | +0.2015 [+0.1882, +0.2147] | +0.1038 [+0.0961, +0.1116] | +0.5008 | 9.442e-198 | 4.721e-197 | +0.1351 / +0.1276 / +0.1322 | không có | trên ItemPop |
| `adaptive_sum` | toàn bộ | 6040 | +0.0710 | 0.0036 | 0.0033 | [+0.0629, +0.0790] | [+0.0639, +0.0781] | +0.1153 [+0.1031, +0.1278] | +0.0530 [+0.0467, +0.0593] | +0.3489 | 3.583e-92 | 1.075e-91 | +0.0746 / +0.0680 / +0.0702 | không có | trên ItemPop |
| `adaptive_module` | toàn bộ | 6040 | +0.0586 | 0.0036 | 0.0057 | [+0.0490, +0.0681] | [+0.0516, +0.0656] | +0.0966 [+0.0848, +0.1084] | +0.0450 [+0.0387, +0.0515] | +0.3051 | 5.194e-64 | 1.039e-63 | +0.0620 / +0.0618 / +0.0520 | không có | trên ItemPop |
| `baseline` | sparse | 809 | -0.0253 | 0.0042 | 0.0029 | [-0.0341, -0.0165] | [-0.0336, -0.0175] | -0.0412 [-0.0581, -0.0251] | -0.0183 [-0.0268, -0.0101] | -0.3988 | 3.622e-10 | 7.245e-10 | -0.0220 / -0.0277 / -0.0262 | không có | thấp hơn ItemPop |
| `personalized` | sparse | 809 | +0.1057 | 0.0096 | 0.0082 | [+0.0848, +0.1266] | [+0.0867, +0.1247] | +0.1463 [+0.1166, +0.1755] | +0.0881 [+0.0695, +0.1061] | +0.4772 | 3.440e-25 | 1.376e-24 | +0.0964 / +0.1120 / +0.1086 | không có | trên ItemPop |
| `pfedrec` | sparse | 809 | +0.1885 | 0.0117 | 0.0087 | [+0.1635, +0.2135] | [+0.1656, +0.2108] | +0.2468 [+0.2114, +0.2814] | +0.1604 [+0.1381, +0.1819] | +0.6270 | 1.660e-46 | 8.298e-46 | +0.1915 / +0.1787 / +0.1953 | không có | trên ItemPop |
| `adaptive_sum` | sparse | 809 | +0.0772 | 0.0091 | 0.0039 | [+0.0590, +0.0955] | [+0.0591, +0.0949] | +0.1154 [+0.0845, +0.1459] | +0.0602 [+0.0431, +0.0769] | +0.3998 | 3.473e-18 | 1.042e-17 | +0.0810 / +0.0732 / +0.0775 | không có | trên ItemPop |
| `adaptive_module` | sparse | 809 | +0.0536 | 0.0091 | 0.0092 | [+0.0330, +0.0742] | [+0.0357, +0.0712] | +0.0832 [+0.0540, +0.1121] | +0.0419 [+0.0246, +0.0589] | +0.2951 | 1.037e-09 | 1.037e-09 | +0.0610 / +0.0565 / +0.0433 | không có | trên ItemPop |
| năm cấu hình (thứ tự: baseline / personalized / pfedrec / adaptive_sum / adaptive_module) | medium / dense (mô tả) | medium: 2322; dense: 2909 | d̄ theo cấu hình: medium: -0.0134 / +0.1162 / +0.1690 / +0.0933 / +0.0760; dense: +0.0089 / +0.0691 / +0.0859 / +0.0514 / +0.0460 | medium: 0.0025 / 0.0058 / 0.0069 / 0.0060 / 0.0060; dense: 0.0027 / 0.0048 / 0.0057 / 0.0052 / 0.0051 | medium: 0.0016 / 0.0025 / 0.0036 / 0.0036 / 0.0087; dense: 0.0015 / 0.0021 / 0.0037 / 0.0054 / 0.0033 | medium: [-0.0186, -0.0083] / [+0.1046, +0.1279] / [+0.1548, +0.1832] / [+0.0808, +0.1058] / [+0.0606, +0.0914]; dense: [+0.0034, +0.0144] / [+0.0593, +0.0788] / [+0.0739, +0.0980] / [+0.0396, +0.0632] / [+0.0354, +0.0566] | medium: [-0.0182, -0.0088] / [+0.1049, +0.1280] / [+0.1554, +0.1829] / [+0.0811, +0.1051] / [+0.0640, +0.0877]; dense: [+0.0038, +0.0140] / [+0.0598, +0.0784] / [+0.0749, +0.0969] / [+0.0412, +0.0613] / [+0.0365, +0.0559] | medium: -0.0128 / +0.1753 / +0.2479 / +0.1480 / +0.1249; dense: +0.0253 / +0.1126 / +0.1519 / +0.0893 / +0.0778 | medium: -0.0131 / +0.0922 / +0.1353 / +0.0697 / +0.0575; dense: +0.0046 / +0.0541 / +0.0629 / +0.0377 / +0.0359 | medium: -0.1732 / +0.5145 / +0.5765 / +0.4172 / +0.3603; dense: +0.1155 / +0.3748 / +0.3838 / +0.2728 / +0.2563 | medium: 2.775e-06 / 1.328e-79 / 3.780e-109 / 4.226e-54 / 1.093e-37; dense: 3.887e-04 / 1.372e-46 / 9.610e-53 / 5.342e-27 / 2.401e-21 | không áp dụng | medium: -0.0116 / -0.0146 / -0.0142 / +0.1185 / +0.1166 / +0.1136 / +0.1732 / +0.1671 / +0.1667 / +0.0938 / +0.0895 / +0.0966 / +0.0828 / +0.0789 / +0.0662; dense: +0.0090 / +0.0074 / +0.0104 / +0.0669 / +0.0692 / +0.0712 / +0.0890 / +0.0818 / +0.0870 / +0.0575 / +0.0495 / +0.0472 / +0.0456 / +0.0495 / +0.0430 | không áp dụng | không áp dụng |

Nguồn: `analysis/COMPARISONS.csv`. Hiệu HR và MRR ở dòng medium / dense là hiệu trung bình (không kèm khoảng bootstrap; xem `COMPARISONS.csv`). Cột D của dòng medium / dense: mỗi nhóm 15 giá trị = năm cấu hình theo thứ tự ở cột đầu × ba seed (42 / 43 / 44).

Câu báo cáo (chỉ khi GVHD đồng ý; một câu cho mỗi cấu hình và họ; có số trong mọi câu):
- [x] "{X} thấp hơn mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}], p sau Holm {p̃}, âm ở cả ba seed)." — hai câu:
  - "Baseline thấp hơn mốc ItemPop trên mục test, toàn bộ (hiệu -0.0043 [-0.0079, -0.0006], p sau Holm 0.0169, âm ở cả ba seed) (hiệu nhỏ hơn 0.01 NDCG@10)."
    - [x] (phụ) Cờ: "Siêu tham số của Baseline nằm ở biên trên của dải tốc độ học đã thử; tối ưu có thể nằm ngoài dải."
  - "Baseline thấp hơn mốc ItemPop trên mục test, 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu -0.0253 [-0.0341, -0.0165], p sau Holm 7.245e-10, âm ở cả ba seed)."
    - [x] (phụ) Cờ: "Siêu tham số của Baseline nằm ở biên trên của dải tốc độ học đã thử; tối ưu có thể nằm ngoài dải."
- [ ] "{X} không kết luận được so với ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}]; điều kiện không thỏa: {…}, ví
  dụ {X} dưới ItemPop ở seed {S})." — không áp dụng (không so sánh nào "không kết luận")
- [x] "{X} trên mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}])." — tám câu:
  - "Personalized trên mốc ItemPop trên mục test, toàn bộ (hiệu +0.0921 [+0.0852, +0.0991])."
    - [x] (phụ) Cờ: "Siêu tham số của Personalized nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "PFedRec trên mốc ItemPop trên mục test, toàn bộ (hiệu +0.1316 [+0.1223, +0.1409])."
    - [x] (phụ) Cờ: "Siêu tham số của PFedRec nằm ở lr_eta = 20; tối ưu có thể nằm ngoài dải."
  - "Adaptive (khởi tạo fusion đã sửa) trên mốc ItemPop trên mục test, toàn bộ (hiệu +0.0710 [+0.0629, +0.0790])."
    - [x] (phụ) Cờ: "Siêu tham số của Adaptive (khởi tạo fusion đã sửa) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "Adaptive (như bản đã trích dẫn) trên mốc ItemPop trên mục test, toàn bộ (hiệu +0.0586 [+0.0490, +0.0681])."
    - [x] (phụ) Cờ: "Siêu tham số của Adaptive (như bản đã trích dẫn) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "Personalized trên mốc ItemPop trên mục test, 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu +0.1057 [+0.0848, +0.1266])."
    - [x] (phụ) Cờ: "Siêu tham số của Personalized nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "PFedRec trên mốc ItemPop trên mục test, 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu +0.1885 [+0.1635, +0.2135])."
    - [x] (phụ) Cờ: "Siêu tham số của PFedRec nằm ở lr_eta = 20; tối ưu có thể nằm ngoài dải."
  - "Adaptive (khởi tạo fusion đã sửa) trên mốc ItemPop trên mục test, 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu +0.0772 [+0.0590, +0.0955])."
    - [x] (phụ) Cờ: "Siêu tham số của Adaptive (khởi tạo fusion đã sửa) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
  - "Adaptive (như bản đã trích dẫn) trên mốc ItemPop trên mục test, 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh) (hiệu +0.0536 [+0.0330, +0.0742])."
    - [x] (phụ) Cờ: "Siêu tham số của Adaptive (như bản đã trích dẫn) nằm ở K = 16; tối ưu có thể nằm ngoài dải."
- [x] (phụ) Biên diễn đạt 0.01: Baseline, toàn bộ (|d̄| = 0.0043 < 0.01; đã thêm vào câu tương ứng ở trên). Các so sánh còn lại có |d̄| ≥ 0.0253.

Ghi chú: Phán định của Baseline, toàn bộ, dựa trên khoảng ràng buộc có cận trên U = -0.0006 (< 0) và p sau Holm 0.0169 (< 0.05), cả ba D_s âm.

## 9. Mô tả (không bao giờ là đại lượng quyết định)

### 9.1. `adaptive_sum` − `adaptive_module` (nguồn: `COMPARISONS.csv`, `family` = descriptive)

| nhóm | n | d̄ NDCG | [L, U] | [bootstrap] NDCG | hiệu HR [bootstrap] | hiệu MRR [bootstrap] | r | p hai phía (không hiệu chỉnh) | D_42 / D_43 / D_44 | t (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| toàn bộ | 6040 | +0.0124 | [+0.0041, +0.0207] | [+0.0077, +0.0170] | +0.0187 [+0.0109, +0.0265] | +0.0080 [+0.0036, +0.0124] | +0.0922 | 8.745e-08 | +0.0126 / +0.0063 / +0.0183 | 3.58 (0.0700) |
| sparse | 809 | +0.0236 | [+0.0072, +0.0400] | [+0.0105, +0.0365] | +0.0321 [+0.0115, +0.0527] | +0.0183 [+0.0056, +0.0309] | +0.1718 | 1.829e-04 | +0.0200 / +0.0167 / +0.0342 | 4.40 (0.0479) |
| medium | 2322 | +0.0173 | [+0.0023, +0.0323] | [+0.0095, +0.0251] | +0.0231 [+0.0108, +0.0359] | +0.0123 [+0.0049, +0.0196] | +0.1139 | 2.666e-05 | +0.0110 / +0.0105 / +0.0303 | 2.65 (0.1176) |
| dense | 2909 | +0.0054 | [-0.0041, +0.0149] | [-0.0014, +0.0119] | +0.0115 [-0.0000, +0.0229] | +0.0018 [-0.0046, +0.0079] | +0.0497 | 0.0516 | +0.0118 / +0.0000 / +0.0043 | 1.56 (0.2600) |

t chỉ để mô tả: ba seed không đủ để mang một kiểm định. Nguồn: `analysis/COMPARISONS.csv`.

### 9.2. Số validation của cùng các lần chạy (nguồn: `MAIN_TABLE.csv`, `target = valid`; mang độ khớp của việc chọn, README mục 7.10)

| Cấu hình | NDCG@10 toàn bộ | sparse | medium | dense | HR@10 toàn bộ | MRR toàn bộ | validation − test, NDCG@10 toàn bộ (F4) |
|---|---|---|---|---|---|---|---|
| `baseline` | 0.2509 ± 0.0005 | 0.2821 ± 0.0020 | 0.2636 ± 0.0003 | 0.2320 ± 0.0010 | 0.4680 ± 0.0024 | 0.2084 ± 0.0006 | +0.0155 |
| `personalized` | 0.3590 ± 0.0016 | 0.4247 ± 0.0079 | 0.4075 ± 0.0068 | 0.3021 ± 0.0031 | 0.6266 ± 0.0041 | 0.2954 ± 0.0014 | +0.0273 |
| `pfedrec` | 0.3985 ± 0.0030 | 0.5204 ± 0.0094 | 0.4585 ± 0.0074 | 0.3167 ± 0.0008 | 0.6796 ± 0.0042 | 0.3277 ± 0.0023 | +0.0272 |
| `adaptive_sum` (chính) | 0.3361 ± 0.0075 | 0.3992 ± 0.0131 | 0.3837 ± 0.0074 | 0.2806 ± 0.0063 | 0.5921 ± 0.0119 | 0.2761 ± 0.0055 | +0.0255 |
| `adaptive_module` (mô tả) | 0.3199 ± 0.0027 | 0.3732 ± 0.0063 | 0.3598 ± 0.0039 | 0.2733 ± 0.0010 | 0.5736 ± 0.0017 | 0.2626 ± 0.0031 | +0.0217 |
| ItemPop | 0.2496 | 0.3009 | 0.2722 | 0.2173 | 0.4611 | 0.2081 | +0.0099 |

Nguồn: `analysis/MAIN_TABLE.csv`, `analysis/ANALYSIS.json` → `itempop`, `predictions.F4`.

### 9.3. Đường học (nguồn: `LEARNING_CURVES.csv`; chỉ validation, các client của vòng; trung bình ba seed)

NDCG@10 validation của các client của vòng / của ItemPop trên đúng các client đó:

| Cấu hình | vòng 5 | vòng 25 | vòng 50 | vòng 75 | vòng 100 | loss huấn luyện vòng 1 / vòng 100 |
|---|---|---|---|---|---|---|
| `baseline` | 0.2404 / 0.2692 | 0.2374 / 0.2488 | 0.2377 / 0.2429 | 0.2614 / 0.2665 | 0.2577 / 0.2561 | 0.7455 / 3.7522 |
| `personalized` | 0.2084 / 0.2692 | 0.2113 / 0.2488 | 0.3289 / 0.2429 | 0.3618 / 0.2665 | 0.3608 / 0.2561 | 0.0892 / 0.0773 |
| `pfedrec` | 0.2414 / 0.2692 | 0.3269 / 0.2488 | 0.3679 / 0.2429 | 0.4024 / 0.2665 | 0.4009 / 0.2561 | 0.6244 / 0.1800 |
| `adaptive_sum` (chính) | 0.2457 / 0.2692 | 0.2481 / 0.2488 | 0.2919 / 0.2429 | 0.3302 / 0.2665 | 0.3324 / 0.2561 | 0.1247 / 0.1039 |
| `adaptive_module` (mô tả) | 0.2389 / 0.2692 | 0.2400 / 0.2488 | 0.2757 / 0.2429 | 0.3252 / 0.2665 | 0.3190 / 0.2561 | 0.1360 / 0.1372 |

Hình đường học (tệp, nếu vẽ): không vẽ (chỉ có bảng này).

## 10. Số cũ cạnh số mới (chỉ khi GVHD đồng ý; README mục 7.9)

- [ ] Có số cũ đứng cạnh số mới ở: không có (không bảng hay câu nào của tệp này đặt số của giao thức cũ cạnh số của các lần chạy này). Khi đó nêu cả hai danh sách:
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
| F1 | d̄_toàn bộ(`personalized`, `baseline`) | +0.0964 | > 0.02 (Đúng > 0.021; Sai < 0.019) | Đúng | SE_ng 0.0033; s_D 0.0026; ba seed: +0.0937 / +0.0989 / +0.0965 |
| F2 | d̄_toàn bộ(m, ItemPop) cho `personalized` / `pfedrec` / `adaptive_sum` | +0.0921 / +0.1316 / +0.0710 | mỗi cái > 0 với biên 0.001; 3/3 | Đúng | 3/3 thỏa (satisfied, satisfied, satisfied) |
| F3 | \|S̄_toàn bộ(`baseline`) − IP_T\| | 0.0043 | ≤ 0.03 (Đúng ≤ 0.029; Sai > 0.031) | Đúng | S̄(`baseline`) = 0.2354; IP_T = 0.2397 |
| F4 | V̄ − S̄ (toàn bộ) cho năm cấu hình | +0.0155 / +0.0273 / +0.0272 / +0.0255 / +0.0217 | mỗi cái > 0 với biên 0.001; 5/5 | Đúng | thứ tự: baseline / personalized / pfedrec / adaptive_sum / adaptive_module; 5/5 thỏa |
| F5 | S̄(`adaptive_sum`) − S̄(`adaptive_module`), toàn bộ | +0.0124 | > −0.003 (Đúng > −0.002; Sai < −0.004) | Đúng | khoảng ràng buộc [+0.0041, +0.0207] (mô tả) |
| F6 | độ lệch chuẩn qua seed, NDCG@10 toàn bộ, năm cấu hình | 0.0014 / 0.0013 / 0.0038 / 0.0033 / 0.0057 | mỗi cái < 0.01 (Đúng: cả năm < 0.009; Sai: một > 0.011) | Đúng | rủi ro nhiễu (README mục 9): cả năm cấu hình có 3 seed hợp lệ; lớn nhất 0.0057 (`adaptive_module`), cả năm < 0.009 |
| F7 | S̄_sparse − S̄_dense cho năm cấu hình | +0.0467 / +0.1176 / +0.1835 / +0.1068 / +0.0886 | mỗi cái > 0 với biên 0.001; 5/5 | Đúng | 5/5 thỏa |
| F8 | phán định H1 toàn thể (bảng 5) | bị bác bỏ | ≠ "được ủng hộ" | Đúng | kịch bản: B (d̄ = -0.0211) |
| F9 | phán định so sánh `adaptive_sum` − `baseline`, toàn bộ | được ủng hộ | "được ủng hộ" | Đúng | d̄ +0.0752 [+0.0680, +0.0824], p sau Holm 6.933e-108 |
| F10 | Δ = d̄_sparse(`adaptive_sum`, `personalized`) − d̄_dense(`adaptive_sum`, `personalized`); SE_Δ; s_Δ | -0.0108 ; 0.0085 ; 0.0072 | Đúng nếu Δ > 2·SE_Δ; Sai nếu Δ < −2·SE_Δ | Không phân biệt | 2·SE_Δ = 0.0170; −2·SE_Δ = -0.0170; Δ nằm giữa hai ngưỡng; D_s,sparse − D_s,dense theo seed: -0.0060 / -0.0191 / -0.0072 |

Nguồn: `analysis/ANALYSIS.json` → `predictions`; `analysis/MAIN_TABLE.csv`; `analysis/COMPARISONS.csv`.

## 12. Báo cáo cho GVHD (quyết định 8 của tác giả, README mục 13.3)

| Hạng mục | Giá trị |
|---|---|
| Ngày báo cáo gửi cô | — (chưa gửi tính đến 2026-12-21. Bản nháp đã viết, kiểm số và phản biện ngày 2026-12-18. Tác giả quyết định ngày 2026-12-21: tạm thời chưa gửi; cam kết của quyết định 8 — báo mọi phán định cho cô, kể cả phán định âm — vẫn còn hiệu lực; mục 13, dòng 4) |
| Các phán định có trong báo cáo (H1 từng so sánh và toàn thể, H2, "Nơi đặt", sàn), kể cả phán định âm | — (chưa gửi; bản nháp ngày 2026-12-18 liệt kê các phán định của mục 4–8, kể cả H1 bị bác bỏ và Baseline thấp hơn ItemPop; khi gửi phải đối chiếu lại cho đủ) |
| Có phán định nào không được gửi? (phải: không) | — (chưa gửi) |

Ghi chú (2026-12-21): tác giả quyết định chuẩn bị bản sửa luận văn thay so sánh bốn phương pháp bằng kết quả ở đây, trước khi GVHD được báo. Điều kiện đã đăng ký ở đầu README ("Kết quả của các lần chạy này chỉ vào luận văn nếu cô đồng ý với chiến dịch"; 7.11: "Việc số có vào luận văn hay không vẫn do cô quyết") không đổi.

Ghi chú (2026-12-22): tác giả quyết định (nguyên văn: "Tất nhiên là chúng ta và cô sẽ lấy kết quả cuối cùng bất kể thế nào rồi, coi như câu 1 cô đồng ý, phụ lục E bỏ đi, tất cả những thứ mà có lỗi trước đó bỏ hết, kể cả các phần phụ lục khác liên quan") rằng luận văn dùng kết quả ở đây và chỉ trình bày kết quả cuối cùng: phụ lục số cũ, phần mô tả lỗi bộ tối ưu và mọi số của ba run BPR cũ ra khỏi luận văn. Đây là quyết định của tác giả; tại thời điểm ghi, GVHD chưa được báo và chưa trả lời, nên điều kiện "chỉ khi GVHD đồng ý" được ghi là **tác giả coi như đã thỏa, chưa có xác nhận của GVHD**. Hệ quả cho mục 10 (README 7.9): luận văn không còn đặt số cũ của ba phương pháp BPR cạnh số mới; cặp số duy nhất của hai giao thức còn trong luận văn là của PFedRec (0.3447 và 0.3713), và bảng khác biệt của luận văn nêu năm khác biệt về giao thức cùng ba khác biệt về huấn luyện áp dụng cho PFedRec (epoch hiệu chuẩn cuối, siêu tham số, seed). Bốn khác biệt còn lại của danh sách bảy (weight decay, proximal, vector người dùng ban đầu của Personalized, trọng số client của Baseline) chỉ liên quan tới các run không còn trong luận văn và không được in; câu báo cáo về số cũ và số mới giữ nguyên văn.

## 13. Sai lệch so với đăng ký (ghi trước khi trích bất kỳ ô nào; phán định theo quy tắc đã đăng ký luôn được báo cáo trước)

Sai lệch của chiến dịch so với đăng ký: hai (dòng 1: bộ kiểm thử của tiền kiểm 14.2 không chạy ở `REG_RUN` trước khi bàn giao; chạy sau khi chạy các mục, ở HEAD `348f6c2` với mã, kiểm thử và wrapper bằng của `REG_RUN`; dòng 3: không loại trừ được việc tác giả đã mở một tệp chứa số test trên máy trạm trước khi phân loại xong). Các dòng khác là một kiểm tra đã đóng (dòng 2), một việc còn chờ (dòng 4), cách đọc đã khai báo hoặc một đính chính cách đọc (dòng 8). 15/15 mục loại (a) ngay lần thử đầu, không lần chạy bị hủy, không dừng, không thay đổi mã / PLAN / wrapper sau mục 1, mục 5–9 của README không đổi hash; không phán định nào đổi. Tất cả viết sau khi bảng tinh chỉnh có trên remote (2026-12-18); dòng 2, 3 và 4 cập nhật ngày 2026-12-21.

| # | Mục của README | Đã đăng ký | Đã xảy ra | Lý do | Viết trước / sau khi bảng tinh chỉnh có trên remote | Ảnh hưởng tới ô nào |
|---|---|---|---|---|---|---|
| 1 | **Sai lệch.** 14.1 ("Còn mở trước mục 1") và 14.2 (tiền kiểm trên laptop tại `REG_RUN`), bảng 0 | tiền kiểm tại `REG_RUN` trước mục 1, gồm các bộ kiểm thử, số kiểm thử qua ghi vào bảng 0 | trước bàn giao (2026-12-17): chỉ dựng lại `PLAN.json` (K2, hai lần, trùng từng byte), K0 / K3 / K11 qua các hàm của hàng đợi (`reg_run_of`, `bound_paths_differ`) và kiểm mọi khóa cấu hình của kế hoạch có được ứng dụng khai báo; các bộ kiểm thử không chạy ở `REG_RUN` (lần qua cuối theo thông điệp commit `5a91cac`, `acb2ca5`, `659b46e`: 98 / 121 / 20). Chạy sau, 2026-12-18 15:58–16:02 +07, ở HEAD `348f6c2`, đúng lệnh README 14.2, `FEDREC_SKIP_SLOW=1`: bốn module 9 / 11 / 12 / 21 qua; runner 65 qua; `federated-v2` 52 qua; công cụ 236 qua, 3 bỏ qua (ba ca chậm chạy Flower thật; 98 + 121 + 20 = 239); `bash -n` ok. `git diff --quiet 3af9eef HEAD` sạch trên mã, kiểm thử và wrapper | không ghi trong tệp; việc thực hiện bỏ sót bước | sau | không ô nào: mã đã chạy là mã đã kiểm (`git diff 659b46e 3af9eef -- BOUND_PATHS` chỉ có `PLAN.json`); bốn cổng qua trên máy trạm; 15/15 đối chiếu trùng từng byte. Bảng 0, dòng "Số kiểm thử qua" điền theo hai mốc. Nhật ký (`_workspace`, git bỏ qua) không commit; đếm tái lập bằng lệnh README 14.2 |
| 2 | 8 (K13), 14.5 bước 8, bảng 0 | `MANIFEST.sha256` của 15 mục khớp (`sha256sum -c`) | **đã đóng (2026-12-21):** tác giả chạy `sha256sum -c --quiet MANIFEST.sha256` trong thư mục lưu trữ của từng mục trên máy trạm (`/mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/<cấu hình>/seed<S>`): 15/15 `OK` (kết quả dán cho điều phối). Trước đó `RUN.json` đã ghi `action = archived` (chỉ ghi sau khi mọi bản sao được đọc lại và khớp manifest), `manifest_sha256`, `files`, `bytes`, `complete` = true | kho lưu trữ nằm ở máy trạm nên được kiểm sau; không ô số nào phụ thuộc vào kho lưu trữ | sau | bảng 0 (dòng "Trạng thái riêng …"); K13 ĐẠT |
| 3 | **Sai lệch (không xác định).** 7.11 ("không ai thấy số test trước khi phân loại xong"), 8 (K17), bảng 0 | dòng "ai đã thấy số test nào" điền đủ, kể cả ai đã đọc thông báo W&B; không ai thấy số test trước khi cả 15 mục được phân loại | lời khai của tác giả, 2026-12-21: (a) **có** đọc thông báo / bảng W&B trong lúc chạy (số validation vòng cuối; kênh và việc hiển thị đã đăng ký, README 7.11 — không phải sai lệch); (b) có ai mở `results.json`, `per_user.csv` hay `*.log` trên máy trạm trước 2026-12-18 07:56:56 +07 hay không — nguyên văn: "không chắc, có chắc chỉ là tôi thôi" (cách đọc của điều phối: tác giả không chắc mình có mở hay không; nếu có người mở thì chỉ là tác giả) → **không xác định**. Git chỉ chứng minh không commit nào trước `348f6c2` chứa số test; người chạy phân tích không thấy số test nào trước `analyse` (lời khai của điều phối) | tác giả không nhớ chắc | sau | bảng 0 (dòng "ai đã thấy"), K17 (phần lời khai). Không ô số hay phán định nào đổi: trong lúc hàng đợi chạy không quyết định nào được đưa ra (khởi động một lần, 15/15 mục loại (a) ngay lần thử đầu, đúng thứ tự đăng ký, không dừng / lặp / bỏ); mục 5–9 khoá bằng hash từ trước bảng tinh chỉnh; mã và `PLAN.json` không đổi sau mục 1 (K11). Điều không còn khẳng định được: "không ai thấy số test trước khi phân loại xong" |
| 4 | 13.3 (quyết định 8), mục 12 | ngày gửi báo cáo cho GVHD, danh sách phán định, "có phán định nào không được gửi" | chờ: bản nháp báo cáo đã viết, kiểm số và phản biện (2026-12-18) nhưng **chưa gửi**; tác giả quyết định ngày 2026-12-21 tạm thời chưa gửi, cam kết của quyết định 8 vẫn còn hiệu lực | thuộc bước sau phản biện (README 14.6 bước 4); thời điểm gửi do tác giả chọn | sau | mục 12 (giữ "—") |
| 5 | 7.11, bảng 0 | thời điểm khởi động và kết thúc hàng đợi theo nhật ký wrapper | cách đọc: lấy từ `RUN.json` (`created_at`, `classified_at`), `git log` và terminal do điều phối cung cấp (15:32:42 – 07:57:01); nhật ký wrapper không được commit | git bỏ qua `*.log` (7.11) | sau | bảng 0, hai dòng thời gian |
| 6 | 7.8 (dòng 564–565), mục 6, 7, 8 | mọi phán định của H1, H2, "Nơi đặt" hay sàn liên quan tới cấu hình mang cờ đi kèm câu cờ | cách đọc: mẫu không có ô cho câu cờ ở mục 6–8; áp dụng README 7.8 — câu cờ cố định đặt ngay sau từng câu phán định liên quan | mẫu thiếu ô | sau | mục 6, 7, 8 (câu); không phán định nào đổi |
| 7 | 7.8 (dòng 580–601, 560–561, 620–621) | câu cố định cho H1, sàn sparse và biến thể đã trích dẫn | cách đọc: (a) ô K = 16 / lr_eta = 20 của câu cờ điền "nằm ở K = 16" / "nằm ở lr_eta = 20"; (b) câu sàn sparse của H1 định nghĩa "sparse" ngay trong câu (7.8, dòng 560–561), dù văn bản cố định (dòng 600–601) không có phần định nghĩa; (c) dấu của "hiệu với biến thể chính" theo 7.6: `adaptive_sum` − `adaptive_module`, có câu giải thích dấu đặt ngay sau câu cố định; (d) "sparse" được định nghĩa trong từng câu có từ đó | văn bản cố định chừa chỗ | sau | mục 5, 6, 7, 8 (câu); không số hay phán định nào đổi |
| 8 | 7.9 (danh sách "Huấn luyện", mục trọng số client) | "chính sách trọng số client không module nào áp → áp theo từng phương pháp" | đính chính cách đọc; văn bản 7.9 **không đổi** (mục 5–9 bị ràng buộc bằng hash). Trường cấu hình `weight_policy` đúng là không được module cũ nào gọi, nhưng trọng số hiệu dụng khi gộp của các run đã trích dẫn là: Baseline `e81518` (commit `7e0f9b2`) gộp **đều** (server đọc khóa `num-examples`, mặc định 1; client gửi `num_training_examples`); Personalized và Adaptive gộp theo `num_training_examples` = số mục dương × (1 + số mẫu âm), tức tỉ lệ với số mục dương (kiểm ở mã hiện tại và ở commit gần nhất có trong kho; hai commit của chính các run, `9ce092d` và `bb67cff`, không có trong kho cục bộ); PFedRec gộp đều. Trong giao thức v2: `num_positives` cho ba phương pháp họ BPR, `uniform` cho PFedRec (`CROSSCHECK.json`). Vậy trọng số hiệu dụng chỉ đổi ở Baseline; điều này khớp với luận văn mục 4.3.1 | phát hiện khi phản biện bản nháp báo cáo gửi GVHD (2026-12-18) | sau | không ô nào (mục 10 để trống); áp dụng mỗi khi danh sách của 7.9 được nêu cạnh số cũ và số mới |

Ghi chú: phân tích chạy trên laptop với scipy 1.18.1 / numpy 2.4.1 (README 2.5 ghi các phiên bản này); thư viện của các lần chạy huấn luyện (máy trạm) ở bảng 0. Hai bộ phiên bản khác nhau theo thiết kế; K10 chỉ ràng buộc các lần chạy huấn luyện.
