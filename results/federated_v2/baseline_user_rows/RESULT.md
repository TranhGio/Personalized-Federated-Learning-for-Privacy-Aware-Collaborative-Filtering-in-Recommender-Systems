# Kết quả — hàng người dùng của Baseline ở cấu hình đã chọn (chẩn đoán mô tả)

**Trạng thái: MẪU, CHƯA ĐIỀN.** Mẫu theo `README.md` phiên bản 1.3 (22/12/2026). Chỉ điền các ô "—" và đánh dấu đúng một câu trường
hợp ở mục 3; không thêm ô, chỉ số hay tiêu chí sau khi xem số (ô không có ở đây thì không báo cáo). Nguồn số duy nhất: `ANALYSIS.json`,
`PER_USER.csv.gz` của thư mục này và các tệp đầu vào của README mục 2. Một kiểm tra tin cậy hỏng → không điền ô nào của mục 1–4; ghi lần
chạy ở mục 0 kèm lý do. Không đổi phán định nào của `../final_runs/RESULT.md`. Mọi số 4 chữ số thập phân. Ô theo seed: "42 / 43 / 44 /
TB" (TB = trung bình cộng ba giá trị theo seed; README mục 3). Trường hợp và dự đoán quyết định trên giá trị chưa làm tròn (README mục 5,
7). `PER_USER.csv.gz` giữ đủ độ chính xác `repr`: đọc bằng `float_precision="round_trip"`. Ô không có khóa JSON điền tay (danh sách:
`_workspace/A-baseline-user-rows/04_tool_review_findings.md`, mục cuối).

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Commit đăng ký (README + RESULT) / phiên bản README có hiệu lực khi chạy | — |
| Câu trả lời của tác giả cho README mục 13 (1 khối B; 2 quy tắc đưa vào; 3 chưa ai mở trạng thái hay tính đại lượng, kèm ngày; 4 D1, D2), ngày, dòng ở README mục 14 | — |
| Điều kiện tiên quyết (README mục 6): máy; python / torch / numpy; luồng torch; `git diff --quiet 6a87dbd HEAD -- …` trên năm đường dẫn (phải: rỗng); `FEDREC_FOUNDATION_V2_DATA_DIR` (`preconditions.bundle_env_override`, phải: null) và `inputs.bundle_dir`; `git status --porcelain` (phải: sạch); 15 tệp đầu vào được theo dõi và không đổi so với HEAD (`preconditions.committed_inputs`); lần từ chối chạy nếu có (mã 2, lý do) | — |
| HEAD khi chạy; commit và sha256 của `scripts/thesis/v2_baseline_user_rows.py` (`tool_commit`, `tool_sha256`; phải = `39663a1c…` của README mục 12 hay một dòng ở README mục 14); sha256 kiểm thử và wrapper (phải = `a694535c…`, `e4e64c54…`); kiểm thử qua (số ca; đã phản biện: 98); `bash -n` của P2 | — |
| `sha256sum -c --quiet MANIFEST.sha256` của ba mục | — |
| Đường: kho lưu trữ; `ARCHIVE_ROOT` và thư mục đã giải (nhật ký wrapper; NOTE nếu ghi đè); `archive_path_matches_run_json` ba seed (false → mục 5); tệp nào được thay bằng chạy lại dự phòng (seed, lý do: thiếu / sai checksum), môi trường của lần chạy lại, `wall_clock_seconds`, thư mục tạm đã xóa chưa ("không có" nếu không) | — |
| Bước thử (`--limit-users 200 --no-write`, chỉ OWN): ngày giờ, mã thoát, ĐẠT / HỎNG của T4, T1, T2, T5 và T3 trên 200 người dùng, thời gian OWN | — |
| Lần chạy đủ: bắt đầu (điền tay, từ nhật ký wrapper) / kết thúc (`created_at`, giờ địa phương của máy), `wall_clock_seconds.total`; commit của `ANALYSIS.json` và `PER_USER.csv.gz` | — |
| Lần chạy bị từ chối, hủy hoặc lặp lại (ngày, mã thoát 2 / 3, điều kiện hay kiểm tra hỏng — kể cả `counts`, `derangement`, wrapper từ chối vì nhánh không upstream hay có commit chưa đẩy —, lý do; tệp tạm còn lại sau khi bị giết cứng; lặp chỉ khi hỏng do hạ tầng / môi trường trước khi tính đại lượng khối A/B nào) | — |
| **Ai đã thấy số nào trước khi điền** (người, đại lượng, kênh, thời điểm; kể cả nhật ký wrapper và nhật ký runner lean của lần chạy lại, có số test; "không ai" nếu không) | — |
| Báo cho GVHD (README mục 5, quy tắc đưa vào): ngày báo trường hợp, d̄, [L, U]; báo cùng báo cáo đang tạm giữ? | — |
| Quyết định của GVHD **không** đưa vào luận văn (chỉ GVHD; "không có" nếu không) và ngày | — |
| Phản biện (methodology-critic, numbers-auditor): ngày, phát hiện, đã sửa | — |

## 0.1. Kiểm tra tin cậy (README mục 6, theo thứ tự chạy)

| # | Điều kiện | seed 42 | seed 43 | seed 44 | ĐẠT / HỎNG |
|---|---|---|---|---|---|
| T4 | `bundle_contract` = `84c2ce45…8c64dd`; sha256 chọn client = README cha 2.2.1 (`6c03de4e…` / `1548e4fb…` / `2171b92b…`); người dùng không ở vòng 1 = 5436; quần thể (`trust_checks.T4.population`): 364 người dùng có > 512 mục, nhóm 809 / 2322 / 2909 | — | — | — | — |
| T1 | `_state_sha256` vòng 100 = `final_global_sha256` (`8c32c53c…edc7` / `f53bb1e7…8829` / `dee4cce4…cb82`); sha256 tệp vòng 1 và 100 = dòng `MANIFEST.sha256`; sha256 manifest = `6de41863…` / `9a6aeba1…` / `75738142…`; `RUN.json` (`classification` a, `lean_substituted` false, `crosscheck_identical` true); `CROSSCHECK.json` (`identical` true, hai hash bằng nhau); giá trị đã ghi = hằng số README mục 2; `run_id` là lần thử Flower thành công duy nhất; `MANIFEST.sha256` có mặt (bắt buộc ở cả hai đường); nếu chạy lại (theo từng tệp): tệp nào lấy từ thư mục chạy lại, môi trường của lần chạy lại = giá trị đăng ký, và các kiểm tra thêm của README mục 6 | — | — | — | — |
| T2 | 5436 người dùng không ở vòng 1: số hàng P^1 ≠ P^0 dựng lại (phải 0); số hàng `user_bias` vòng 1 ≠ ban đầu (phải 0) | — | — | — | — |
| T5 | mọi tensor hữu hạn (trước T3); bảng thay S1, S2, S3 hữu hạn (sau T3, trước khối A); điểm số hữu hạn lúc chấm (OWN trong T3; S1–S3 trong khối B) | — | — | — | — |
| T3 | số người dùng có `valid_rank` / `test_rank` khác `per_user.csv` (phải 0 / 0) | — | — | — | — |

Đầu vào đã kiểm (`ANALYSIS.json` → `inputs`):

| seed | `_state_sha256` vòng 100 | sha256 tệp vòng 1 | sha256 tệp vòng 100 | sha256 của `MANIFEST.sha256` |
|---|---|---|---|---|
| 42 | — | — | — | — |
| 43 | — | — | — | — |
| 44 | — | — | — | — |

Phép hoán vị S3 (`ANALYSIS.json` → `derangement`): seed 42, trong nhóm, một vòng; `donor_sha256` —; số điểm bất động — (phải 0);
số người dùng nhận hàng của người khác nhóm — (phải 0).

## 1. Khối A — độ dịch của hàng người dùng

### Bảng A1. Theo nhóm (ô: 42 / 43 / 44 / TB)

| Đại lượng | toàn bộ (6040) | sparse (809) | medium (2322) | dense (2909) |
|---|---|---|---|---|
| r_u trung vị | — | — | — | — |
| r_u trung bình | — | — | — | — |
| r_u phân vị 10 | — | — | — | — |
| r_u phân vị 90 | — | — | — | — |
| tỷ lệ r_u > 1 | — | — | — | — |
| tỷ lệ r_u < 0.1 | — | — | — | — |
| trung vị ‖p_u^100‖ / ‖p_u^0‖ | — | — | — | — |
| trung vị cos(p_u^100, p_u^0) | — | — | — | — |
| Spearman(r_u, n_u) | — | — | — | — |
| Spearman(r_u, k_u) | — | — | — | — |

### Bảng A2. Mức bảng

| Đại lượng | seed 42 | seed 43 | seed 44 | TB |
|---|---|---|---|---|
| mean\|P^100\| / mean\|P^0\|, cả bảng | — | — | — | — |
| mean\|P^100\| / mean\|P^0\|, bỏ 364 người dùng có > 512 mục | — | — | — | — |
| `ratio_to_xavier` của P^100 | — | — | — | — |
| `ratio_to_xavier` của P^0 (dựng lại) | — | — | — | — |
| đối chiếu E3: Baseline cũ `e81518`, `ratio_to_xavier` bảng người dùng, vòng tốt nhất | 1.0010 | 1.0010 | 1.0010 | 1.0010 |
| trung vị ‖p_u^100‖ (`row_norm_q50`) | — | — | — | — |
| ‖p̄^100‖ | — | — | — | — |
| ‖p̄^100‖ / trung vị ‖p_u^100‖ | — | — | — | — |
| trung vị ‖q_i^100‖ (`row_norm_q50` của `item_embeddings.weight`) | — | — | — | — |
| độ lệch chuẩn của `item_bias.weight` vòng 100 (ddof = 1) | — | — | — | — |
| max\|Δ\| của `user_bias.weight` (vòng 0 → 100) | — | — | — | — |
| \|Δ\| của `global_bias` (vòng 0 → 100) | — | — | — | — |

## 2. Khối B — tác dụng của hàng người dùng lên xếp hạng

### Bảng B1. NDCG@10 trung bình (ô: 42 / 43 / 44 / TB)

| Biến thể | danh sách | toàn bộ | sparse | medium | dense |
|---|---|---|---|---|---|
| OWN (phải = 0.2366 / 0.2339 / 0.2357 / 0.2354 ở toàn bộ; `MAIN_TABLE.csv`) | test | — | — | — | — |
| S1 MEAN | test | — | — | — | — |
| S2 INITIAL | test | — | — | — | — |
| S3 OTHER | test | — | — | — | — |
| OWN | validation | — | — | — | — |
| S1 MEAN | validation | — | — | — | — |

### Bảng B2. X − OWN trên danh sách test (`paired_quantities`; p và bootstrap chỉ mô tả)

"tăng / bằng / giảm" do công cụ đếm trên d(u) của NDCG@10; cột kiểm: `n_nonzero` = tăng + giảm (phải: có).

| X | nhóm | n | d̄ NDCG@10 | SE_ng | s_D | [L, U] | [bootstrap] | D_42 / D_43 / D_44 | hiệu HR@10 [bootstrap] | tăng / bằng / giảm | `n_nonzero` (= tăng + giảm?) | p Wilcoxon hai phía |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | toàn bộ | 6040 | — | — | — | — | — | — | — | — | — | — |
| S1 | sparse | 809 | — | — | — | — | — | — | — | — | — | — |
| S1 | medium | 2322 | — | — | — | — | — | — | — | — | — | — |
| S1 | dense | 2909 | — | — | — | — | — | — | — | — | — | — |
| S2 | toàn bộ | 6040 | — | — | — | — | — | — | — | — | — | — |
| S2 | sparse | 809 | — | — | — | — | — | — | — | — | — | — |
| S2 | medium | 2322 | — | — | — | — | — | — | — | — | — | — |
| S2 | dense | 2909 | — | — | — | — | — | — | — | — | — | — |
| S3 | toàn bộ | 6040 | — | — | — | — | — | — | — | — | — | — |
| S3 | sparse | 809 | — | — | — | — | — | — | — | — | — | — |
| S3 | medium | 2322 | — | — | — | — | — | — | — | — | — | — |
| S3 | dense | 2909 | — | — | — | — | — | — | — | — | — | — |

### Bảng B3. S1 − OWN trên danh sách validation (mô tả; cấu hình chọn trên validation của OWN, nên nghiêng về OWN)

| X | nhóm | n | d̄ NDCG@10 | SE_ng | s_D | [L, U] | [bootstrap] | D_42 / D_43 / D_44 | hiệu HR@10 [bootstrap] | tăng / bằng / giảm | `n_nonzero` (= tăng + giảm?) | p Wilcoxon hai phía |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | toàn bộ | 6040 | — | — | — | — | — | — | — | — | — | — |
| S1 | sparse | 809 | — | — | — | — | — | — | — | — | — | — |
| S1 | medium | 2322 | — | — | — | — | — | — | — | — | — | — |
| S1 | dense | 2909 | — | — | — | — | — | — | — | — | — | — |

### Bảng B4. Hạng của mục test dưới S1 so với OWN (ô: 42 / 43 / 44 / TB)

| Đại lượng | toàn bộ | sparse | medium | dense |
|---|---|---|---|---|
| tỷ lệ người dùng có rank_S1 ≠ rank_OWN | — | — | — | — |
| trung vị \|rank_S1 − rank_OWN\| | — | — | — | — |

## 3. Quy tắc báo cáo (README mục 5)

| Đại lượng (S1 − OWN, test, toàn bộ) | Giá trị |
|---|---|
| d̄ / c = −d̄ / OWN (TB, test, toàn bộ) | — |
| [L, U] / khoảng của c = [−U, −L] | — |
| D_42 / D_43 / D_44 | — |
| Trường hợp: (i) L > −0.01 và U < 0.01; (ii+) U ≤ −0.01 và ba D_S < 0; (ii−) L ≥ 0.01 và ba D_S > 0; (iii) còn lại | — |
| Nếu (i): nhóm có khoảng nằm hẳn ngoài (−0.01, 0.01) (nhóm, trên / dưới; "không có" nếu không) | — |
| Mệnh đề C1–C7 (README mục 5) còn nguyên văn trong `thesis/chapters/` lúc điền? (nếu không: dòng ở README mục 14 trước lần chạy) | — |

Đánh dấu đúng một trong (i), (ii+), (ii−), (iii) — hoặc (iv) nếu khối B đã bị bỏ trước lần chạy — và các câu đi kèm theo README mục 5
(văn bản các câu chỉ ở README mục 5; không viết lại):
- [ ] (i)
- [ ] (ii+), kèm câu tiền đề
- [ ] (ii−), kèm câu tiền đề
- [ ] (iii)
- [ ] (iv) (chỉ khi khối B đã bị bỏ)
- [ ] (luôn có, trừ (iv)) câu theo nhóm; [ ] kèm phần thêm cho nhóm nằm ngoài biên (chỉ ở (i))
- [ ] (luôn có) câu khối A

Đoạn đưa vào luận văn, đặt ngay sau câu hệ quả của H2 (giữ nguyên văn), mở đầu "Một chẩn đoán đăng ký sau khi biết kết quả test (mô
tả):", điền số — tiếng Việt: —

— English (bản luận văn dùng), mở đầu "A diagnostic registered after the test results were known (descriptive):": —

## 4. Đối chiếu dự đoán (README mục 7; quyết định trên TB chưa làm tròn)

| # | Dự đoán | Quy tắc | Giá trị quyết định (TB; 42 / 43 / 44) | Ba seed cùng phía ngưỡng trung tâm? | Kết quả (Đúng / Sai / Không phân biệt) |
|---|---|---|---|---|---|
| A1 | trung vị r_u, sparse < 0.2 | Đúng < 0.18; Sai > 0.22 | — | — | — |
| A2 | trung vị r_u, medium trong (0.1, 0.6) | Đúng ∈ [0.12, 0.58]; Sai < 0.08 hoặc > 0.62 | — | — | — |
| A3 | trung vị r_u, dense > 0.5 | Đúng > 0.52; Sai < 0.48 | — | — | — |
| A4 | mean\|P^100\| / mean\|P^0\| (cả bảng) > 1.15 | Đúng > 1.2; Sai < 1.1 | — | — | — |
| A5 | `user_bias.weight`, `global_bias` đúng không đổi | Đúng: cả hai = 0 ở ba seed; Sai: khác 0 ở seed nào đó | — | không áp dụng | — |
| B1 | S1 − OWN, test, toàn bộ: trường hợp (i) | Đúng (i); Sai (ii+) / (ii−); KPB (iii) | — | không áp dụng | — |
| B2 | S3 − OWN, test, dense: âm | Đúng: d̄ < −0.001, U < 0, ba D_S < 0; Sai: L ≥ −0.001 | — | không áp dụng | — |
| B3 | S2 − OWN, test, toàn bộ: trong ±0.01 | Đúng: L > −0.01 và U < 0.01; Sai: U ≤ −0.01 hoặc L ≥ 0.01 | — | không áp dụng | — |

## 5. Sai lệch so với README (khai báo; không có thì ghi "không có")

| # | Mục README | Đã đăng ký | Đã làm | Lý do | Trước / sau khi thấy số | Ảnh hưởng |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |

## 6. Nhật ký của tệp này

| Ngày | Thay đổi |
|---|---|
| 2026-12-22 | Mẫu tạo cùng `README.md` phiên bản 1.0; mọi ô trống |
| 2026-12-22 | Mẫu theo README 1.1 (phản biện B-1, M-1…M-6, m-1…m-9): thứ tự kiểm tra, điều kiện tiên quyết, T1 thêm, báo GVHD và quyết định của cô (mục 0); A1 thêm trung vị ‖p_u^100‖ / ‖p_u^0‖; A2 thêm tỷ số bỏ 364 người dùng nặng, ‖p̄^100‖; B1, B3 chỉ OWN / S1 trên validation; B4 mới (hạng đổi); mục 3 chỉ giữ nhãn câu (văn bản ở README), thêm kiểm C1–C7; bỏ A6 và ô "kịch bản gần nhất"; mọi ô vẫn trống |
| 2026-12-22 | Phiên bản 1.2: công cụ, kiểm thử và wrapper đã xây; lệnh của mục 12 đóng băng; làm rõ theo báo cáo công cụ (điểm 1–15). Ở đây: dòng bước thử dùng `--limit-users 200 --no-write`; mục 0 thêm tệp đầu vào đã commit và mã thoát; T1 thêm hằng số mục 2, `run_id`, chạy lại theo từng tệp; T5 tách tensor / điểm số; mọi ô vẫn trống |
| 2026-12-22 | Phiên bản 1.3: công cụ đã phản biện (một cài đặt lại độc lập khớp trên bộ dữ liệu kiểm thử; M1, m1–m12, R1, R2) và đã sửa; 98 kiểm thử. Ở đây: ghi chú đọc (giá trị chưa làm tròn, `float_precision="round_trip"`, ô điền tay); mục 0 thêm năm đường dẫn, `FEDREC_FOUNDATION_V2_DATA_DIR`, `bundle_dir`, sha256 công cụ / kiểm thử / wrapper, `ARCHIVE_ROOT` và `archive_path_matches_run_json`, giờ bắt đầu điền tay, từ chối của wrapper, tệp tạm; T4 quần thể; T1 manifest bắt buộc, môi trường lần chạy lại; T5 bảng thay; mọi ô vẫn trống |
