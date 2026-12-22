# Kết quả — hàng người dùng của Baseline ở cấu hình đã chọn (chẩn đoán mô tả)

**Trạng thái: ĐÃ ĐIỀN 22/12/2026** từ `ANALYSIS.json` và `PER_USER.csv.gz` của commit `8158166` (lần chạy duy nhất, 22/12/2026 17:10 +0700, máy huấn luyện); trường hợp (iii). Mẫu theo `README.md` phiên bản 1.3 (22/12/2026). Chỉ điền các ô "—" và đánh dấu đúng một câu trường
hợp ở mục 3; không thêm ô, chỉ số hay tiêu chí sau khi xem số (ô không có ở đây thì không báo cáo). Nguồn số duy nhất: `ANALYSIS.json`,
`PER_USER.csv.gz` của thư mục này và các tệp đầu vào của README mục 2. Một kiểm tra tin cậy hỏng → không điền ô nào của mục 1–4; ghi lần
chạy ở mục 0 kèm lý do. Không đổi phán định nào của `../final_runs/RESULT.md`. Mọi số 4 chữ số thập phân. Ô theo seed: "42 / 43 / 44 /
TB" (TB = trung bình cộng ba giá trị theo seed; README mục 3). Trường hợp và dự đoán quyết định trên giá trị chưa làm tròn (README mục 5,
7). `PER_USER.csv.gz` giữ đủ độ chính xác `repr`: đọc bằng `float_precision="round_trip"`. Ô không có khóa JSON điền tay (danh sách:
`review/02_tool_review.md` của thư mục này, mục cuối). Phần log của lần chạy mà tác giả gửi: `RUN_LOG_EXCERPT.txt`.

## 0. Thông tin chạy

| Hạng mục | Giá trị |
|---|---|
| Commit đăng ký (README + RESULT) / phiên bản README có hiệu lực khi chạy | `f6d3acd` (22/12/2026 12:26 +0700, nhánh `feat/baseline-user-rows`); README phiên bản 1.3 (công cụ, kiểm thử, wrapper: `31c09b0`; xác nhận câu 3: `a557e51` = HEAD khi chạy) |
| Câu trả lời của tác giả cho README mục 13 (1 khối B; 2 quy tắc đưa vào; 3 chưa ai mở trạng thái hay tính đại lượng, kèm ngày; 4 D1, D2), ngày, dòng ở README mục 14 | 22/12/2026, README mục 14, dòng thứ nhất của hai dòng 1.3 cuối (nguyên văn: "Làm theo đề xuất của bạn cho cả bốn điểm"): (1) khối B thuộc phạm vi; (2) quy tắc đưa vào của mục 5 được xác nhận (câu chọn vào luận văn ở mọi trường hợp; chỉ GVHD có thể quyết định khác); (4) chấp nhận D1 và D2. Câu 3, dòng cuối của mục 14 (22/12/2026; nguyên văn: "Chưa ai nạp các tệp này cả"): chưa ai nạp các tệp `global_state_round_*.pt` của ba lần chạy Baseline để xem hay tính đại lượng nào của mục 3 |
| Điều kiện tiên quyết (README mục 6): máy; python / torch / numpy; luồng torch; `git diff --quiet 6a87dbd HEAD -- …` trên năm đường dẫn (phải: rỗng); `FEDREC_FOUNDATION_V2_DATA_DIR` (`preconditions.bundle_env_override`, phải: null) và `inputs.bundle_dir`; `git status --porcelain` (phải: sạch); 15 tệp đầu vào được theo dõi và không đổi so với HEAD (`preconditions.committed_inputs`); lần từ chối chạy nếu có (mã 2, lý do) | máy `bes-aimachine-02`; python 3.13.5 / torch 2.9.1+cu128 / numpy 2.2.6; luồng torch 1; `git_diff_quiet` = true (mã đăng ký `6a87dbd`, năm đường dẫn `code_paths`); `bundle_env_override` = null; `inputs.bundle_dir` = `/home/bes/Desktop/vinh/federated-learning/movie-recommendation-system/data/derived_v2`; `git_status_clean` = true; `committed_inputs`: 15 tệp được liệt kê; `registered` = true; lần từ chối: không có (không có lần chạy bị từ chối nào được báo cáo; nhật ký wrapper ghi `preconditions: PASS` ở bước thử và lần chạy đủ) |
| HEAD khi chạy; commit và sha256 của `scripts/thesis/v2_baseline_user_rows.py` (`tool_commit`, `tool_sha256`; phải = `39663a1c…` của README mục 12 hay một dòng ở README mục 14); sha256 kiểm thử và wrapper (phải = `a694535c…`, `e4e64c54…`); kiểm thử qua (số ca; đã phản biện: 98); `bash -n` của P2 | HEAD khi chạy (`preconditions.head`) = `a557e51390e76b9027bc1c8b18e705d90386ae42`; `tool_commit` = `a557e51390e76b9027bc1c8b18e705d90386ae42` (cùng commit); `tool_sha256` = `39663a1c188cc5ebf7b7025bb22ebd0a8164d81866310f4afccf455899164264` (= README mục 12). Tính lại trên laptop ở HEAD `e4e72c5` (22/12/2026): `sha256sum` kiểm thử = `a694535c4a4cae5df2eb3e7b99b16998b633eb585a722c65e2a4a023b0d6d87e`, wrapper = `e4e64c54a8d01025fbbe3a558dcb8fe48b119e8e0cf9f14daf522eb1cefea713` (= README mục 12; ba tệp không đổi từ commit `31c09b0`, trước lần chạy). `python -m pytest scripts/foundation/tests/test_v2_baseline_user_rows.py -q` trên laptop ở `e4e72c5`: **97 qua, 1 hỏng** trong 7.86 s (98 ca); ca hỏng `test_m1_the_registered_settings_write_only_into_the_registered_folder` báo `Refused: outputs: ANALYSIS.json, PER_USER.csv.gz already in …/results/federated_v2/baseline_user_rows: a registered output is never overwritten`, tức từ chối vì hai tệp đầu ra đã có sau lần chạy. **Sửa sau lần chạy** (README mục 14 và mục 6 ở đây, dòng cuối): chỉ tệp kiểm thử đổi, sha256 mới `03d5243754a336f3…`, 98 qua; công cụ và wrapper giữ sha256 của README mục 12. `bash -n` của wrapper: mã 0 |
| `sha256sum -c --quiet MANIFEST.sha256` của ba mục | nhật ký wrapper (phần tác giả gửi): `ok: seed 42 manifest verified`, `ok: seed 43 manifest verified`, `ok: seed 44 manifest verified`. Các dòng trước đó của nhật ký không có trong phần log tác giả gửi |
| Đường: kho lưu trữ; `ARCHIVE_ROOT` và thư mục đã giải (nhật ký wrapper; NOTE nếu ghi đè); `archive_path_matches_run_json` ba seed (false → mục 5); tệp nào được thay bằng chạy lại dự phòng (seed, lý do: thiếu / sai checksum), môi trường của lần chạy lại, `wall_clock_seconds`, thư mục tạm đã xóa chưa ("không có" nếu không) | `route` = `archive` (kho lưu trữ), `reexecuted` = null. Dòng `ARCHIVE_ROOT` và thư mục đã giải của nhật ký wrapper: không có trong phần log tác giả gửi; thư mục đọc theo `ANALYSIS.json` (`archive_path_read`): `/mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/baseline/seed42`, `…/seed43`, `…/seed44`. `archive_path_matches_run_json`: True / True / True (true / true / true). Tệp thay bằng chạy lại: không có (`replaced` = null ở ba seed; hai tệp mỗi seed `source` = `archive`); môi trường lần chạy lại: không có; thư mục tạm: không có. `wall_clock_seconds`: tổng 9.5 s (kiểm tra 2.0, khối A 0.4, chấm khối B 3.1, bảng thay 0.0, thống kê 4.0) |
| Bước thử (`--limit-users 200 --no-write`, chỉ OWN): ngày giờ, mã thoát, ĐẠT / HỎNG của T4, T1, T2, T5 và T3 trên 200 người dùng, thời gian OWN | 22/12/2026 17:10:08 +0700 (nhật ký wrapper, dòng đầu bước 1); `preconditions: PASS`; T4 PASS (0.0 s), T1 PASS (0.0 s), T2 PASS (0.3 s), T5 PASS (0.0 s), T3 PASS (0.1 s, 200 người dùng đầu); dòng thời gian: "OWN 0.1 s for 200 users x 2 lists x 3 seeds; estimated OWN on every user 2 s; Block B about 3 x that = 5 s; probe total 0.5 s"; "probe: PASS (nothing written)". Mã thoát: không có trong phần log tác giả gửi (log không in mã thoát) |
| Lần chạy đủ: bắt đầu (điền tay, từ nhật ký wrapper) / kết thúc (`created_at`, giờ địa phương của máy), `wall_clock_seconds.total`; commit của `ANALYSIS.json` và `PER_USER.csv.gz` | bắt đầu 22/12/2026 17:10:10 +0700 (nhật ký wrapper, dòng đầu bước 2) / kết thúc `created_at` = 2026-12-22T17:10:20+0700; `wall_clock_seconds.total` = 9.5 s; nhật ký: chấm khối B 3.1 s, bước 3 (commit, push) 17:10:20 +0700, DONE 17:10:25 +0700; commit đầu ra `8158166` (đúng hai tệp, một commit trên `a557e51`) |
| Lần chạy bị từ chối, hủy hoặc lặp lại (ngày, mã thoát 2 / 3, điều kiện hay kiểm tra hỏng — kể cả `counts`, `derangement`, wrapper từ chối vì nhánh không upstream hay có commit chưa đẩy —, lý do; tệp tạm còn lại sau khi bị giết cứng; lặp chỉ khi hỏng do hạ tầng / môi trường trước khi tính đại lượng khối A/B nào) | không có: lần chạy được bắt đầu một lần bởi tác giả, không có lần bị từ chối, hủy hay lặp lại nào được báo cáo; không có tệp tạm `.ANALYSIS.json.*.tmp` / `.PER_USER.csv.gz.*.tmp` trong thư mục (kiểm trên laptop sau khi kéo về) |
| **Ai đã thấy số nào trước khi điền** (người, đại lượng, kênh, thời điểm; kể cả nhật ký wrapper và nhật ký runner lean của lần chạy lại, có số test; "không ai" nếu không) | Công cụ không in số khối A hay khối B (nhật ký wrapper chỉ có ĐẠT / HỎNG, thời gian và "no number printed"); tác giả dán phần cuối nhật ký (`tail -n 30`, 22/12/2026 17:11:30 +0700), không có số kết quả nào; người điều phối đọc `ANALYSIS.json` lần đầu trên laptop sau khi kéo về, 22/12/2026 (sau 17:11 +0700); người điền mẫu này đọc `ANALYSIS.json` và `PER_USER.csv.gz` sau đó. Nhật ký runner lean của lần chạy lại: không có (không chạy lại) |
| Báo cho GVHD (README mục 5, quy tắc đưa vào): ngày báo trường hợp, d̄, [L, U]; báo cùng báo cáo đang tạm giữ? | chưa báo (22/12/2026) |
| Quyết định của GVHD **không** đưa vào luận văn (chỉ GVHD; "không có" nếu không) và ngày | không có (GVHD chưa được báo, 22/12/2026) |
| Phản biện (methodology-critic, numbers-auditor): ngày, phát hiện, đã sửa | chưa có tại thời điểm điền (22/12/2026) |

## 0.1. Kiểm tra tin cậy (README mục 6, theo thứ tự chạy)

| # | Điều kiện | seed 42 | seed 43 | seed 44 | ĐẠT / HỎNG |
|---|---|---|---|---|---|
| T4 | `bundle_contract` = `84c2ce45…8c64dd`; sha256 chọn client = README cha 2.2.1 (`6c03de4e…` / `1548e4fb…` / `2171b92b…`); người dùng không ở vòng 1 = 5436; quần thể (`trust_checks.T4.population`): 364 người dùng có > 512 mục, nhóm 809 / 2322 / 2909 | contract = `84c2ce45…8c64dd` (đúng); sha256 chọn client `6c03de4e…` (đúng); không ở vòng 1: 5436; quần thể: 364 người dùng > 512 mục, nhóm 809 / 2322 / 2909 | contract = `84c2ce45…8c64dd` (đúng); sha256 chọn client `1548e4fb…` (đúng); không ở vòng 1: 5436; quần thể: 364 người dùng > 512 mục, nhóm 809 / 2322 / 2909 | contract = `84c2ce45…8c64dd` (đúng); sha256 chọn client `2171b92b…` (đúng); không ở vòng 1: 5436; quần thể: 364 người dùng > 512 mục, nhóm 809 / 2322 / 2909 | ĐẠT (0.01 s) |
| T1 | `_state_sha256` vòng 100 = `final_global_sha256` (`8c32c53c…edc7` / `f53bb1e7…8829` / `dee4cce4…cb82`); sha256 tệp vòng 1 và 100 = dòng `MANIFEST.sha256`; sha256 manifest = `6de41863…` / `9a6aeba1…` / `75738142…`; `RUN.json` (`classification` a, `lean_substituted` false, `crosscheck_identical` true); `CROSSCHECK.json` (`identical` true, hai hash bằng nhau); giá trị đã ghi = hằng số README mục 2; `run_id` là lần thử Flower thành công duy nhất; `MANIFEST.sha256` có mặt (bắt buộc ở cả hai đường); nếu chạy lại (theo từng tệp): tệp nào lấy từ thư mục chạy lại, môi trường của lần chạy lại = giá trị đăng ký, và các kiểm tra thêm của README mục 6 | `20261217-084644-295fb7`; `_state_sha256` vòng 100 = `final_global_sha256` = `8c32c53c…edc7` (đúng); tệp vòng 1 và 100 = dòng manifest (đúng; `source` archive); sha256 manifest = `6de41863…` (= đã ghi, đúng); `RUN.json`: classification a, lean_substituted false, crosscheck_identical true; `CROSSCHECK.json`: không có khóa riêng trong `ANALYSIS.json` (chỉ `status: pass` của T1); manifest có mặt; chạy lại: không | `20261217-140832-d54083`; `_state_sha256` vòng 100 = `final_global_sha256` = `f53bb1e7…8829` (đúng); tệp vòng 1 và 100 = dòng manifest (đúng; `source` archive); sha256 manifest = `9a6aeba1…` (= đã ghi, đúng); `RUN.json`: classification a, lean_substituted false, crosscheck_identical true; `CROSSCHECK.json`: không có khóa riêng trong `ANALYSIS.json` (chỉ `status: pass` của T1); manifest có mặt; chạy lại: không | `20261217-193421-fcc76f`; `_state_sha256` vòng 100 = `final_global_sha256` = `dee4cce4…cb82` (đúng); tệp vòng 1 và 100 = dòng manifest (đúng; `source` archive); sha256 manifest = `75738142…` (= đã ghi, đúng); `RUN.json`: classification a, lean_substituted false, crosscheck_identical true; `CROSSCHECK.json`: không có khóa riêng trong `ANALYSIS.json` (chỉ `status: pass` của T1); manifest có mặt; chạy lại: không | ĐẠT (0.03 s) |
| T2 | 5436 người dùng không ở vòng 1: số hàng P^1 ≠ P^0 dựng lại (phải 0); số hàng `user_bias` vòng 1 ≠ ban đầu (phải 0) | 0 (trên 5436) / 0 | 0 (trên 5436) / 0 | 0 (trên 5436) / 0 | ĐẠT (0.38 s) |
| T5 | mọi tensor hữu hạn (trước T3); bảng thay S1, S2, S3 hữu hạn (sau T3, trước khối A); điểm số hữu hạn lúc chấm (OWN trong T3; S1–S3 trong khối B) | tensor hữu hạn: ban đầu / vòng 1 / vòng 100 đều không có tensor không hữu hạn; bảng thay S1, S2, S3: hữu hạn (nhật ký wrapper, một dòng chung cho ba seed) | tensor hữu hạn: ban đầu / vòng 1 / vòng 100 đều không có tensor không hữu hạn; bảng thay S1, S2, S3: hữu hạn (nhật ký wrapper, một dòng chung cho ba seed) | tensor hữu hạn: ban đầu / vòng 1 / vòng 100 đều không có tensor không hữu hạn; bảng thay S1, S2, S3: hữu hạn (nhật ký wrapper, một dòng chung cho ba seed) | ĐẠT (0.01 s); điểm số lúc chấm: không có khóa theo seed, chỉ ghi chung "checked at every scoring" (công cụ thoát mã 0, không điểm nào không hữu hạn) |
| T3 | số người dùng có `valid_rank` / `test_rank` khác `per_user.csv` (phải 0 / 0) | 0 / 0 (trên 6040) | 0 / 0 (trên 6040) | 0 / 0 (trên 6040) | ĐẠT (1.46 s) |

Đầu vào đã kiểm (`ANALYSIS.json` → `inputs`):

| seed | `_state_sha256` vòng 100 | sha256 tệp vòng 1 | sha256 tệp vòng 100 | sha256 của `MANIFEST.sha256` |
|---|---|---|---|---|
| 42 | `8c32c53c983f43193cc6b5d184903173ffda1e85d4408016eb9ed7d3ce34edc7` | `9cb724e851cf85b087c449e4f6269d60aaed737030d6495f0f4abb061014504b` | `6132ae89bc71760f8e4dc60e161589073bda2d4a79708ba01dc31834cbf74d4c` | `6de418631c21d82072319d90049b5cda7bb942f2d2f6d481f9b70b5905da178b` |
| 43 | `f53bb1e7d51f39a1de08bd9a1ab3872216256382629130c0b0c6445a8d708829` | `a37fb74f8caa52de168031a0b2a75052ab08b44392baa1cfda1cf2d5bb2604d0` | `045e8cfb6921aa0d3fce0050bf8b11183a23a2a6b134110ffa27f3152f09f3a2` | `9a6aeba1899de80cba173984663f4fc781ccfd822551740a1c60d7c4dc86d06e` |
| 44 | `dee4cce479a46a9d8a3ea723e35a34191b792d05612fefadddcc6cbbd4bccb82` | `ae8a8f70ab3c656e83323d4faaecb997bf43ac913206c62bf60eeae3f42c5d62` | `e6acfc6b2a87e6f6dbae831d87751774c96e85478564b2967918c3759009d841` | `757381426b9e7159cbe23b1fa861173efb4b228e2d0b15cdd81dd126d43e3dd0` |

Phép hoán vị S3 (`ANALYSIS.json` → `derangement`): seed 42, trong nhóm, một vòng; `donor_sha256` `fece5ea24ccc1cf7dc6a6d27c4905c759042700afcf6bf41b16fe313075aaa80`; số điểm bất động 0 (phải 0);
số người dùng nhận hàng của người khác nhóm 0 (phải 0).

## 1. Khối A — độ dịch của hàng người dùng

### Bảng A1. Theo nhóm (ô: 42 / 43 / 44 / TB)

| Đại lượng | toàn bộ (6040) | sparse (809) | medium (2322) | dense (2909) |
|---|---|---|---|---|
| r_u trung vị | 0.3656 / 0.3734 / 0.3653 / 0.3681 | 0.0710 / 0.0686 / 0.0697 / 0.0698 | 0.1929 / 0.1960 / 0.1897 / 0.1928 | 1.0393 / 1.0508 / 1.0253 / 1.0385 |
| r_u trung bình | 0.9465 / 0.9549 / 0.9469 / 0.9494 | 0.0736 / 0.0726 / 0.0741 / 0.0735 | 0.2203 / 0.2238 / 0.2214 / 0.2218 | 1.7688 / 1.7838 / 1.7688 / 1.7738 |
| r_u phân vị 10 | 0.0779 / 0.0766 / 0.0780 / 0.0775 | 0.0449 / 0.0444 / 0.0467 / 0.0454 | 0.0964 / 0.0942 / 0.0962 / 0.0956 | 0.4195 / 0.4442 / 0.4286 / 0.4308 |
| r_u phân vị 90 | 2.5467 / 2.6140 / 2.6173 / 2.5927 | 0.1049 / 0.1072 / 0.1107 / 0.1076 | 0.3849 / 0.3922 / 0.3860 / 0.3877 | 3.8923 / 3.9270 / 3.8373 / 3.8855 |
| tỷ lệ r_u > 1 | 0.2477 / 0.2500 / 0.2467 / 0.2481 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.5143 / 0.5191 / 0.5122 / 0.5152 |
| tỷ lệ r_u < 0.1 | 0.1596 / 0.1619 / 0.1584 / 0.1600 | 0.8690 / 0.8677 / 0.8566 / 0.8644 | 0.1124 / 0.1184 / 0.1137 / 0.1148 | 0.0000 / 0.0003 / 0.0000 / 0.0001 |
| trung vị ‖p_u^100‖ / ‖p_u^0‖ | 1.0610 / 1.0644 / 1.0607 / 1.0620 | 1.0017 / 1.0018 / 1.0018 / 1.0018 | 1.0154 / 1.0167 / 1.0168 / 1.0163 | 1.4609 / 1.4659 / 1.4519 / 1.4596 |
| trung vị cos(p_u^100, p_u^0) | 0.9395 / 0.9372 / 0.9395 / 0.9388 | 0.9975 / 0.9977 / 0.9976 / 0.9976 | 0.9822 / 0.9814 / 0.9827 / 0.9821 | 0.7073 / 0.7044 / 0.7070 / 0.7062 |
| Spearman(r_u, n_u) | 0.9673 / 0.9658 / 0.9651 / 0.9661 | 0.4737 / 0.4768 / 0.4751 / 0.4752 | 0.8039 / 0.7910 / 0.7897 / 0.7949 | 0.9105 / 0.9082 / 0.9046 / 0.9078 |
| Spearman(r_u, k_u) | 0.1930 / 0.2085 / 0.2016 / 0.2010 | 0.6517 / 0.6726 / 0.6829 / 0.6691 | 0.4406 / 0.4629 / 0.4807 / 0.4614 | 0.2942 / 0.2679 / 0.2977 / 0.2866 |

### Bảng A2. Mức bảng

| Đại lượng | seed 42 | seed 43 | seed 44 | TB |
|---|---|---|---|---|
| mean\|P^100\| / mean\|P^0\|, cả bảng | 1.5573 | 1.5649 | 1.5589 | 1.5604 |
| mean\|P^100\| / mean\|P^0\|, bỏ 364 người dùng có > 512 mục | 1.2936 | 1.2976 | 1.2922 | 1.2945 |
| `ratio_to_xavier` của P^100 | 1.5594 | 1.5660 | 1.5584 | 1.5613 |
| `ratio_to_xavier` của P^0 (dựng lại) | 1.0013 | 1.0007 | 0.9997 | 1.0006 |
| đối chiếu E3: Baseline cũ `e81518`, `ratio_to_xavier` bảng người dùng, vòng tốt nhất | 1.0010 | 1.0010 | 1.0010 | 1.0010 |
| trung vị ‖p_u^100‖ (`row_norm_q50`) | 0.1571 | 0.1575 | 0.1570 | 0.1572 |
| ‖p̄^100‖ | 0.0060 | 0.0077 | 0.0061 | 0.0066 |
| ‖p̄^100‖ / trung vị ‖p_u^100‖ | 0.0381 | 0.0489 | 0.0387 | 0.0419 |
| trung vị ‖q_i^100‖ (`row_norm_q50` của `item_embeddings.weight`) | 61.7017 | 61.9332 | 62.3425 | 61.9925 |
| độ lệch chuẩn của `item_bias.weight` vòng 100 (ddof = 1) | 34.4289 | 34.9372 | 35.0679 | 34.8113 |
| max\|Δ\| của `user_bias.weight` (vòng 0 → 100) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| \|Δ\| của `global_bias` (vòng 0 → 100) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 2. Khối B — tác dụng của hàng người dùng lên xếp hạng

### Bảng B1. NDCG@10 trung bình (ô: 42 / 43 / 44 / TB)

| Biến thể | danh sách | toàn bộ | sparse | medium | dense |
|---|---|---|---|---|---|
| OWN (phải = 0.2366 / 0.2339 / 0.2357 / 0.2354 ở toàn bộ; `MAIN_TABLE.csv`) | test | 0.2366 / 0.2339 / 0.2357 / 0.2354 | 0.2704 / 0.2647 / 0.2662 / 0.2671 | 0.2451 / 0.2421 / 0.2424 / 0.2432 | 0.2205 / 0.2188 / 0.2218 / 0.2204 |
| S1 MEAN | test | 0.2252 / 0.2244 / 0.2240 / 0.2245 | 0.2705 / 0.2653 / 0.2675 / 0.2678 | 0.2411 / 0.2392 / 0.2392 / 0.2398 | 0.1999 / 0.2013 / 0.1998 / 0.2003 |
| S2 INITIAL | test | 0.2246 / 0.2229 / 0.2229 / 0.2235 | 0.2701 / 0.2643 / 0.2640 / 0.2661 | 0.2403 / 0.2383 / 0.2382 / 0.2389 | 0.1994 / 0.1992 / 0.1992 / 0.1993 |
| S3 OTHER | test | 0.2212 / 0.2202 / 0.2209 / 0.2208 | 0.2712 / 0.2667 / 0.2680 / 0.2686 | 0.2413 / 0.2378 / 0.2397 / 0.2396 | 0.1913 / 0.1932 / 0.1929 / 0.1925 |
| OWN | validation | 0.2512 / 0.2512 / 0.2502 / 0.2509 | 0.2844 / 0.2807 / 0.2812 / 0.2821 | 0.2640 / 0.2636 / 0.2634 / 0.2636 | 0.2317 / 0.2331 / 0.2311 / 0.2320 |
| S1 MEAN | validation | 0.2369 / 0.2382 / 0.2383 / 0.2378 | 0.2815 / 0.2822 / 0.2805 / 0.2814 | 0.2594 / 0.2592 / 0.2595 / 0.2594 | 0.2065 / 0.2093 / 0.2098 / 0.2085 |

### Bảng B2. X − OWN trên danh sách test (`paired_quantities`; p và bootstrap chỉ mô tả)

"tăng / bằng / giảm" do công cụ đếm trên d(u) của NDCG@10; cột kiểm: `n_nonzero` = tăng + giảm (phải: có).

| X | nhóm | n | d̄ NDCG@10 | SE_ng | s_D | [L, U] | [bootstrap] | D_42 / D_43 / D_44 | hiệu HR@10 [bootstrap] | tăng / bằng / giảm | `n_nonzero` (= tăng + giảm?) | p Wilcoxon hai phía |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | toàn bộ | 6040 | -0.0109 | 0.0011 | 0.0012 | [-0.0133, -0.0084] | [-0.0130, -0.0087] | -0.0114 / -0.0095 / -0.0117 | -0.0211 [-0.0257, -0.0165] | 711 / 4139 / 1190 | 1901 (= 711 + 1190: có) | 7.46e-32 |
| S1 | sparse | 809 | +0.0006 | 0.0012 | 0.0006 | [-0.0018, +0.0031] | [-0.0017, +0.0030] | +0.0001 / +0.0006 / +0.0012 | +0.0029 [-0.0029, +0.0091] | 84 / 627 / 98 | 182 (= 84 + 98: có) | 0.9692 |
| S1 | medium | 2322 | -0.0033 | 0.0007 | 0.0006 | [-0.0049, -0.0018] | [-0.0048, -0.0020] | -0.0040 / -0.0029 / -0.0032 | -0.0073 [-0.0109, -0.0037] | 243 / 1735 / 344 | 587 (= 243 + 344: có) | 1.70e-06 |
| S1 | dense | 2909 | -0.0201 | 0.0021 | 0.0023 | [-0.0248, -0.0153] | [-0.0241, -0.0161] | -0.0205 / -0.0176 / -0.0220 | -0.0387 [-0.0473, -0.0303] | 384 / 1777 / 748 | 1132 (= 384 + 748: có) | 1.01e-27 |
| S2 | toàn bộ | 6040 | -0.0119 | 0.0010 | 0.0009 | [-0.0142, -0.0097] | [-0.0140, -0.0100] | -0.0120 / -0.0110 / -0.0128 | -0.0228 [-0.0272, -0.0185] | 465 / 4466 / 1109 | 1574 (= 465 + 1109: có) | 4.65e-49 |
| S2 | sparse | 809 | -0.0010 | 0.0005 | 0.0011 | [-0.0025, +0.0006] | [-0.0019, -0.0000] | -0.0003 / -0.0004 / -0.0022 | -0.0025 [-0.0054, +0.0004] | 20 / 743 / 46 | 66 (= 20 + 46: có) | 0.0053 |
| S2 | medium | 2322 | -0.0043 | 0.0006 | 0.0005 | [-0.0055, -0.0030] | [-0.0054, -0.0032] | -0.0048 / -0.0038 / -0.0043 | -0.0085 [-0.0115, -0.0056] | 101 / 1920 / 301 | 402 (= 101 + 301: có) | 1.12e-19 |
| S2 | dense | 2909 | -0.0211 | 0.0020 | 0.0015 | [-0.0254, -0.0168] | [-0.0250, -0.0172] | -0.0211 / -0.0197 / -0.0226 | -0.0399 [-0.0482, -0.0315] | 344 / 1803 / 762 | 1106 (= 344 + 762: có) | 1.50e-32 |
| S3 | toàn bộ | 6040 | -0.0146 | 0.0014 | 0.0008 | [-0.0174, -0.0118] | [-0.0172, -0.0119] | -0.0154 / -0.0137 / -0.0148 | -0.0279 [-0.0335, -0.0222] | 882 / 3835 / 1323 | 2205 (= 882 + 1323: có) | 3.06e-29 |
| S3 | sparse | 809 | +0.0015 | 0.0014 | 0.0006 | [-0.0013, +0.0043] | [-0.0012, +0.0042] | +0.0008 / +0.0019 / +0.0018 | +0.0041 [-0.0029, +0.0111] | 111 / 582 / 116 | 227 (= 111 + 116: có) | 0.5612 |
| S3 | medium | 2322 | -0.0036 | 0.0008 | 0.0008 | [-0.0055, -0.0018] | [-0.0052, -0.0020] | -0.0038 / -0.0043 / -0.0028 | -0.0065 [-0.0106, -0.0023] | 298 / 1639 / 385 | 683 (= 298 + 385: có) | 2.56e-05 |
| S3 | dense | 2909 | -0.0279 | 0.0027 | 0.0020 | [-0.0336, -0.0222] | [-0.0331, -0.0226] | -0.0292 / -0.0256 / -0.0289 | -0.0540 [-0.0647, -0.0429] | 473 / 1614 / 822 | 1295 (= 473 + 822: có) | 1.53e-27 |

### Bảng B3. S1 − OWN trên danh sách validation (mô tả; cấu hình chọn trên validation của OWN, nên nghiêng về OWN)

| X | nhóm | n | d̄ NDCG@10 | SE_ng | s_D | [L, U] | [bootstrap] | D_42 / D_43 / D_44 | hiệu HR@10 [bootstrap] | tăng / bằng / giảm | `n_nonzero` (= tăng + giảm?) | p Wilcoxon hai phía |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | toàn bộ | 6040 | -0.0130 | 0.0011 | 0.0012 | [-0.0156, -0.0105] | [-0.0151, -0.0109] | -0.0143 / -0.0129 / -0.0119 | -0.0243 [-0.0286, -0.0199] | 659 / 4103 / 1278 | 1937 (= 659 + 1278: có) | 2.72e-48 |
| S1 | sparse | 809 | -0.0006 | 0.0008 | 0.0022 | [-0.0036, +0.0023] | [-0.0022, +0.0009] | -0.0028 / +0.0016 / -0.0007 | +0.0025 [-0.0012, +0.0062] | 70 / 641 / 98 | 168 (= 70 + 98: có) | 0.1513 |
| S1 | medium | 2322 | -0.0043 | 0.0007 | 0.0004 | [-0.0058, -0.0028] | [-0.0057, -0.0029] | -0.0046 / -0.0044 / -0.0039 | -0.0088 [-0.0128, -0.0049] | 220 / 1731 / 371 | 591 (= 220 + 371: có) | 4.03e-11 |
| S1 | dense | 2909 | -0.0235 | 0.0021 | 0.0019 | [-0.0282, -0.0187] | [-0.0277, -0.0193] | -0.0252 / -0.0238 / -0.0214 | -0.0441 [-0.0529, -0.0356] | 369 / 1731 / 809 | 1178 (= 369 + 809: có) | 1.80e-37 |

### Bảng B4. Hạng của mục test dưới S1 so với OWN (ô: 42 / 43 / 44 / TB)

| Đại lượng | toàn bộ | sparse | medium | dense |
|---|---|---|---|---|
| tỷ lệ người dùng có rank_S1 ≠ rank_OWN | 0.6215 / 0.6127 / 0.6225 / 0.6189 | 0.4796 / 0.4697 / 0.4549 / 0.4681 | 0.5108 / 0.4970 / 0.5103 / 0.5060 | 0.7494 / 0.7449 / 0.7587 / 0.7510 |
| trung vị \|rank_S1 − rank_OWN\| | 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 1.0000 / 0.0000 / 1.0000 / 0.6667 | 2.0000 / 2.0000 / 2.0000 / 2.0000 |

## 3. Quy tắc báo cáo (README mục 5)

| Đại lượng (S1 − OWN, test, toàn bộ) | Giá trị |
|---|---|
| d̄ / c = −d̄ / OWN (TB, test, toàn bộ) | -0.0109 / +0.0109 / 0.2354 |
| [L, U] / khoảng của c = [−U, −L] | [-0.0133, -0.0084] / [+0.0084, +0.0133] |
| D_42 / D_43 / D_44 | -0.0114 / -0.0095 / -0.0117 |
| Trường hợp: (i) L > −0.01 và U < 0.01; (ii+) U ≤ −0.01 và ba D_S < 0; (ii−) L ≥ 0.01 và ba D_S > 0; (iii) còn lại | **(iii)** (`reporting.case` = `iii`; trên giá trị chưa làm tròn: L = -0.013324221116507506 > −0.01 sai nên không (i); U = -0.00839967533602327 ≤ −0.01 sai nên không (ii+); L ≥ 0.01 sai nên không (ii−)) |
| Nếu (i): nhóm có khoảng nằm hẳn ngoài (−0.01, 0.01) (nhóm, trên / dưới; "không có" nếu không) | không áp dụng (trường hợp không phải (i); `group_outside_margin` = null) |
| Mệnh đề C1–C7 (README mục 5) còn nguyên văn trong `thesis/chapters/` lúc điền? (nếu không: dòng ở README mục 14 trước lần chạy) | HEAD `e4e72c506d2ad5f32fbc8b648af6efd175278071`, `thesis/chapters/*.tex` không có thay đổi chưa commit so với HEAD (22/12/2026; `git status` có sửa khác ở `thesis/scripts/` và `thesis/tables/numbers.tex`, không phải `chapters/`), so sau khi gộp khoảng trắng: C1 có (`03_methodology.tex`), C2 có (`04_experimental_setup.tex`), C3 có (`05_results.tex`), C4 có (`06_discussion.tex`), C5 có (`06_discussion.tex`), C6 có (`06_discussion.tex`), C7 có (`06_discussion.tex`); mỗi mệnh đề xuất hiện đúng một lần; cả bảy còn nguyên văn |

Đánh dấu đúng một trong (i), (ii+), (ii−), (iii) — hoặc (iv) nếu khối B đã bị bỏ trước lần chạy — và các câu đi kèm theo README mục 5
(văn bản các câu chỉ ở README mục 5; không viết lại):
- [ ] (i)
- [ ] (ii+), kèm câu tiền đề
- [ ] (ii−), kèm câu tiền đề
- [x] (iii)
- [ ] (iv) (chỉ khi khối B đã bị bỏ)
- [x] (luôn có, trừ (iv)) câu theo nhóm; [ ] kèm phần thêm cho nhóm nằm ngoài biên (chỉ ở (i))
- [x] (luôn có) câu khối A

Đoạn đưa vào luận văn, đặt ngay sau câu hệ quả của H2 (giữ nguyên văn), mở đầu "Một chẩn đoán đăng ký sau khi biết kết quả test (mô
tả):", điền số — tiếng Việt: Một chẩn đoán đăng ký sau khi biết kết quả test (mô tả): Ở cấu hình đã chọn của Baseline (K = 1, lr = 1.28, gộp phía phim theo hàng), trên MovieLens 1M, ba seed, phép đo không cho biết đóng góp của độ lệch khỏi hàng trung bình (bảng phim được huấn luyện cùng các hàng này) nhỏ hơn hay lớn hơn 0.01 NDCG@10: ước lượng -0.0109 ([-0.0133, -0.0084]; khoảng không chứa 0; theo seed -0.0114, -0.0095, -0.0117; OWN 0.2354). Theo nhóm (mô tả): sparse +0.0006 [-0.0018, +0.0031], medium -0.0033 [-0.0049, -0.0018], dense -0.0201 [-0.0248, -0.0153]; hạng của mục test đổi ở 0.6189 người dùng. Sau 100 vòng, hàng người dùng đã dịch khỏi khởi tạo một tỷ lệ trung vị 0.3681 chuẩn ban đầu (sparse 0.0698, medium 0.1928, dense 1.0385; 0.2481 người dùng dịch hơn chuẩn ban đầu); trung vị ‖p_u^100‖ / ‖p_u^0‖ là 1.0620; |·| trung bình của bảng người dùng bằng 1.5604 lần ban đầu (1.2945 khi bỏ 364 người dùng có hơn 512 mục huấn luyện).

— English (bản luận văn dùng), mở đầu "A diagnostic registered after the test results were known (descriptive):": A diagnostic registered after the test results were known (descriptive): At the selected configuration of the Baseline (K = 1, lr = 1.28, row-wise item aggregation), on MovieLens 1M, three seeds, the measurement does not tell whether the contribution of the deviation from the mean row (the item table was trained with these rows) is smaller or larger than 0.01 NDCG@10: -0.0109 ([-0.0133, -0.0084]; the interval excludes 0; per seed -0.0114, -0.0095, -0.0117; OWN 0.2354). By group (descriptive): sparse +0.0006 [-0.0018, +0.0031], medium -0.0033 [-0.0049, -0.0018], dense -0.0201 [-0.0248, -0.0153]; the rank of the test item changes for 0.6189 of the users. After 100 rounds the user rows had moved from their initialisation by a median of 0.3681 of their initial norm (sparse 0.0698, medium 0.1928, dense 1.0385; 0.2481 of the users by more than their initial norm); the median ratio ‖p_u^100‖ / ‖p_u^0‖ is 1.0620; the mean absolute entry of the user table is 1.5604 times its initial value (1.2945 without the 364 users with more than 512 training items).

## 4. Đối chiếu dự đoán (README mục 7; quyết định trên TB chưa làm tròn)

| # | Dự đoán | Quy tắc | Giá trị quyết định (TB; 42 / 43 / 44) | Ba seed cùng phía ngưỡng trung tâm? | Kết quả (Đúng / Sai / Không phân biệt) |
|---|---|---|---|---|---|
| A1 | trung vị r_u, sparse < 0.2 | Đúng < 0.18; Sai > 0.22 | 0.0698; 0.0710 / 0.0686 / 0.0697 | có (below / below / below) | **Đúng** |
| A2 | trung vị r_u, medium trong (0.1, 0.6) | Đúng ∈ [0.12, 0.58]; Sai < 0.08 hoặc > 0.62 | 0.1928; 0.1929 / 0.1960 / 0.1897 | có (inside / inside / inside) | **Đúng** |
| A3 | trung vị r_u, dense > 0.5 | Đúng > 0.52; Sai < 0.48 | 1.0385; 1.0393 / 1.0508 / 1.0253 | có (above / above / above) | **Đúng** |
| A4 | mean\|P^100\| / mean\|P^0\| (cả bảng) > 1.15 | Đúng > 1.2; Sai < 1.1 | 1.5604; 1.5573 / 1.5649 / 1.5589 | có (above / above / above) | **Đúng** |
| A5 | `user_bias.weight`, `global_bias` đúng không đổi | Đúng: cả hai = 0 ở ba seed; Sai: khác 0 ở seed nào đó | user_bias max\|Δ\| = 0.0000 / 0.0000 / 0.0000; global_bias \|Δ\| = 0.0000 / 0.0000 / 0.0000 | không áp dụng | **Đúng** |
| B1 | S1 − OWN, test, toàn bộ: trường hợp (i) | Đúng (i); Sai (ii+) / (ii−); KPB (iii) | d̄ = -0.0109, [-0.0133, -0.0084]; D = -0.0114 / -0.0095 / -0.0117; trường hợp (iii) | không áp dụng | **Không phân biệt** |
| B2 | S3 − OWN, test, dense: âm | Đúng: d̄ < −0.001, U < 0, ba D_S < 0; Sai: L ≥ −0.001 | d̄ = -0.0279, [-0.0336, -0.0222]; D = -0.0292 / -0.0256 / -0.0289 | không áp dụng | **Đúng** |
| B3 | S2 − OWN, test, toàn bộ: trong ±0.01 | Đúng: L > −0.01 và U < 0.01; Sai: U ≤ −0.01 hoặc L ≥ 0.01 | d̄ = -0.0119, [-0.0142, -0.0097] | không áp dụng | **Không phân biệt** |

## 5. Sai lệch so với README (khai báo; không có thì ghi "không có")

| # | Mục README | Đã đăng ký | Đã làm | Lý do | Trước / sau khi thấy số | Ảnh hưởng |
|---|---|---|---|---|---|---|
| 1 (ghi chú đọc, không phải sai lệch của lần chạy) | 3, số người dùng tăng / bằng / giảm | đếm theo d(u) > 0 / = 0 / < 0 của hiệu NDCG@10 đã trung bình ba seed | như đăng ký; công cụ dùng `v2_final._seed_mean` | Lượt kiểm số 22/12/2026: các số đếm này phụ thuộc thứ tự cộng dấu phẩy động của trung bình ba seed. Tính lại bằng một thứ tự cộng khác lệch 1–3 người dùng ở 11 dòng (ví dụ S1, test, toàn bộ: 713 / 4136 / 1191 thay cho 711 / 4139 / 1190); với ngưỡng hòa 1e-12 thì trùng với bảng B2, B3 | sau khi thấy số | chỉ các số đếm mô tả của bảng B2 và B3; không số nào vào câu của mục 3; không đổi trường hợp, khoảng hay dự đoán nào |

## 6. Nhật ký của tệp này

| Ngày | Thay đổi |
|---|---|
| 2026-12-22 | Mẫu tạo cùng `README.md` phiên bản 1.0; mọi ô trống |
| 2026-12-22 | Mẫu theo README 1.1 (phản biện B-1, M-1…M-6, m-1…m-9): thứ tự kiểm tra, điều kiện tiên quyết, T1 thêm, báo GVHD và quyết định của cô (mục 0); A1 thêm trung vị ‖p_u^100‖ / ‖p_u^0‖; A2 thêm tỷ số bỏ 364 người dùng nặng, ‖p̄^100‖; B1, B3 chỉ OWN / S1 trên validation; B4 mới (hạng đổi); mục 3 chỉ giữ nhãn câu (văn bản ở README), thêm kiểm C1–C7; bỏ A6 và ô "kịch bản gần nhất"; mọi ô vẫn trống |
| 2026-12-22 | Phiên bản 1.2: công cụ, kiểm thử và wrapper đã xây; lệnh của mục 12 đóng băng; làm rõ theo báo cáo công cụ (điểm 1–15). Ở đây: dòng bước thử dùng `--limit-users 200 --no-write`; mục 0 thêm tệp đầu vào đã commit và mã thoát; T1 thêm hằng số mục 2, `run_id`, chạy lại theo từng tệp; T5 tách tensor / điểm số; mọi ô vẫn trống |
| 2026-12-22 | Phiên bản 1.3: công cụ đã phản biện (một cài đặt lại độc lập khớp trên bộ dữ liệu kiểm thử; M1, m1–m12, R1, R2) và đã sửa; 98 kiểm thử. Ở đây: ghi chú đọc (giá trị chưa làm tròn, `float_precision="round_trip"`, ô điền tay); mục 0 thêm năm đường dẫn, `FEDREC_FOUNDATION_V2_DATA_DIR`, `bundle_dir`, sha256 công cụ / kiểm thử / wrapper, `ARCHIVE_ROOT` và `archive_path_matches_run_json`, giờ bắt đầu điền tay, từ chối của wrapper, tệp tạm; T4 quần thể; T1 manifest bắt buộc, môi trường lần chạy lại; T5 bảng thay; mọi ô vẫn trống |
| 2026-12-22 | Điền từ đầu ra của lần chạy (commit `8158166`): mọi kiểm tra tin cậy đạt; trường hợp (iii); dự đoán A1–A5 và B2 đúng, B1 và B3 không phân biệt; đếm lại độc lập từ `PER_USER.csv.gz` khớp `ANALYSIS.json`. Sau lần chạy, một kiểm thử (`test_m1_the_registered_settings_write_only_into_the_registered_folder`) hỏng vì nó giả định thư mục đăng ký chưa có đầu ra (97 qua, 1 hỏng, như ghi ở mục 0); kiểm thử được sửa để đúng ở cả hai trạng thái, công cụ không đổi (sha256 `39663a1c…`), tệp kiểm thử mới có sha256 `03d52437…`, 98 qua |
| 2026-12-22 | Kiểm số (numbers-auditor): 262 ô của mục 1–4 tính lại, không lệch ô nào; khối A và B dựng lại từ `PER_USER.csv.gz` khớp `ANALYSIS.json` tới 1e-9; phép hoán vị S3 dựng lại từ cột `s3_donor` (0 điểm bất động, 0 người cho khác nhóm, cùng sha256). Một ghi chú đọc về số đếm tăng / bằng / giảm ghi ở mục 5 |
| 2026-12-22 | Phản biện (methodology-critic) sau khi điền: mục 3 viết đủ "ở cấu hình đã chọn" theo README mục 5 (hai thứ tiếng); ô kiểm thử của mục 0 trỏ tới phần sửa sau lần chạy; trích dẫn chuyển sang các tệp có trong git (`review/`, `RUN_LOG_EXCERPT.txt`). Không ô số nào đổi |
