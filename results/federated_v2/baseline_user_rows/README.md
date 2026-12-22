# Hàng người dùng của Baseline ở cấu hình đã chọn: độ dịch và tác dụng lên xếp hạng (chẩn đoán mô tả)

**Trạng thái: ĐÃ CHẠY** (một lần, 22/12/2026; mục 14; trường hợp (iii) ở `RESULT.md`). Đăng ký trước lần chạy, phiên bản 1.3, 22/12/2026 (mục 14); commit đăng ký: `f6d3acd` (nhánh `feat/baseline-user-rows`). Ràng buộc sau
khi tác giả trả lời mục 13; kết quả chỉ điền vào `RESULT.md` (ô không có trong mẫu thì không báo cáo); lần chạy đầu đóng băng mục 1–13.

**Vị thế.** (1) Đăng ký **sau** khi số test của 15 lần chạy cuối đã biết (`../final_runs/RESULT.md`, 18/12/2026) và sau phản biện
ngoài (`codex_feedbacks/feedback_v7.md` 2.2); theo người điều phối chưa ai mở trạng thái chung đã lưu của ba lần chạy Baseline hay tính
đại lượng nào ở đây (laptop không có `global_state_round_*.pt` nào, `find /` 22/12/2026; tác giả xác nhận: mục 13 câu 3): **chẩn đoán
mô tả**. (2) **Không đổi phán định nào** (H1, H2, "Nơi đặt", sàn như `../final_runs/RESULT.md`); câu chọn chỉ thay các mệnh đề "chưa
được đo" của mục 5. (3) Vào luận văn theo quy tắc của mục 5 (mọi trường hợp; chỉ GVHD quyết định khác), chờ tác giả xác nhận (mục 13
câu 2); đây là đăng ký riêng mà `../final_runs/README.md` dòng 766–767 đòi.

**Nguồn yêu cầu.** Câu hệ quả bắt buộc của H2 (`../final_runs/README.md` 7.3, 7.8, nguyên văn): "Bảng người dùng của Baseline được
gộp trung bình trên mọi client của vòng, nên Baseline gần như không có phần riêng cho người dùng: H2 so sánh một vector người dùng riêng
với một mô hình gần như không cá nhân hóa, không phải với một vector chung đã học." Tiền đề (thiết kế
`docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`, Giai đoạn 2, mục 12 điểm 1: "A baseline user row therefore moves
by about 1/604 of its local update per participation") lập luận cho lr nhỏ; luận văn ghi nó **chưa được đo** ở cấu hình chọn (bảy mệnh
đề, mục 5); `feedback_v7.md` 2.2 đề nghị không khẳng định nó. Tác giả, 22/12/2026: **đo**.

## 1. Câu hỏi

Ở cấu hình chọn của Baseline (K = 1, lr = 1.28, gộp phía phim theo hàng), sau 100 vòng: (A) hàng người dùng p_u dịch bao xa khỏi
khởi tạo; (B) thay hàng của mỗi người dùng bằng hàng trung bình (hoặc hàng ban đầu, hoặc hàng của người khác) làm NDCG@10 test đổi bao
nhiêu? **Dùng cho:** câu cố định của mục 5. **Không dùng cho:** đổi hay diễn giải lại phán định nào; chọn lại gì; so sánh phương pháp;
kết luận về lr, K hay quy tắc gộp khác. **Test là chính:** câu cần thay nói về H2, phán định trên test; không gì được chọn ở đây; cấu
hình được chọn theo NDCG@10 validation của chính OWN, nên hiệu X − OWN trên validation nghiêng về OWN (validation chỉ mô tả, chỉ S1).

## 2. Đầu vào cố định (đọc lại 22/12/2026 ở HEAD `c01f378` bằng Python chỉ đọc; không chạy mã mô hình nào)

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Ba lần chạy (Flower, loại (a)) | 42 `20261217-084644-295fb7`, 43 `20261217-140832-d54083`, 44 `20261217-193421-fcc76f`; `results.json`, `per_user.csv` đã commit | `../final_runs/runs/baseline/seed<S>/flower/baseline/<run_id>/` |
| Cấu hình | `baseline`; `local_epochs` 1, `lr` 1.28 (biên trên của dải đã thử: cờ của tinh chỉnh), `embedding_dim` 64, `dropout` 0.1, `batch_size` 256, `num_negatives` 1, Adam dựng lại mỗi lượt, μ = 0; `item_aggregation` rowwise, `weight_policy` num_positives; 6040 client, 604 mỗi vòng, 100 vòng; `save_states` all | `config` của `results.json` |
| `final_global_sha256` (= lean, = `CROSSCHECK.json`) | 42 `8c32c53c983f43193cc6b5d184903173ffda1e85d4408016eb9ed7d3ce34edc7`; 43 `f53bb1e7d51f39a1de08bd9a1ab3872216256382629130c0b0c6445a8d708829`; 44 `dee4cce479a46a9d8a3ea723e35a34191b792d05612fefadddcc6cbbd4bccb82` | `results.json` của Flower và lean |
| Trạng thái chung dùng | **chỉ** `global_state_round_001.pt` và `global_state_round_100.pt` mỗi seed (6 tệp, 2 536 409 B mỗi tệp, `../final_runs/README.md` mục 12), trong kho lưu trữ của máy trạm: `/mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/baseline/seed<S>/<run_id>/global/` (liên kết ngược từ thư mục lần chạy) | `RUN.json` → `private_state.archive_path`; `v2_final_queue.archive_item` |
| `MANIFEST.sha256` của mục (ở `…/baseline/seed<S>/`), sha256 của chính tệp | 42 `6de418631c21d82072319d90049b5cda7bb942f2d2f6d481f9b70b5905da178b`; 43 `9a6aeba1899de80cba173984663f4fc781ccfd822551740a1c60d7c4dc86d06e`; 44 `757381426b9e7159cbe23b1fa861173efb4b228e2d0b15cdd81dd126d43e3dd0` | `RUN.json` → `private_state.manifest_sha256` |
| Trạng thái ban đầu (không lưu; dựng lại) | `build_method("baseline", bundle, config.hparams, "cpu").initial_global(S)`; hàng người dùng đều trong [−b, b], b = √(6/6104) = 0.031352: chuẩn kỳ vọng 0.1448, \|·\| trung bình kỳ vọng 0.015676 (= mẫu số Xavier, `inspect_global_state.py` dòng 63–65); bias người dùng N(0, 0.01²); `global_bias` = 0 | `lean_run.py:39`; `v2_method.py:91–102`; `seeding.py` |
| Bundle | `data/derived_v2/`, contract `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd` (= `bundle_contract` của ba lần chạy); danh sách test, validation (`eval_lists.npz`); nhóm sparse 809 / medium 2322 / dense 2909 (`split.user_group`); n_u = `np.diff(split.train_indptr)`: trung bình 163.6, trung vị 94; trung vị theo nhóm 22 / 53 / 211; 1176 người dùng có > 256 mục (≥ 2 bước mỗi lượt), 364 có > 512 mục (đều dense) | `load_bundle_v2()` |
| Lấy mẫu | `selected_clients_per_round` (sha256 = `../final_runs/README.md` 2.2.1); mỗi seed 5436 người dùng không ở vòng 1; lượt tham gia k_u trung vị 10, từ 1 đến 22 / 22 / 23 (seed 42 / 43 / 44); Σ n_u một vòng 89 565–108 708 | `results.json` |
| Mã dùng lại (nhập, không chép) | `BaselineMethod.client_scores` (`v2_method.py:138–157`, eval, không dropout; dựng lại mô hình khi một tensor đổi, dòng 149); `rank_of_target`, `ndcg_at_k`, `hit_at_k` (`ranking.py`); `_state_sha256` (`server.py:136–143`); `v2_final.paired_quantities` (`v2_final.py:699`), `v2_final._seed_mean`; `gate_stats.wilcoxon_block`, `paired_bootstrap_ci` (qua `paired_quantities`); `inspect_global_state.summarise_state` | — |
| Mốc OWN phải trùng | NDCG@10 test của Baseline theo seed 0.236607 / 0.233921 / 0.235692, trung bình 0.235407 | `../final_runs/analysis/MAIN_TABLE.csv` |

**Đã biết trước (khai báo).** E1: Baseline dưới ItemPop trên test (0.2354 so với 0.2397); Baseline − ItemPop: sparse −0.0253, medium
−0.0134, dense +0.0089 (`MAIN_TABLE.csv`). E2: tinh chỉnh (validation, seed 7): Baseline ≤ 0.2388 ở mọi lr ≤ 0.32, 0.2504 ở điểm chọn;
so với điểm tốt nhất ở lr ≤ 0.32: sparse −0.0023, medium +0.0041, dense +0.0201; Personalized ở cùng điểm 0.2439 (`TUNING_TABLE.csv`;
`feedback_v7.md` 2.2). E3: Baseline cũ `e81518`: mean\|P\| / Xavier = 1.00098, vòng tốt nhất (`results/federated/baseline/
20260725-093704-e81518/phase0/global_state_scale_best.json`; Phụ lục E in 0.015691 so với 0.015676). E4: mọi số của `../final_runs/
RESULT.md`. E5: `train_loss_per_round` của ba lần chạy Flower: 0.74–0.75 ở vòng 1, 3.92 / 3.53 / 3.80 ở vòng cuối, 3.40–4.11 ở năm vòng
cuối. Không dự đoán nào dựa trên phán định H2.

## 3. Đại lượng (mỗi seed S, rồi trung bình cộng của ba giá trị theo seed, "TB"; trên toàn bộ 6040 người dùng và ba nhóm)

Ký hiệu: P^r = `user_embeddings.weight` (6040 × 64) của trạng thái vòng r; r = 0 là trạng thái ban đầu dựng lại; p_u = hàng u; tính
bằng float64. TB của một trung vị hay phân vị là trung bình của ba giá trị theo seed (không gộp người dùng).

**Khối A — theo nhóm G ∈ {toàn bộ, sparse, medium, dense}.** r_u = ‖p_u^100 − p_u^0‖₂ / ‖p_u^0‖₂: trung vị, trung bình, phân vị 10
và 90 (`np.percentile`, tuyến tính), tỷ lệ r_u > 1 và r_u < 0.1; trung vị của ‖p_u^100‖ / ‖p_u^0‖; trung vị của cos(p_u^100, p_u^0);
Spearman (`scipy.stats.spearmanr`) của r_u với n_u và với k_u (số vòng có u trong `selected_clients_per_round`).
**Khối A — mức bảng.** mean\|P^100\| / mean\|P^0\|, cả bảng và khi bỏ 364 người dùng có > 512 mục (thang trung bình nhạy với người dùng
nhiều mục nhất); `ratio_to_xavier` của P^100 và P^0 (`summarise_state`; so được với 1.00098 của E3); trung vị ‖p_u^100‖ (`row_norm_q50`);
‖p̄^100‖ (p̄ ở dưới) và tỷ số ‖p̄^100‖ / trung vị ‖p_u^100‖. Bối cảnh: trung vị ‖q_i^100‖ (`row_norm_q50` của `item_embeddings.weight`),
độ lệch chuẩn (ddof = 1) của `item_bias.weight` vòng 100, max\|Δ\| của `user_bias.weight` và \|Δ\| của `global_bias` từ vòng 0 đến
100 (đọc mã: cả hai nhận gradient đúng 0 dưới BPR vì triệt tiêu trong hiệu dương − âm; báo cáo giá trị tìm thấy).

**Khối B — tác dụng lên xếp hạng.** Chấm lại bằng `BaselineMethod.client_scores(state_X, {}, {}, u, candidates[u])` rồi
`rank_of_target(·, pos_index[u])`; `state_X` = trạng thái vòng 100 với `user_embeddings.weight` được thay (mọi tensor khác giữ nguyên).
**OWN** không thay (T3); **S1 MEAN** mọi hàng = p̄, trung bình đều của 6040 hàng của P^100 (float64, rồi float32): xếp hạng không phụ
thuộc người dùng (trừ làm tròn); **S2 INITIAL** P^0; **S3 OTHER** hàng của người khác **cùng nhóm**: `rng = np.random.default_rng(42)`
tạo trong hàm, lần lượt sparse, medium, dense, `perm = rng.permutation(người dùng của nhóm, tăng dần)`, `perm[k]` nhận hàng của
`perm[(k + 1) % m]` (một vòng, không điểm bất động), cùng cho ba seed, sha256 mảng người cho (int64) vào `ANALYSIS.json`. OWN, S1 chấm
trên **test và validation**; S2, S3 chỉ **test**. S1 giữ p̄, chỉ bỏ độ lệch p_u − p̄: c (mục 5) là đóng góp của **độ lệch khỏi hàng
trung bình**. Khi ‖p̄^100‖ / trung vị ‖p_u^100‖ nhỏ, S1 gần một hàng 0: xếp hạng gần như chỉ theo bias phim.

Báo cáo: NDCG@10 trung bình theo nhóm (theo seed, TB) của mỗi biến thể trên các danh sách đã chấm; X − OWN (mục 4), mỗi nhóm, trên
test cho S1, S2, S3 và trên validation cho S1; số tăng / bằng / giảm của d(u) = `_seed_mean(X) − _seed_mean(OWN)` (NDCG@10; công cụ đếm,
kiểm `n_nonzero` = tăng + giảm); riêng S1, test, theo nhóm: tỷ lệ hạng đổi (rank_S1 ≠ rank_OWN), trung vị \|rank_S1 − rank_OWN\|.

## 4. Thống kê (mô tả; chỉ khoảng của S1 − OWN trên test, toàn bộ, chọn câu ở mục 5)

`v2_final.paired_quantities(a = X, x = OWN)`, mảng (3, n) theo seed 42, 43, 44 của NDCG@10, HR@10, 1/rank: d̄ (trung bình của d(u)
đã trung bình ba seed), SE_ng = sd(d, ddof = 1)/√n, D_S = hiệu trung bình của seed S, s_D = sd(D_42, D_43, D_44; ddof = 1), **[L, U] =
d̄ ± 1.96·√(SE_ng² + s_D²/3)** (bản cha mục 1, 6 (ii)), bootstrap theo người dùng (10 000 lần, seed 42), hiệu HR@10 và bootstrap của nó,
p Wilcoxon hai phía (`gate_stats.wilcoxon_block`: xấp xỉ chuẩn, bỏ hiệu 0), `n_nonzero`. p và bootstrap **không quyết định gì**; không
Holm; MRR, Pratt, t qua seed chỉ vào `ANALYSIS.json`. Mọi số báo cáo 4 chữ số thập phân.

## 5. Quy tắc báo cáo (ràng buộc; chọn đúng một câu trong `RESULT.md`, không viết lại)

Đại lượng: [L, U] và D_S của **S1 − OWN, test, toàn bộ người dùng**; c = −d̄ = OWN − S1, **đóng góp của độ lệch khỏi hàng trung
bình**. Ba trường hợp loại trừ nhau và vét hết: **(i)** L > −0.01 và U < +0.01; **(ii)** U ≤ −0.01 và D_42, D_43, D_44 < 0 (**ii+**,
độ lệch giúp), hoặc L ≥ +0.01 và D_42, D_43, D_44 > 0 (**ii−**, độ lệch làm hại); **(iii)** còn lại. Trường hợp quyết định trên giá
trị **chưa làm tròn**; câu in 4 chữ số, nên một giá trị in −0.0100 có thể thuộc (i).

**Định cỡ (không phải ngưỡng).** Với nửa độ rộng của các so sánh trên toàn bộ người dùng ở bản cha (0.0037–0.0095, trung vị 0.0074;
`../final_runs/analysis/COMPARISONS.csv`), (i) cần \|d̄\| dưới khoảng 0.0005–0.0063, (ii) trên khoảng 0.0137–0.0195; nửa độ rộng của S1 −
OWN có thể khác. Điều kiện dấu theo seed được kéo theo bởi điều kiện khoảng khi s_D < 0.43 (max D_S ≤ d̄ + 1.155·s_D, U ≥ d̄ + 1.132·s_D),
tức với mọi giá trị thực tế; giữ để giống bản cha. Hệ số 1.96 với s_D²/3 (hai bậc tự do) là của bản cha, hẹp hơn một khoảng t.

**Quan hệ với câu đã đăng ký (ràng buộc).** Câu hệ quả của H2 (`../final_runs/README.md` 7.3, 7.8) giữ **nguyên văn** ở mọi trường hợp.
Câu chọn ở đây đặt ngay sau nó, mở đầu "Một chẩn đoán đăng ký sau khi biết kết quả test (mô tả):" / "A diagnostic registered after the
test results were known (descriptive):", và chỉ thay các mệnh đề "chưa được đo" sau (cây làm việc `thesis/chapters/`, 22/12/2026,
theo tệp và mệnh đề; ở 5.1 bằng câu chọn, ở chỗ khác bằng câu chọn hoặc một tham chiếu tới nó, không diễn giải thêm):

| # | Tệp, chỗ | Mệnh đề được thay (nguyên văn) |
|---|---|---|
| C1 | `03_methodology.tex`, "Baseline: all-global BPR-MF" | "how much user-specific signal the rows accumulate at the selected learning rate was not measured." |
| C2 | `04_experimental_setup.tex`, "Implementation" | "How much user-specific signal the rows accumulate at the selected learning rate (\RevSelBaselineLr) was not measured." |
| C3 | `05_results.tex`, 5.1, câu ngay sau `% reg:H2-consequence` | "and how far the rows moved at the Baseline's selected learning rate of \RevSelBaselineLr{} was not measured." |
| C4 | `06_discussion.tex`, 6.1 (H2) | "and was not measured at the Baseline's selected learning rate (Section~\ref{sec:res-main})" |
| C5 | `06_discussion.tex`, 6.1 (H2) | "whether the Baseline provides one at its selected learning rate was not measured." |
| C6 | `06_discussion.tex`, 6.4 | "how much user-specific signal the rows accumulate at the selected learning rate was not measured, so the pair may compare a private user vector with nearly none rather than with a learned shared one" |
| C7 | `06_discussion.tex`, 6.6 | "whether the averaged rows of the Baseline amount to one was not measured." |

Nếu văn bản luận văn đổi trước lần chạy, danh sách được cập nhật bằng một dòng ở mục 14 trước lần chạy. **Câu tiền đề**, chỉ thêm ở
(ii+) và (ii−): 'Tiền đề "gần như không có phần riêng cho người dùng" của câu trên không được phép đo này ủng hộ ở cấu hình đã chọn;
phán định H2 không đổi.' / 'The premise "almost no user-specific part" of the sentence above is not supported by this measurement at
the selected configuration; the verdict on H2 is unchanged.' Ở (i), (iii) không thêm câu nào về tiền đề. Không thuật ngữ hạ tầng;
không câu nào đổi phán định H2.

**Quy tắc đưa vào (chờ tác giả xác nhận, mục 13 câu 2).** Câu chọn theo mục 5 vào luận văn ở mọi trường hợp, thay đúng các mệnh đề
C1–C7. Kết quả (trường hợp, d̄, [L, U]) được báo cho GVHD cùng báo cáo đang tạm giữ, dù trường hợp nào. Chỉ GVHD có thể quyết định
không đưa vào; quyết định đó và ngày ghi ở `RESULT.md` mục 0.

**Chỗ trống.** "Ở cấu hình đã chọn" = "ở cấu hình đã chọn của Baseline (K = 1, lr = 1.28, gộp phía phim theo hàng), trên MovieLens 1M,
ba seed" / "at the selected configuration of the Baseline (K = 1, lr = 1.28, row-wise item aggregation), on MovieLens 1M, three seeds";
{OWN} = TB của OWN, test, toàn bộ; {d̄_S2}, {d̄_S3} = d̄ của S2 − OWN, S3 − OWN, test, toàn bộ; {d̄_G} [{L_G}, {U_G}] = S1 − OWN, test,
nhóm G; {q} = TB tỷ lệ hạng đổi của S1, test, toàn bộ; {r̃} / {r̃_s} / {r̃_m} / {r̃_d} = TB trung vị r_u, toàn bộ / sparse / medium /
dense; {share>1} = TB tỷ lệ r_u > 1, toàn bộ; {ρ̃} = TB trung vị ‖p_u^100‖ / ‖p_u^0‖, toàn bộ; {ratio} / {ratio_light} = TB mean\|P^100\| /
mean\|P^0\|, cả bảng / bỏ 364 người dùng có > 512 mục. Mọi số 4 chữ số thập phân; mỗi câu ghi mức OWN cạnh d̄.

| Câu | Tiếng Việt | English (bản luận văn dùng) |
|---|---|---|
| **(i)** | "Ở cấu hình đã chọn, hiệu ròng trên NDCG@10 test của việc thay hàng mỗi người dùng bằng hàng trung bình (bảng phim được huấn luyện cùng các hàng này) nằm trong ±0.01 trên toàn bộ người dùng: {d̄} ([{L}, {U}]; OWN {OWN})." | "At the selected configuration, the net effect on test NDCG@10 of replacing every user's row by the mean row (the item table was trained with these rows) lies within ±0.01 on all users: {d̄} ([{L}, {U}]; OWN {OWN})." |
| **(ii+)** | "Ở cấu hình đã chọn, độ lệch của hàng mỗi người dùng khỏi hàng trung bình nâng NDCG@10 trên mục test thêm {c} ([{−U}, {−L}], dương ở cả ba seed; OWN {OWN}): mô hình đã huấn luyện dùng một phần riêng theo người dùng có ích. Bảng phim được huấn luyện cùng các hàng này, nên đây không phải điểm của một mô hình huấn luyện không có phần riêng; phép đo không tách hàng khởi tạo khỏi độ dịch đã học (hàng ban đầu: {d̄_S2}; hàng của người khác cùng nhóm: {d̄_S3}; mô tả)." + câu tiền đề | "At the selected configuration, the deviation of each user's row from the mean row raises test NDCG@10 by {c} ([{−U}, {−L}], positive in all three seeds; OWN {OWN}): the trained model uses a user-specific part that helps. The item table was trained with these rows, so this is not the score of a model trained without a user-specific part; the measurement does not separate the initial rows from the learned displacement (initial row: {d̄_S2}; another user's row of the same group: {d̄_S3}; descriptive)." + premise sentence |
| **(ii−)** | "Ở cấu hình đã chọn, độ lệch của hàng mỗi người dùng khỏi hàng trung bình làm NDCG@10 trên mục test giảm {\|c\|} (bảng phim được huấn luyện cùng các hàng này): thay hàng mỗi người dùng bằng hàng trung bình làm nó tăng {d̄} ([{L}, {U}], ở cả ba seed; OWN {OWN}). Mô hình đã huấn luyện mang một phần riêng theo người dùng làm xếp hạng kém đi; phép đo không tách hàng khởi tạo khỏi độ dịch đã học (hàng ban đầu: {d̄_S2}; hàng của người khác cùng nhóm: {d̄_S3}; mô tả)." + câu tiền đề | "At the selected configuration, the deviation of each user's row from the mean row lowers test NDCG@10 by {\|c\|} (the item table was trained with these rows): replacing every user's row by the mean row raises it by {d̄} ([{L}, {U}], in all three seeds; OWN {OWN}). The trained model carries a user-specific part that harms the ranking; the measurement does not separate the initial rows from the learned displacement (initial row: {d̄_S2}; another user's row of the same group: {d̄_S3}; descriptive)." + premise sentence |
| **(iii)** | "Ở cấu hình đã chọn, phép đo không cho biết đóng góp của độ lệch khỏi hàng trung bình (bảng phim được huấn luyện cùng các hàng này) nhỏ hơn hay lớn hơn 0.01 NDCG@10: ước lượng {d̄} ([{L}, {U}]; khoảng {chứa / không chứa} 0; theo seed {D_42}, {D_43}, {D_44}; OWN {OWN})." | "At the selected configuration, the measurement does not tell whether the contribution of the deviation from the mean row (the item table was trained with these rows) is smaller or larger than 0.01 NDCG@10: {d̄} ([{L}, {U}]; the interval {includes / excludes} 0; per seed {D_42}, {D_43}, {D_44}; OWN {OWN})." |
| **Theo nhóm** (luôn có, sau câu của trường hợp) | "Theo nhóm (mô tả): sparse {d̄_s} [{L_s}, {U_s}], medium {d̄_m} [{L_m}, {U_m}], dense {d̄_d} [{L_d}, {U_d}]; hạng của mục test đổi ở {q} người dùng." Nếu là (i) mà khoảng của một nhóm nằm hẳn ngoài (−0.01, 0.01), thêm: "; ở nhóm {G}, khoảng nằm {trên / dưới} biên ({d̄_G} [{L_G}, {U_G}])" | "By group (descriptive): sparse {d̄_s} [{L_s}, {U_s}], medium {d̄_m} [{L_m}, {U_m}], dense {d̄_d} [{L_d}, {U_d}]; the rank of the test item changes for {q} of the users." / "; in the {G} group the interval lies {above / below} the margin ({d̄_G} [{L_G}, {U_G}])" |
| **Khối A** (luôn có) | "Sau 100 vòng, hàng người dùng đã dịch khỏi khởi tạo một tỷ lệ trung vị {r̃} chuẩn ban đầu (sparse {r̃_s}, medium {r̃_m}, dense {r̃_d}; {share>1} người dùng dịch hơn chuẩn ban đầu); trung vị ‖p_u^100‖ / ‖p_u^0‖ là {ρ̃}; \|·\| trung bình của bảng người dùng bằng {ratio} lần ban đầu ({ratio_light} khi bỏ 364 người dùng có hơn 512 mục huấn luyện)." | "After 100 rounds the user rows had moved from their initialisation by a median of {r̃} of their initial norm (sparse {r̃_s}, medium {r̃_m}, dense {r̃_d}; {share>1} of the users by more than their initial norm); the median ratio ‖p_u^100‖ / ‖p_u^0‖ is {ρ̃}; the mean absolute entry of the user table is {ratio} times its initial value ({ratio_light} without the 364 users with more than 512 training items)." |
| **(iv)** chỉ khi khối B bị bỏ trước lần chạy (dòng ở mục 14) | câu khối A, rồi "Tác dụng của độ dịch này lên xếp hạng không được đo." | Block-A sentence, then "The effect of this displacement on the ranking was not measured." |

## 6. Kiểm tra tin cậy (một kiểm tra hỏng là dừng; không ô kết quả nào được điền)

**Điều kiện tiên quyết (từ chối chạy, không phải kiểm tra hỏng):** máy `bes-aimachine-02`, python 3.13.5, torch 2.9.1+cu128, numpy
2.2.6 (= `run_environment` của `RUN.json`), luồng torch 1, `git diff --quiet 6a87dbd HEAD -- scripts/foundation/fedrec_foundation
federated-baseline-cf/federated_baseline_cf scripts/thesis/{v2_final,gate_stats,inspect_global_state}.py` (đúng ở `c01f378`),
`FEDREC_FOUNDATION_V2_DATA_DIR` không đặt (`inputs.bundle_dir` ghi thư mục bundle đã nạp), `git status --porcelain` sạch trên công cụ, hai thư mục đó,
`data/derived_v2`, `scripts/thesis/{__init__,v2_final,gate_stats,v2_equivalence_gate,v2_tuning,inspect_global_state}.py`; các tệp
đầu vào (`RUN.json`, `CROSSCHECK.json`, `results.json`, `per_user.csv` + `.meta.json` của ba seed) được git theo dõi, không đổi so với
HEAD, kiểm trước khi đọc trạng thái. Phiên bản so với hằng số trên (torch: `torch.__version__` = 2.9.1+cu128; `RUN.json` → `versions.torch`
ghi 2.9.1). Dòng lệnh luôn dùng giá trị đăng ký; giá trị khác chỉ qua API Python (kiểm thử), bị từ chối nếu ghi vào thư mục này; với
giá trị đăng ký, lần chạy đủ chỉ ghi vào thư mục này (`--out` khác → mã 2), bước thử không ghi đâu cả. **Đường:**
kho lưu trữ trên máy trạm là đường **duy nhất**; chỉ một tệp lưu trữ thiếu hay sai checksum mới được thay bằng một lần chạy lại runner
lean **trên cùng máy** (`lean_command` của `PLAN.json`, đổi `--save-states all`, `--out`), với các kiểm tra thêm của T1. **Thứ tự:**
T4, T1, T2, T5 (đầu vào), T3; chỉ khi cả năm qua mới tính khối A, B; trước đó công cụ không tính, in hay ghi đại lượng nào của khối A/B.

| # | Điều kiện (mỗi seed) |
|---|---|
| T4 | `bundle_contract` = `84c2ce45…8c64dd` (bundle nạp và ba `results.json`); sha256 của `json.dumps(selected_clients_per_round)` = `../final_runs/README.md` 2.2.1; quần thể đăng ký (mục 2): 5436 người dùng không ở vòng 1 (mỗi seed), 364 người dùng có > 512 mục, nhóm 809 / 2322 / 2909 |
| T1 | Danh tính theo **hash**: `_state_sha256(torch.load(global_state_round_100.pt))` = `final_global_sha256` đã ghi; sha256 tệp vòng 1 và 100 = dòng `<run_id>/global/global_state_round_{001,100}.pt` của `MANIFEST.sha256`; sha256 của `MANIFEST.sha256` = `private_state.manifest_sha256`; `RUN.json`: `classification` = "a", `lean_substituted` = false, `crosscheck_identical` = true; `CROSSCHECK.json`: `identical` = true, hai `final_global_sha256` bằng nhau; giá trị đã ghi = hằng số mục 2 (`final_global_sha256`, `manifest_sha256`), và `run_id` đã đăng ký là lần thử Flower thành công duy nhất của `RUN.json`. Mỗi tệp trạng thái đọc một lần, sha256 tính trên đúng các byte được nạp. `MANIFEST.sha256` bắt buộc ở cả hai đường (vắng → T1 hỏng). `archive_path_matches_run_json` so đường dẫn tuyệt đối của thư mục đọc (không giải liên kết) với `archive_path` của `RUN.json` như chuỗi; false (ví dụ `ARCHIVE_ROOT` của wrapper) → khai báo ở `RESULT.md` mục 5. Chạy lại (dự phòng), theo từng tệp: một tệp chỉ lấy từ thư mục chạy lại khi bản lưu trữ thiếu hay sai dòng manifest; `--states-dir` cho một seed có cả hai tệp khớp manifest → từ chối như lỗi tham số (mã 2), trước khi nạp trạng thái nào của seed đó (tệp chỉ được băm); môi trường trong `results.json` của lần chạy lại (máy, python, torch, numpy) = giá trị đăng ký; `final_global_sha256` và `_state_sha256` vòng 100 = giá trị đã ghi; tệp vòng 1 chạy lại không có hash riêng (chỉ các kiểm tra mức lần chạy của T1 và T2); `selected_clients_per_round`, `train_loss_per_round`, `in_loop` = của `results.json` Flower; sha256 `per_user.csv` = cả hai giá trị `per_user_csv_sha256` của `CROSSCHECK.json`; nhật ký in số test → ghi ở "ai đã thấy" |
| T2 | Với mọi người dùng không thuộc `selected_clients_per_round[0]` (5436), hàng P^1 = P^0 dựng lại từng bit (`torch.equal`), và hàng `user_bias.weight` vòng 1 = ban đầu (`aggregate_own_rows`, `aggregate.py:96–125`: chỉ đổi hàng của client tham gia; float32 → float64 → float32 không đổi giá trị) |
| T5 | Mọi tensor đã nạp hay dựng lại hữu hạn (trước T3); bảng thay S1, S2, S3 (và phép hoán vị) dựng và kiểm hữu hạn sau T3, trước khối A (không hữu hạn → dừng trước khối A; dòng trạng thái "substituted tables S1, S2, S3: finite", không số); điểm số kiểm lúc chấm: OWN trong T3, S1–S3 trong khối B — chỉ một **điểm** không hữu hạn ở khối B dừng công cụ (mã 3) sau khi khối A đã tính trong bộ nhớ, không in, không ghi tệp |
| T3 | OWN tái lập **đúng từng người dùng** `valid_rank` và `test_rank` của `per_user.csv` đã commit (6040 dòng) |

**Bước thử:** chỉ chấm OWN (hai danh sách, 200 người dùng đầu) sau T4, T1, T2, T5; chỉ in ĐẠT/HỎNG và thời gian; thời gian khối B ước
≈ 3 × thời gian OWN đủ (OWN, S1 hai danh sách; S2, S3 chỉ test). **Lặp lại** chỉ sau một hỏng do hạ tầng hay môi trường mà chưa đại
lượng nào của khối A/B được tính; ghi ở `RESULT.md` mục 0. Hỏng vì lý do khác: dừng; chỉ chạy lại sau một phiên bản mới (mục 14).

## 7. Dự đoán (ước lượng của phiên làm việc; có thể bị bác bỏ; quyết định trên TB; A1–A4 ghi thêm ba seed có cùng phía ngưỡng trung tâm không)

**Lập luận** (các kịch bản chỉ là lập luận, không có ô). Bước đầu của một Adam mới là lr·g/(\|g\| + ε), ≈ lr = 1.28 mỗi tọa độ khi \|g\|
≫ ε = 1e−8; đúng ở đây: μ = 0 và loss kết thúc ở 3.4–4.1 (E5), xa trên ln 2, nên nhiều cặp xếp sai. Một bước đổi một hàng 64 chiều một
chuẩn ≈ 10.2; một lượt có ⌈n_u/256⌉ bước; máy chủ nhân với w_u = n_u / Σn ≈ n_u / 99 000; chuẩn ban đầu ≈ 0.145: một lượt dịch ≈ 1.6% /
3.8% / 15% chuẩn ban đầu ở trung vị sparse / medium / dense (22 / 53 / 211 mục). Mô hình này tính lại với `selected_clients_per_round`
và n_u đã ghi (numpy, không phải mã mô hình, không lưu tệp): trung vị r sparse / medium / dense ≈ 0.05 / 0.12 / 0.49 nếu các bước ngẫu
nhiên, ≈ 0.15 / 0.37 / 1.6 nếu cùng hướng; mean\|P^100\| / mean\|P^0\| ≈ 1.20 (ngẫu nhiên theo bước), 1.41 (cùng hướng trong một lượt),
3.14–3.16 (cùng hướng), do 364 người dùng có > 512 mục chi phối; Spearman(r, n) 0.96–0.98 ở mọi kịch bản (không dự đoán). Phía phim: gộp
theo hàng chia thay đổi của một hàng phim chỉ cho các client đã chạm nó, nên bias và hàng phim dịch cỡ một lr mỗi bước, lớn hơn nhiều so
với p_u; Baseline gần ItemPop (E1). **Kịch bản B:** (α) phía phim chi phối: S1, S2, S3 ≈ OWN; (β) phần khởi tạo của p_u là nhiễu đáng
kể: S1 − OWN ≥ +0.01, S3 ≈ OWN; (γ) độ lệch riêng có ích: S1 − OWN ≤ −0.01, S3 − OWN < 0 ở dense. Kỳ vọng (α); B2 (của bản giao việc)
đi ngược (α).

Mọi dự đoán quyết định trên giá trị **chưa làm tròn** (bảng in 4 chữ số).

| # | Dự đoán | Đúng / Sai / Không phân biệt (KPB) | Bảng quyết định |
|---|---|---|---|
| A1 | Trung vị r_u, sparse < 0.2 | Đúng < 0.18; Sai > 0.22; còn lại KPB | `RESULT.md` bảng A1 |
| A2 | Trung vị r_u, medium trong (0.1, 0.6) | Đúng ∈ [0.12, 0.58]; Sai < 0.08 hoặc > 0.62; còn lại KPB | bảng A1 |
| A3 | Trung vị r_u, dense > 0.5 (**không chắc**: kịch bản ngẫu nhiên cho 0.49) | Đúng > 0.52; Sai < 0.48; còn lại KPB | bảng A1 |
| A4 | mean\|P^100\| / mean\|P^0\| (cả bảng) > 1.15 (khác 1.00098 của E3) | Đúng > 1.2; Sai < 1.1; còn lại KPB | bảng A2 |
| A5 | `user_bias.weight` và `global_bias` **đúng** không đổi từ vòng 0 đến 100 (nếu sai, phần dư g cho bước lr·\|g\|/(\|g\| + ε), cỡ lr chỉ khi \|g\| ≫ 1e−8) | Đúng: max\|Δ\| = 0 và \|Δ\| = 0 ở cả ba seed; Sai: khác 0 ở seed nào đó | bảng A2 |
| B1 | S1 − OWN, test, toàn bộ: trường hợp (i). **Không chắc** (kịch bản β) | Đúng: (i); Sai: (ii+) hoặc (ii−); KPB: (iii) | bảng B2, mục 3 |
| B2 | S3 − OWN, test, dense: âm. **Không chắc**: kịch bản α cho ≈ 0 | Đúng: d̄ < −0.001, U < 0 và ba D_S < 0; Sai: L ≥ −0.001; còn lại KPB | bảng B2 |
| B3 | S2 − OWN, test, toàn bộ: trong ±0.01 | Đúng: L > −0.01 và U < 0.01; Sai: U ≤ −0.01 hoặc L ≥ 0.01; còn lại KPB | bảng B2 |

## 8. Ngoài phạm vi; 9. Đầu ra (trong thư mục này)
Không vòng nào ngoài 0 (dựng lại), 1 (chỉ cho T2) và 100; phía phim chỉ có số bối cảnh của mục 3; không phương pháp khác; không chọn
lại gì; không thêm biến thể, nhóm hay chỉ số sau khi chạy; không trạng thái riêng (`initial_private` trả `{}`); không chẩn đoán ngoài ô.

| Tệp | Nội dung |
|---|---|
| `ANALYSIS.json` | `tool`, `tool_commit`, `tool_sha256`, `created_at`, `argv`, `route` (`archive`, hay tệp nào chạy lại), `preconditions`, `environment`, `inputs` (mỗi seed: `run_id`, `final_global_sha256` đã ghi, `_state_sha256` vòng 100, sha256 tệp vòng 1 và 100, dòng manifest, `manifest_sha256`), `trust_checks` {T4, T1, T2, T5, T3 theo thứ tự}, `derangement` {`seed`: 42, `construction`, `donor_sha256`}, `block_a` (mỗi seed + TB; nhóm; mức bảng), `block_b` {`means`, `comparisons` (đầu ra đủ của `paired_quantities`: S1, S2, S3 trên test, S1 trên validation, mỗi nhóm), `counts` (tăng, bằng, giảm, kiểm với `n_nonzero`), `rank_change` (S1, test, nhóm)}, `reporting` {`case`, `d_bar`, `low`, `high`, `d_seed`, `group_outside_margin`}, `predictions` {A1…A5, B1…B3} |
| `PER_USER.csv.gz` | `seed, user_idx, user_group, n_train, participations, norm_p0, norm_p100, r, cos, own_valid_rank, own_test_rank, s1_valid_rank, s1_test_rank, s2_test_rank, s3_test_rank, s3_donor`; 18 120 dòng; gzip `mtime` 0 |
| `RESULT.md` | mẫu điền (có sẵn) |

Cách đọc của công cụ (v1.2): khóa JSON sắp xếp; `trust_checks.order` = [T4, T1, T2, T5, T3]; `donor_sha256` = sha256 các byte int64
little-endian, thứ tự C, của `donor[u]` (người mà u nhận hàng vòng 100); ‖p̄^100‖ là chuẩn của hàng trung bình float64, S1 dùng hàng đó
ép float32; `same_side_of_central_threshold` (A1–A4): tâm A1 0.2, A3 0.5, A4 1.15 (đúng bằng tâm: không phía nào), A2 ba vùng ≤ 0.1,
(0.1, 0.6), ≥ 0.6; `group_outside_margin` chỉ ở (i) (null nếu khác), nhóm tính khi L_G ≥ 0.01 ("above") hay U_G ≤ −0.01 ("below");
Spearman trên đầu vào hằng là null; A5 "true" chỉ khi đúng 0, "indistinguishable" chỉ khi không hữu hạn (T5 loại trừ). Khóa siêu dữ liệu
khác được phép (`wall_clock_seconds`, `seconds` mỗi kiểm tra; `environment.code_sha256`; `block_a.population`; `reporting.{c, c_interval,
interval_includes_zero, own_test_all_mean_over_seeds}`; đường dẫn, `archive_path_matches_run_json`, `run_environment`, `replaced`,
`reexecution` trong `inputs`; `preconditions.committed_inputs`; `derangement.{fixed_points, cross_group}`; từ v1.3: `trust_checks.T4.population`,
`trust_checks.T4.<seed>.users_not_in_round_1`, `inputs.bundle_dir`, `inputs.<seed>.archive_path_read`, `inputs.<seed>.reexecution.environment`,
`preconditions.bundle_env_override`, `wall_clock_seconds.substituted_tables`); không khóa nào là đại lượng mới. Hai tệp đầu ra được ghi
vào tên tạm trong thư mục này rồi công bố cùng nhau, không ghi đè; một lỗi không để lại tệp nào (tệp tạm `.ANALYSIS.json.*.tmp`,
`.PER_USER.csv.gz.*.tmp` chỉ có thể còn sau khi tiến trình bị giết cứng).

## 10. Chi phí; 11. Quyết định của người thực hiện (minh bạch)

**Chi phí.** Đọc 6 tệp ≈ 15.2 MB; khối A dưới một giây; khối B 108 720 lần `client_scores` (3 seed × 6040 × 6 lượt chấm: OWN, S1 hai
danh sách; S2, S3 test); đo trên laptop ở đúng kích thước với trạng thái ngẫu nhiên (chỉ thời gian): lần chạy đủ dưới một phút, cộng
`sha256sum -c` của wrapper (1–3 phút, ước lượng); GPU = 0. Chạy lại dự
phòng: ≈ 11 phút (lean 623.8 / 638.4 / 648.4 s) và ≈ 254 MB đĩa mỗi seed. **Quyết định** (D3 của v1.0, chỉ là tham chiếu mục, đã vào mục 4):

| # | Bản giao việc / tệp khác | Ở đây | Hệ quả |
|---|---|---|---|
| D1 | Câu (ii): "Baseline có một phần riêng đã học (đóng góp dương hoặc âm, nêu dấu)" | (ii+) và (ii−) nói về "độ lệch khỏi hàng trung bình" của "mô hình đã huấn luyện", không kết luận "đã học"; cả hai nêu S2, S3 | hàng ban đầu độc lập với dữ liệu nhưng bảng phim đã khớp với nó, nên không dấu nào của c tách được phần khởi tạo khỏi phần đã học |
| D2 | S3: "một phép hoán vị không điểm bất động có seed của người dùng" | hoán vị trong từng nhóm, seed 42, một vòng | S3 giữ phân phối độ dịch của nhóm, chỉ bỏ sự khớp người dùng ↔ hàng |
| D4 | Ghi trạng thái `git status` của mã phân tích | cây bẩn hay mã khác `6a87dbd` → từ chối chạy | không chạy được trên mã chưa commit hay đã đổi |
| D5 | Hai đường (lưu trữ hoặc chạy lại) do tác giả chọn | chỉ đường lưu trữ; chạy lại chỉ dự phòng từng tệp, cùng máy, với các kiểm tra thêm của T1 | không có lựa chọn đường sau khi thấy gì |
| D6 | Phạm vi: tác giả duyệt "đo hàng dịch bao xa" | khối B là phần thêm của phiên làm việc | nếu bỏ khối B trước lần chạy: chỉ câu (iv) của mục 5 |
| D7 | Validation cho mọi so sánh | validation chỉ cho OWN và S1 (mô tả); S2, S3 chỉ test | cấu hình chọn trên validation của OWN nên hiệu trên validation nghiêng về OWN |

## 12. Kế hoạch chạy (lệnh đã đăng ký, đóng băng ở v1.2; công cụ đã phản biện và sửa ở v1.3)

**Điều kiện tiên quyết: đã có (22/12/2026, chưa commit).** P1: `scripts/thesis/v2_baseline_user_rows.py analyse` (lặp người dùng
**bên trong** mỗi (seed, biến thể) vì `client_scores` dựng lại mô hình khi một tensor đổi, `v2_method.py:149`; số tăng / bằng / giảm do
công cụ đếm, kiểm `n_nonzero` = tăng + giảm); `scripts/foundation/tests/test_v2_baseline_user_rows.py`: 98 ca, 98 qua (người điều phối
chạy lại): (a) lần chạy lean nhỏ trên bundle tổng hợp → T4, T1, T2, T5, T3 qua, OWN trùng `per_user.csv`; (b) sửa một hàng của người
không ở vòng 1 → T2 hỏng, không ghi, không in; (c) khác hash → T1 hỏng; (d) hoán vị không điểm bất động, trong nhóm, tất định; (e) không
hai điểm S1 nào cách nhau dưới 1e−4: hạng S1 = hạng khi bias người dùng bằng 0; (f) hàm chọn trường hợp với L, U, D **tổng hợp** (với giá
trị thật điều kiện dấu không đổi được trường hợp): L = −0.01 hay U = 0.01 → (iii), U ≤ −0.01 với một D_S ≥ 0 → (iii), L ≥ 0.01 với ba
D_S > 0 → (ii−); (g) từ chối khi đầu ra đã có; (h) thống kê qua `v2_final.paired_quantities`; (i) từ chối trước khi đọc trạng thái khi một
điều kiện tiên quyết sai. Mã đã đăng ký không đổi (`git diff --quiet 6a87dbd HEAD`); trên laptop lệnh đăng ký từ chối ở điều kiện tiên
quyết (máy, torch, numpy), mã 2, không ghi gì. P2: wrapper `.bug-investigation/run_v2_baseline_user_rows.sh`: `bash -n` qua, dừng sạch khi
kho lưu trữ vắng; đòi wrapper, công cụ, README, RESULT đã commit, không đổi, không gì đang staged, nhánh có upstream và không commit nào
chưa đẩy; in số luồng torch đo được, `ARCHIVE_ROOT`, thư mục đọc và đường dẫn đã giải (kèm NOTE khi ghi đè); chạy kiểm import, `sha256sum
-c` ba manifest, bước thử, lần chạy đủ, `git add` đúng hai tệp đầu ra, commit, push; không tự chạy dự phòng. **Đã phản biện (v1.3):**
một cài đặt lại độc lập khớp công cụ trên bộ dữ liệu kiểm thử; sha256 công cụ `39663a1c188cc5ebf7b7025bb22ebd0a8164d81866310f4afccf455899164264`,
kiểm thử `a694535c4a4cae5df2eb3e7b99b16998b633eb585a722c65e2a4a023b0d6d87e`, wrapper
`e4e64c54a8d01025fbbe3a558dcb8fe48b119e8e0cf9f14daf522eb1cefea713`; mã đăng ký trùng `6a87dbd` trên năm đường dẫn. Khối lệnh đã đăng ký:
```bash
MIN_FREE_GB=5 scripts/remote/start_run.sh .bug-investigation/run_v2_baseline_user_rows.sh baseline-user-rows
A=/mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/baseline; R=results/federated_v2/final_runs/runs/baseline
for S in 42 43 44; do (cd "$A/seed$S" && sha256sum -c --quiet MANIFEST.sha256) || exit 1; done
python scripts/thesis/v2_baseline_user_rows.py analyse --route archive --runs-dir "$R" --states-root "$A" --threads 1 --limit-users 200 --no-write   # probe: OWN only; PASS/FAIL and timing
python scripts/thesis/v2_baseline_user_rows.py analyse --route archive --runs-dir "$R" --states-root "$A" --threads 1 --out results/federated_v2/baseline_user_rows
# Fallback, only when an archived round-1 or round-100 file is missing or fails its manifest line (T = temporary folder, same machine):
python -m fedrec_foundation.v2.lean_run --method baseline --seed $S --rounds 100 --fraction-train 0.1 --eval-every 5 \
  --item-aggregation rowwise --targets both --save-states all --threads 1 --out $T/seed$S --set local_epochs=1 --set lr=1.28
python scripts/thesis/v2_baseline_user_rows.py analyse --route reexecution --states-dir $S=$T/seed$S --runs-dir "$R" --states-root "$A" --threads 1 --out results/federated_v2/baseline_user_rows
```
Mã thoát: 0 xong hay bước thử qua; 2 từ chối (điều kiện tiên quyết, tham số, đầu ra đã có, thiếu đầu vào); 3 một kiểm tra hỏng (T1–T5,
`counts`: `n_nonzero` ≠ tăng + giảm, thông báo chỉ nêu so sánh, không số; `derangement`: điểm bất động hay người cho khác nhóm); 2 và 3 không
ghi gì; không in số khối A/B.
Sau đó trên laptop: `git pull`; điền `RESULT.md` từ `ANALYSIS.json`; phản biện (methodology-critic, numbers-auditor); commit.

## 13. Câu hỏi mở cho tác giả (trả lời trước lần chạy; câu trả lời và ngày ghi ở mục 14)

1. Khối B có thuộc phạm vi không? Tác giả duyệt "đo hàng dịch bao xa" (khối A); khối B là phần thêm (D6). Không → chỉ câu (iv); công cụ
   không có chế độ chỉ khối A, nên khi đó phải sửa (và phản biện lại) công cụ trước khi commit.
2. Xác nhận quy tắc đưa vào của mục 5: câu chọn vào luận văn ở mọi trường hợp; chỉ GVHD có thể quyết định khác.
3. Xác nhận, kèm ngày, rằng chưa ai mở các tệp `global_state_round_*.pt` của ba lần chạy Baseline hay tính đại lượng nào liệt kê ở đây.
4. Chấp nhận D1 (câu (ii±) nói về độ lệch khỏi hàng trung bình của mô hình đã huấn luyện) và D2 (hoán vị trong nhóm) không?

## 14. Nhật ký thay đổi

| Ngày | Phiên bản | Thay đổi |
|---|---|---|
| 2026-12-22 | 1.0 | Đăng ký trước theo quyết định của tác giả ngày 22/12/2026 (đo tiền đề của câu H2), sau số test và sau phản biện `feedback_v7.md` 2.2: khối A, khối B (S1–S3), quy tắc báo cáo (i)/(ii+)/(ii−)/(iii) (+ (iv)), T1–T5, dự đoán A1–A6, B1–B3; mẫu `RESULT.md` cùng phiên bản |
| 2026-12-22 | 1.1 | Trước mọi lần chạy, theo phản biện `_workspace/A-baseline-user-rows/02_review_findings.md`: B-1 (quan hệ với câu hệ quả H2, mệnh đề C1–C7 từ cây làm việc, câu tiền đề ở (ii±)), M-1 (c = đóng góp của độ lệch khỏi hàng trung bình; câu (ii+) mới; "bảng phim được huấn luyện cùng các hàng này"; lý do D1), M-2 (câu (i) mới; dòng theo nhóm; tỷ lệ hạng đổi; E1/E2 theo nhóm), M-3 (quy tắc đưa vào), M-4 (câu (iii) mới; định cỡ), M-5 (thứ tự kiểm tra, điều kiện tiên quyết, bước thử chỉ OWN, quy tắc lặp; chỉ đường lưu trữ, chạy lại là dự phòng), M-6 (bỏ ô "kịch bản gần nhất"), m-1 (A4 > 1.15; bỏ A6; câu khối A), m-2 (B2), m-3 (A5), m-4 (T1), m-5 (test là chính; validation chỉ S1), m-6 (câu hỏi 3), m-7 (kiểm thử (e)), m-8 (chỗ trống, 4 chữ số, OWN, "cùng phía"), m-9 (‖p̄^100‖). Thêm E5 (loss), D7; kiểm thử (f), (i); câu hỏi mở còn 4 |
| 2026-12-22 | 1.2 | Trước mọi lần chạy: công cụ, kiểm thử và wrapper đã xây; lệnh của mục 12 đóng băng; làm rõ theo báo cáo công cụ (`_workspace/A-baseline-user-rows/03_tooling_report.md`, điểm 1–15) ở mục 6 (tệp đầu vào đã commit, so phiên bản, giá trị chỉ cho kiểm thử, T1 so hằng số mục 2 và chạy lại theo từng tệp, T5 lúc chấm), mục 9 (cách đọc, khóa siêu dữ liệu) và mục 12 (mã thoát, `counts`, `derangement`). Mục 3, 4, 5, 7 không đổi |
| 2026-12-22 | 1.3 | Trước mọi lần chạy: công cụ đã phản biện (`_workspace/A-baseline-user-rows/04_tool_review_findings.md`: một cài đặt lại độc lập khớp trên bộ dữ liệu kiểm thử; phát hiện M1, m1–m12, R1, R2) và đã sửa (`05_tool_fixes.md`, 20 điểm); 98 kiểm thử qua; sha256 công cụ, kiểm thử, wrapper ở mục 12. Đưa vào: mục 5 và 7 (quyết định trên giá trị chưa làm tròn, điểm 17), mục 6 (điều kiện tiên quyết: năm đường dẫn của `git diff`, `FEDREC_FOUNDATION_V2_DATA_DIR`, chỉ ghi vào thư mục này; T4 quần thể; T1: đọc một lần, manifest bắt buộc — thay "vắng thì cả hai tệp coi như không nguyên vẹn" —, `--states-dir` thừa → mã 2 — thay "→ T1 hỏng" —, môi trường của lần chạy lại, `archive_path_matches_run_json`; T5: bảng thay kiểm trước khối A), mục 9 (khóa siêu dữ liệu mới, ghi hai tệp cùng nhau), mục 10 (thời gian), mục 12 (wrapper, 98 kiểm thử, sha256, thông báo `counts`), mục 13 câu 1 (không có chế độ chỉ khối A). Mục 3, 4 không đổi; mục 5, 7 chỉ thêm câu của điểm 17 |
| 2026-12-22 | 1.3 | Commit đăng ký `f6d3acd` (README v1.3 + `RESULT.md`); công cụ, kiểm thử và wrapper vào commit kế tiếp, sha256 như mục 12. **Trả lời của tác giả cho mục 13** (22/12/2026; nguyên văn: "Làm theo đề xuất của bạn cho cả bốn điểm", sau khi người điều phối nêu đề xuất cho từng câu): (1) khối B **thuộc** phạm vi; (2) quy tắc đưa vào của mục 5 được **xác nhận** (câu chọn vào luận văn ở mọi trường hợp; chỉ GVHD có thể quyết định khác); (4) **chấp nhận** D1 và D2. (3) Xác nhận sự kiện "chưa ai mở các tệp `global_state_round_*.pt` của ba lần chạy Baseline hay tính đại lượng nào ở đây": **chưa có** câu xác nhận riêng của tác giả (câu trả lời chung ở trên là một quyết định, không phải một xác nhận sự kiện); phải có và ghi thành một dòng ở đây **trước lần chạy** |
| 2026-12-22 | 1.3 | **Trả lời của tác giả cho mục 13 câu 3** (22/12/2026, sau khi người điều phối nêu ranh giới: tính là "đã mở" khi có người nạp trạng thái của một lần chạy Baseline để xem giá trị hay chuẩn của bảng người dùng, hoặc chấm điểm với nó ngoài lần chạy chính thức; không tính việc hàng đợi ghi và lưu trữ tệp, kiểm checksum, liệt kê thư mục). Nguyên văn: "Chưa ai nạp các tệp này cả". Ghi nhận: chưa ai nạp các tệp `global_state_round_*.pt` của ba lần chạy Baseline để xem hay tính đại lượng nào của mục 3. Cả bốn câu của mục 13 đã có trả lời; mục 1–13 không đổi |
| 2026-12-22 | 1.3 | **Đã chạy** một lần (22/12/2026 17:10 +0700, lệnh của mục 12, commit `a557e51`); đầu ra ở commit `8158166`; `RESULT.md` đã điền: trường hợp (iii). Mục 1–13 không đổi. Sau lần chạy: một kiểm thử của mục 12 giả định thư mục này chưa có đầu ra nên hỏng khi đầu ra đã tồn tại; chỉ tệp kiểm thử được sửa (sha256 mới `03d52437…`, 98 qua), công cụ và wrapper giữ sha256 của mục 12 |
| 2026-12-22 | 1.3 | Sau lần chạy, không đổi mục 1–13: dòng trạng thái ở đầu tệp ghi "đã chạy"; các tệp phản biện được nêu ở các dòng trên bằng đường dẫn `_workspace/A-baseline-user-rows/…` (không nằm trong git) được chép vào `review/` của thư mục này (`01_registration_review.md` = `02_review_findings.md`, `02_tool_review.md` = `04_tool_review_findings.md`, `03_tool_fixes.md` = `05_tool_fixes.md`); phần log của lần chạy mà tác giả gửi ở `RUN_LOG_EXCERPT.txt`. `RESULT.md` đã kiểm số (262 ô, không lệch) và đã phản biện |
