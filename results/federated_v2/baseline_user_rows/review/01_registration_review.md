# Review findings for `results/federated_v2/baseline_user_rows/README.md` v1.0 (methodology-critic, 2026-12-22)

One pass, four angles. 1 blocking, 6 major, 9 minor. Every code assertion of the README that could be
checked is correct (aggregate_own_rows, `_state_sha256`, initial state, `client_scores`,
`paired_quantities(a, x)` at `scripts/thesis/v2_final.py:699`, the data counts, the run records, no code
drift since `6a87dbd` for `scripts/foundation/fedrec_foundation`, `federated-baseline-cf/federated_baseline_cf`,
`v2_final.py`, `gate_stats.py`, `inspect_global_state.py`). The "Ruling" lines are the orchestrator's.

## B-1 (blocking) The registered H2 consequence sentence collides with outcomes (ii±); replaced clauses unlisted
- Location: header l.8–11, l.24–25, §5 l.88–89 ("không câu nào nói gì về phán định H2").
- Problem: parent 7.3 and 7.8 make the consequence sentence mandatory and the thesis prints it ("the Baseline
  has almost no user-specific part"). Outcomes (ii+) and (ii−) contradict it in the same paragraph, and the
  README gives no rule. The list of "chưa đo" clauses to replace is stale.
- Fix: add to §5:
  > "**Quan hệ với câu đã đăng ký.** Câu hệ quả của H2 (`../final_runs/README.md` 7.3, 7.8) giữ nguyên văn ở
  > mọi trường hợp. Câu chọn ở đây đặt ngay sau nó, mở đầu 'Một chẩn đoán đăng ký sau khi biết kết quả test
  > (mô tả):' / 'A diagnostic registered after the test results were known (descriptive):', và chỉ thay các
  > mệnh đề 'chưa được đo' sau: {danh sách}. Ở (ii+) và (ii−) thêm: 'Tiền đề "gần như không có phần riêng cho
  > người dùng" của câu trên không được phép đo này ủng hộ ở cấu hình đã chọn; phán định H2 không đổi.' / 'The
  > premise "almost no user-specific part" of the sentence above is not supported by this measurement at the
  > selected configuration; the verdict on H2 is unchanged.' Ở (i) và (iii) không thêm câu nào về tiền đề."
  Replace "không câu nào nói gì về phán định H2" by "không câu nào đổi phán định H2".
- Ruling: apply. List the clauses by FILE AND QUOTED CLAUSE, not by line number, from the CURRENT WORKING TREE
  of `thesis/chapters/` (it has uncommitted edits made today): grep for "not measured" / "was not measured"
  about the Baseline's rows in 03_methodology.tex, 04_experimental_setup.tex, 05_results.tex, 06_discussion.tex
  (sections 6.1, 6.4 and 6.6).

## M-1 (major) (ii+) overclaims "user rows" and "learned"; the trained-with caveat is missing everywhere
- Problem: S1 keeps p̄ and removes only p_u − p̄, so c is the contribution of the DEVIATION from the mean row.
  The item table was trained against p_u^0 + Δ_u, so the initial row is independent of the data but not of
  the trained item table: a positive c can come from the initial rows the table was fitted to. D1's asymmetry
  does not hold. The thesis applies this caveat to its PFedRec head substitution; no sentence here carries it.
- Fix: replace (ii+) with
  > "Ở cấu hình đã chọn, độ lệch của hàng mỗi người dùng khỏi hàng trung bình nâng NDCG@10 trên mục test thêm
  > {c} ([{−U}, {−L}], dương ở cả ba seed): mô hình đã huấn luyện dùng một phần riêng theo người dùng có ích.
  > Bảng phim được huấn luyện cùng các hàng này, nên đây không phải điểm của một mô hình huấn luyện không có
  > phần riêng; phép đo không tách hàng khởi tạo khỏi độ dịch đã học (hàng ban đầu: {d̄_S2}; hàng của người
  > khác cùng nhóm: {d̄_S3}; mô tả)."
  > EN: "At the selected configuration, the deviation of each user's row from the mean row raises test NDCG@10
  > by {c} (…, positive in all three seeds): the trained model uses a user-specific part that helps. The item
  > table was trained with these rows, so this is not the score of a model trained without a user-specific
  > part; the measurement does not separate the initial rows from the learned displacement (…)."
  Add "(bảng phim được huấn luyện cùng các hàng này)" to (i), (ii−) and (iii). Rewrite the D1 rationale:
  "hàng ban đầu độc lập với dữ liệu nhưng bảng phim đã khớp với nó, nên không dấu nào của c tách được phần
  khởi tạo khỏi phần đã học". Relabel c in §5: "đóng góp của độ lệch khỏi hàng trung bình".
- Ruling: apply.

## M-2 (major) A population-only rule hides opposite group effects; it measures benefit, not degree
- Problem: the gap to ItemPop is in the groups (Baseline − ItemPop: sparse −0.0253, medium −0.0134, dense
  +0.0089; and in TUNING_TABLE the selected point's gain over lr ≤ 0.32 is in the dense group). Dense c = +0.02
  with −0.01 elsewhere gives +0.0045 on all users, case (i). The up/tied/down counts use NDCG, and about 55% of
  users have NDCG 0, so a rank move from 11 to 90 counts as a tie. The premise is about degree.
- Fix: §3, S1 rows only, add "tỷ lệ người dùng có hạng test đổi (rank_S1 ≠ rank_OWN), theo seed và TB; trung vị
  |rank_S1 − rank_OWN|" with cells in the template. Reword (i):
  > "Ở cấu hình đã chọn, hiệu ròng trên NDCG@10 test của việc thay hàng mỗi người dùng bằng hàng trung bình nằm
  > trong ±0.01 trên toàn bộ người dùng: {d̄} ([{L}, {U}]; OWN {OWN})." / "At the selected configuration, the
  > net effect on test NDCG@10 of replacing every user's row by the mean row lies within ±0.01 on all users: …"
  Append to every case (i)–(iii): "Theo nhóm (mô tả): sparse {d̄_s} [{L_s}, {U_s}], medium …, dense …; hạng của
  mục test đổi ở {q} người dùng." Add the rule: "Nếu là (i) mà khoảng của một nhóm nằm hẳn ngoài (−0.01, 0.01),
  thêm: '; ở nhóm {G}, khoảng nằm {trên / dưới} biên ({d̄_G} [{L_G}, {U_G}])'." Declare the TUNING_TABLE group
  pattern under "Đã biết trước".
- Ruling: apply.

## M-3 (major) Inclusion is decided after the case is known (selective reporting)
- Fix: "Câu chọn theo mục 5 vào luận văn ở mọi trường hợp, thay đúng các mệnh đề đã liệt kê (B-1). Kết quả
  (trường hợp, d̄, [L, U]) được báo cho GVHD cùng báo cáo đang tạm giữ, dù trường hợp nào. Chỉ GVHD có thể quyết
  định không đưa vào; quyết định đó và ngày ghi ở `RESULT.md` mục 0."
- Ruling: apply as the registered rule, and keep ONE open question in §13 asking the author to confirm this
  rule before the run (it commits the author; the registration is not frozen until the author has read it).

## M-4 (major) (iii) is worded wrongly for intervals that exclude 0; reachability unstated
- Fix: replace (iii) with
  > "Ở cấu hình đã chọn, phép đo không cho biết đóng góp của độ lệch khỏi hàng trung bình nhỏ hơn hay lớn hơn
  > 0.01 NDCG@10: ước lượng {d̄} ([{L}, {U}]; khoảng {chứa / không chứa} 0; theo seed {D_42}, {D_43}, {D_44})."
  > EN: "At the selected configuration, the measurement does not tell whether the contribution of the deviation
  > from the mean row is smaller or larger than 0.01 NDCG@10: {d̄} ([{L}, {U}]; the interval {includes /
  > excludes} 0; per seed …)."
  Add one paragraph to §5: from the parent's all-user half-widths (0.0037–0.0095, typically about 0.007), (i)
  needs |d̄| below about 0.002–0.006 and (ii) above about 0.014–0.018; the per-seed sign condition is implied by
  the interval condition for |d̄| < 0.5 and is kept only for parity with the parent; the factor 1.96 with
  s_D²/3 on two degrees of freedom is the parent's and is narrower than a t interval.
- Ruling: apply.

## M-5 (major) Check order, probe content, environment precondition and repeat rule
- Fix: add to §6
  > "Thứ tự: T4, T1, T2, T5 (đầu vào), T3; chỉ khi cả năm qua mới tính khối A và B; trước đó công cụ không
  > tính, in hay ghi đại lượng nào của khối A/B. Điều kiện tiên quyết (từ chối chạy, không phải kiểm tra hỏng):
  > máy `bes-aimachine-02`, python 3.13.5, torch 2.9.1+cu128, numpy 2.2.6 (= `run_environment` của `RUN.json`),
  > luồng torch 1, và `git diff --quiet 6a87dbd HEAD -- scripts/foundation/fedrec_foundation
  > federated-baseline-cf/federated_baseline_cf`. Bước thử chỉ chấm OWN (hai danh sách, 200 người dùng đầu),
  > chỉ in ĐẠT/HỎNG và thời gian; thời gian khối B ước bằng 4 × thời gian OWN. Lặp lại chỉ sau một hỏng do hạ
  > tầng hay môi trường mà chưa đại lượng nào của khối A/B được tính; ghi ở RESULT mục 0."
- Ruling: apply. Consequence for the routes: the ARCHIVE route on the training machine is the only registered
  route. Keep re-execution only as a fallback ON THE SAME MACHINE when an archive file is missing or fails its
  checksum, with the m-4 checks; remove it from the open questions.

## M-6 (major) RESULT "nearest scenario" cell has no rule
- Ruling: delete that line from RESULT.md, and keep the scenarios of §7 only as the reasoning behind the
  predictions.

## Minor
- m-1 A4/A6. The README's own model with the recorded selections and n_u gives a table-scale ratio of 1.20
  (random per step), 1.41 (aligned within a participation), 3.14 (same direction); the driver is 364 dense
  users with more than 512 items. Spearman(r, n) is 0.96–0.98 in every scenario. Ruling: A4 becomes "> 1.15;
  Đúng > 1.2; Sai < 1.1" with this reasoning; cut A6 (uninformative); in the block-A sentence report "trung vị
  ‖p_u^100‖/‖p_u^0‖" next to the mean|P| ratio and say the latter is driven by the heaviest users.
- m-2 B2: "Sai: L ≥ −0.001; còn lại KPB". Apply.
- m-3 A5 parenthetical: "(nếu sai, phần dư g cho bước lr·|g|/(|g| + ε), cỡ lr chỉ khi |g| ≫ 1e−8)". Apply.
- m-4 T1: add "`RUN.json`: `classification` = "a", `lean_substituted` = false, `crosscheck_identical` = true;
  `CROSSCHECK.json`: `identical` = true, hai `final_global_sha256` bằng nhau. Đường chạy lại: thêm
  `selected_clients_per_round`, `train_loss_per_round`, `in_loop` của lần chạy lại = của `results.json` Flower,
  và sha256 `per_user.csv` = `per_user_csv_sha256` của `CROSSCHECK.json`; nhật ký in số test → ghi ở 'ai đã
  thấy'." Apply.
- m-5 Test as primary: add "Test là chính: câu cần thay nói về H2, phán định trên test; không gì được chọn ở
  đây; cấu hình được chọn theo NDCG@10 validation của chính OWN, nên hiệu X − OWN trên validation nghiêng về
  OWN." Cut the validation comparison table to the S1 rows. Apply.
- m-6 "Nobody has seen the states" rests on the orchestrator only. Ruling: add an open question in §13 for
  the author to confirm, with the date, that nobody opened the Baseline `global_state_round_*.pt` files or
  computed a quantity listed here; the answer goes into §14.
- m-7 Test (e): "(e) trên bundle tổng hợp không có hai điểm S1 cách nhau dưới 1e−4: …". Apply.
- m-8 Placeholders and format: "{d̄_S2}, {d̄_S3}: TB, test, toàn bộ; mọi số 4 chữ số thập phân; mỗi câu ghi mức
  OWN cạnh d̄; 'cùng phía' = cùng phía ngưỡng trung tâm của dự đoán." Move the block-A placeholder definitions
  from RESULT.md into the README. Apply.
- m-9 Report "‖p̄^100‖ và tỷ số với trung vị ‖p_u^100‖" in A2, with one sentence in §3 on how to read S1 when
  the ratio is small (S1 is then close to a zero row, an item-bias ranking). Apply.

## Facts to use
- Saturation caveat: the Flower runs' `train_loss_per_round` ends at 3.5–4.1 (seed 42, last five rounds 3.68 /
  3.49 / 3.93 / 4.07 / 3.92) with proximal_mu = 0, far above ln 2, so many pairs are misordered and the
  user-row gradient is much larger than ε: the "±lr per coordinate" step holds. Cite this in §7.
- `paired_quantities` returns Pratt one-sided ("greater") only and no up/tied/down counts: the tool computes
  the counts, with the cross-check n_nonzero = up + down.
- Tooling: `client_scores` rebuilds the model whenever a tensor object changes (`v2_method.py:149`); loop the
  users inside each (seed, variant).
