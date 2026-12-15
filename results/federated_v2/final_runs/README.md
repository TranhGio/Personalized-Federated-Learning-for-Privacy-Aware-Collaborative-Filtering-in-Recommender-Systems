# Các lần chạy cuối của giao thức v2 — 5 cấu hình × 3 seed trên mục test, giả thuyết H1/H2 (Giai đoạn 4–5 của chiến dịch huấn luyện lại)

**Trạng thái: ĐĂNG KÝ TRƯỚC, CHƯA CHẠY.** Phiên bản 1.1 (sau phản biện), ngày 15/12/2026.
Commit: v1.0 = `69e2e87` (`69e2e87dd55f256f0b634a7775512024955c705f`, 15/12/2026 20:15 +07, viết và commit trước khi có bất kỳ
kết quả tinh chỉnh nào; đã đẩy lên nhánh riêng `origin/registration/v2-final-runs` ngày 15/12/2026, khi
`origin/feat/clean-retraining-campaign` còn ở `87c84af` và chưa có kết quả tinh chỉnh nào); v1.1 = `43bbd8a` (`43bbd8a167c58c63b3a87dfa30f9f68ae8d13d55`, 15/12/2026,
đẩy lên cùng nhánh riêng ngay sau khi commit). `REG` = commit của phiên bản có hiệu lực khi mục 1 bắt đầu; K0 kiểm thứ tự của nó
với bảng tinh chỉnh.

**GVHD.** GVHD chưa được báo về chiến dịch huấn luyện lại. Quyết định gần nhất của cô (30/11/2026, phương án (a): giữ bản
luận văn hiện tại, không chạy lại) vẫn có hiệu lực cho đến khi cô quyết định khác. Kết quả của các lần chạy này chỉ vào luận
văn nếu cô đồng ý với chiến dịch. **Quyết định của tác giả (15/12/2026, trước khi có kết quả tinh chỉnh nào):** cô **không** được
báo trước các lần chạy; thay vào đó, cam kết đã đăng ký: mọi phán định ở đây, kể cả phán định âm, được báo cho GVHD dù kết quả thế
nào, và nếu chiến dịch dừng sau khi mục 1 đã bắt đầu, báo cáo gửi cô gồm mọi mục đã chạy (mục 7.11). Khi số cũ và số mới đứng
cạnh nhau, hai danh sách khác biệt của mục 7.9 được nêu.

**Nguồn yêu cầu.** Thiết kế `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`:
- mục 8, Giai đoạn 4 (nguyên văn): "Order: all four methods at seed 42 first, so that a complete one-seed table exists
  early; then seed 43, then 44. Registered before launch with the hypotheses of Section 10. The lean runner repeats the
  same twelve runs as a cross-check."
- mục 8, Giai đoạn 5 (nguyên văn): "Main table: mean and standard deviation over the three seeds, overall and by user
  group, with ItemPop. Paired per-user comparisons between methods (the lists are shared, so scores pair by user), with
  the statistics already used in the thesis (bootstrap interval, Wilcoxon, Holm). Learning curves with the popularity
  score of each round's sample as reference. Audited before anything is written into the thesis."
- mục 10 (nguyên văn): "H1 (the thesis claim): Adaptive is above each of the three other methods in NDCG@10, overall and
  on sparse users. H2: Personalized is above Baseline. Sanity floor: every method is above ItemPop. Each is tested on the
  per-user scores averaged over the three seeds; the registration states the test and the threshold."

Cùng với: đăng ký tinh chỉnh `results/federated_v2/tuning_seed7/README.md` (v1.0, commit đăng ký `5a91cac`), mục 1 (biến
thể Adaptive chính là `adaptive_sum`; H1 chỉ được phán định trên nó; `adaptive_module` là dòng mô tả) và mục 7.5 (cái gì đi
vào các lần chạy cuối); quyết định của tác giả ngày 15/12/2026, phương án (c) (thiết kế mục 8); phản biện của v1.0
(`_workspace/A-v2-final-runs/02_review_findings_statistics.md` F-01…F-18, `02_review_findings_protocol.md` P-F01…P-F16,
`02_numbers_audit.md`) và danh sách sửa `03_fix_list.md`, áp dụng toàn bộ ở phiên bản này.

**Thời điểm đăng ký.** v1.0 và v1.1 đều được viết khi tinh chỉnh (Giai đoạn 3) đang chạy trên máy trạm và trước khi bất kỳ kết
quả nào của nó được thấy. Lúc viết v1.1: `results/federated_v2/tuning_seed7/runs/` trên laptop chỉ có `.gitignore` và một
`.lock` rỗng (0 byte, 15/12 19:48), không có `TUNING_TABLE.csv` hay `SELECTED.json`; `origin/feat/clean-retraining-campaign` ở
`87c84af` (commit cuối của bản đăng ký tinh chỉnh). Siêu tham số của các lần chạy là **chỗ trống mang tên trường nguồn** trong
`SELECTED.json`, chép máy móc (mục 2.3).

**Mặc định ràng buộc.** Mọi điểm từng là câu hỏi mở có thể đổi quy tắc quyết định nay đã được quyết, ràng buộc từ phiên bản này
(mục 13.3): bốn điểm do tác giả quyết ngày 15/12/2026, trước khi có kết quả tinh chỉnh nào (khoảng của điều kiện (ii) và điều kiện
(iii); không ngưỡng hiệu tối thiểu, biên diễn đạt 0.01; GVHD; đẩy bản đăng ký lên nhánh riêng), các điểm còn lại là quyết định của
người điều phối. Một thay đổi mục 5–9 sau khi `SELECTED.json` đã có trên remote là sai lệch, và phán định theo quy tắc đã đăng ký
được báo cáo **trước** (mục 7.12).
Khi mục 1 bắt đầu, mục 1–14 bị đóng băng; mọi thay đổi sau đó là một dòng mới ở mục 15 kèm ngày và lý do. Kết quả chỉ được điền
vào `RESULT.md` (ô không có trong mẫu thì không báo cáo).

## Tóm tắt (đọc 1 phút)

- **Câu hỏi:** ở siêu tham số do tinh chỉnh chọn (mục validation, seed 7), trên **mục test**, trung bình ba seed (42, 43,
  44): `adaptive_sum` có NDCG@10 cao hơn từng `baseline`, `personalized`, `pfedrec` trên toàn bộ 6040 người dùng **và** trên
  809 người dùng sparse không (H1, cho đóng góp C2 của luận văn); `personalized` có cao hơn `baseline` không (H2, cho C1); PFedRec
  đứng ở đâu so với hai phương pháp họ BPR (họ "Nơi đặt", cho C1); mỗi cấu hình đứng ở đâu so với ItemPop, trên toàn bộ và trên
  sparse (sàn). (mục 1)
- **15 lần chạy Flower** (5 cấu hình × 3 seed) trên máy trạm, giao thức v2 như đã ghim (bundle `84c2ce45…`, N = 6040, C = 0.1,
  R = 100, chấm toàn bộ người dùng ở vòng cuối, không vòng tốt nhất, không khôi phục, không epoch thêm), `targets="both"`; thứ
  tự: năm cấu hình ở seed 42, rồi 43, rồi 44. Mỗi lần chạy Flower được đối chiếu với một lần chạy lean cùng cấu hình, cùng seed,
  cùng máy: bảng theo người dùng phải trùng từng byte. (mục 3, 4)
- **Đơn vị phân tích:** điểm của người dùng trung bình qua ba seed, s(m, u); mọi so sánh ghép cặp theo người dùng. (mục 1, 6)
- **Quy tắc của một so sánh có hướng (ràng buộc):** "được ủng hộ" khi (i) p Wilcoxon một phía sau Holm < 0.05, (ii) khoảng
  d̄ ± 1.96·√(SE_người dùng² + s_D²/3) — **gồm cả biến thiên giữa ba seed** — nằm hẳn trên 0, (iii) hiệu dương ở cả ba seed; "bị
  bác bỏ" khi ba điều kiện gương thỏa; còn lại "**không kết luận**" (câu báo cáo nêu điều kiện nào không thỏa). H1 được ủng hộ chỉ
  khi cả sáu so sánh được ủng hộ; bị bác bỏ khi ít nhất một bị bác bỏ; còn lại "**không phân định**". Không ngưỡng hiệu tối thiểu;
  biên diễn đạt m = 0.01. (mục 6, 7)
- **Không bao giờ là đại lượng quyết định:** `adaptive_sum` so với `adaptive_module`; HR@10, MRR; khoảng bootstrap chỉ theo người
  dùng; nhóm medium và dense; số validation; t ghép cặp trên ba hiệu theo seed; đường học. (mục 6, 10)
- **Không kênh tự động nào hiển thị số test** trước khi cả 15 mục được phân loại (W&B, thông báo, console: chỉ validation; mỗi
  mục chỉ commit `RUN.json` và `CROSSCHECK.json`). (mục 7.11)
- **Kiểm tra tin cậy:** K0–K17; hỏng là dừng, không điền ô nào. **Dự đoán:** F1–F10, trong đó F8: H1 **không** được ủng hộ.
  (mục 8, 9)
- **Chưa có (mục 14.1):** công cụ `scripts/thesis/v2_final.py` (`plan`, `crosscheck`, `analyse`), wrapper hàng đợi
  `.bug-investigation/run_v2_final_runs.sh`, tùy chọn khóa cấu hình Flower cho cổng tương đương. Phần ghi W&B (`b9af239`) và thay
  đổi "chỉ validation" của `federated-v2` (`acb2ca5`) đã commit.
- **Chi phí ước lượng:** 12–70 giờ thời gian tường cho 15 lần chạy Flower theo tốc độ laptop (tùy K được chọn), GPU = 0. (mục 12)

---

## 1. Câu hỏi và mục đích

**Ký hiệu.** Cấu hình m ∈ {`baseline`, `personalized`, `pfedrec`, `adaptive_sum`, `adaptive_module`}; seed s ∈ {42, 43, 44};
người dùng u ∈ {0, …, 6039}; nhóm G ∈ {toàn bộ (6040), sparse (809), medium (2322), dense (2909)}.
- n_s(m, u): NDCG@10 của người dùng u trên **danh sách test** cố định của mình, chấm sau vòng 100 với trạng thái riêng u
  đang giữ, trong lần chạy (m, s) (cột `test_ndcg10` của `per_user.csv`). Tương tự h_s(m, u) (HR@10, `test_hr10`) và
  q_s(m, u) = 1 / `test_rank` (MRR, mục 5).
- **s(m, u) = [n_42(m, u) + n_43(m, u) + n_44(m, u)] / 3** — đơn vị phân tích (thiết kế mục 10).
- S̄_G(m) = trung bình của s(m, u) trên u ∈ G (bằng trung bình qua seed của trung bình nhóm từng seed).
- Với một so sánh A − X trên G: d(u) = s(A, u) − s(X, u), u ∈ G; **d̄** = trung bình của d(u); **D_s** = trung bình trên G của
  n_s(A, u) − n_s(X, u) (hiệu của một seed); **SE_ng** = sd(d, ddof = 1) / √|G|; **s_D** = sd(D_42, D_43, D_44; ddof = 1);
  **khoảng ràng buộc** [L, U] = d̄ ± 1.96·√(SE_ng² + s_D²/3).
- ip(u): NDCG@10 của ItemPop trên danh sách test v2 của u (không có seed). IP_T: trung bình của ip(u) trên 6040 người dùng (đã
  khai báo 0.2397; phải tái lập, K14).
- Số validation của cùng các lần chạy: v_s(m, u), V̄_G(m), định nghĩa như trên với cột `valid_ndcg10`.

**Câu hỏi.** Ở siêu tham số do tinh chỉnh chọn, trên mục test, qua ba seed:
1. (H1) `adaptive_sum` có NDCG@10 cao hơn từng `baseline`, `personalized`, `pfedrec`, trên toàn bộ người dùng và trên người
   dùng sparse không?
2. (H2) `personalized` có NDCG@10 cao hơn `baseline` trên toàn bộ người dùng không?
3. (Nơi đặt) `pfedrec` cao hơn, thấp hơn hay không kết luận được so với `personalized` và với `baseline`?
4. (Sàn) mỗi cấu hình ở trên, thấp hơn, hay không kết luận được so với ItemPop trên mục test, trên toàn bộ và trên sparse?

**Vai trò trong luận văn (không gọi H1 là "luận điểm chính").** Bản luận văn hiện tại (cây làm việc,
`thesis/chapters/01_introduction.tex`, mục "Contributions") có bốn đóng góp: C1 so sánh bốn vị trí đặt phần riêng dưới một giao
thức cross-device; C2 phương pháp Adaptive như một kết quả âm có giải thích; C3 phân tích quyền riêng tư; C4 đánh giá hợp lệ cho
client có trạng thái (câu hỏi nghiên cứu RQ1–RQ5 cùng tệp). Ở đây: **H1 phán định cho C2** (và RQ2); **H2, họ "Nơi đặt" và bảng bốn
phương pháp phục vụ C1** (và RQ1); sàn ItemPop là mốc cho cả hai. Không phép thử nào ở đây phục vụ C3 hay C4. Câu "Thesis Claim"
của `CLAUDE.md` có từ trước kế hoạch bốn đóng góp; bản này theo văn bản luận văn.

Hai khác biệt với các giả thuyết đang in trong luận văn (cây làm việc, cùng tệp): H1 của luận văn ("original") được báo cáo là
bị bác bỏ trên các run cũ — ở đây H1 được kiểm lại trên các mô hình đã học, ba seed; H2 của luận văn đòi "matched BPR
hyper-parameters" — ở đây mỗi cấu hình ở siêu tham số **riêng** do tinh chỉnh chọn (sai lệch Q20).

**Dùng cho:** bảng chính và các so sánh ghép cặp của luận văn (chỉ khi GVHD đồng ý với chiến dịch); phán định H1 (C2), H2 và "Nơi
đặt" (C1); câu giới hạn chọn theo kết quả (mục 7.8).

**Không dùng cho:**
- chọn bất cứ thứ gì: siêu tham số, vòng, biến thể, seed. Không có gì được chọn sau khi chạy; không vòng tốt nhất;
- một lần kiểm định H1 thứ hai trên `adaptive_module` (tinh chỉnh mục 1: dòng mô tả);
- so sánh PFedRec với dải của bài báo: dải đó chỉ áp cho tham gia đầy đủ (`fraction=1.0`) (`federated-pfedrec/claude.md`);
- bất kỳ kết luận nào từ điểm số trong vòng lặp (validation hay test) ngoài đường học mô tả (mục 10);
- quy khác biệt giữa các phương pháp cho riêng vị trí đặt phần riêng: các phương pháp khác nhau ở kiến trúc, hàm mất mát, số mẫu
  âm, chiều nhúng và bộ tối ưu; chỉ ba trục được tinh chỉnh (tinh chỉnh mục 2.3);
- số validation của các lần chạy này như hiệu năng của phương pháp: chúng mang độ khớp của việc chọn với chính các mục validation
  đó (mục 7.10); chỉ được báo cáo mô tả và dùng cho F4.

## 2. Đầu vào cố định

Mọi con số trong mục này được tính ngày 15/12/2026 bằng đoạn Python chỉ đọc, chạy ở gốc repo với
`PYTHONPATH=scripts/foundation:scripts`: ở HEAD `87c84af` (v1.0) và kiểm lại ở HEAD `b9af239` và `acb2ca5` (v1.1). Mã của
`CODE_PATHS` (mục 2.5) giống hệt commit `5a91cac` của tinh chỉnh: `git diff --quiet 5a91cac acb2ca5 -- CODE_PATHS` đúng, không có
thay đổi chưa commit trên các đường dẫn đó. Nguồn ghi bên cạnh từng số. Không có số nào của mục test của một mô hình đã huấn luyện được tính khi
viết bản này.

### 2.1. Dữ liệu, danh sách và nhóm

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Bundle | `data/derived_v2/`, contract `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd` = `EXPECTED_CONTRACT_SHA256` (bundle khác bị từ chối); `split_hash f1c32be320e5606ed963978719042492ba74d076edd7d6cdea41123bd2a7f689` | `load_bundle_v2().index` |
| Kích thước | 6040 người dùng, 3706 phim, 988 129 dòng huấn luyện | `split.num_users`, `num_items`, `num_train` |
| Tách dữ liệu | test = tương tác mới nhất, validation = tương tác mới thứ hai, train = phần còn lại; thời điểm bằng nhau phá hòa theo chỉ số phim (giữ lại phim có chỉ số lớn nhất). Mục test trùng mục test của luận văn cho cả 6040 người dùng | thiết kế mục 6, "As built" |
| Danh sách test | mỗi người dùng một danh sách cố định: phim test + 99 phim âm (`test_candidates`, 6040 × 100), phim test ở vị trí ngẫu nhiên có seed (`test_pos_index`); seed danh sách 20261215; không phụ thuộc vòng, phương pháp hay seed huấn luyện. Danh sách validation (6040 × 100) rút độc lập; hai danh sách chung trung bình 2.8 phim âm, không danh sách nào chứa mục đích của danh sách kia | `bundle.lists` (hình dạng đo lại); thiết kế mục 6 |
| Nhóm người dùng (nhãn báo cáo, không phải lựa chọn) | sparse 809 (18–28 mục train, trung vị 22 — **không phải người dùng khởi đầu lạnh**), medium 2322 (29–98, trung vị 53), dense 2909 (99–2312, trung vị 211). Định nghĩa của luận văn: số tương tác không kể mục test, nửa mở [0, 30) / [30, 100) / [100, ∞) | `split.user_group`, `np.diff(split.train_indptr)` |
| α của Adaptive (luật hierarchical-conditional, thống kê train v2) | toàn bộ: nhỏ nhất 0.100, trung vị 0.457, trung bình 0.481, lớn nhất 0.904; **theo nhóm** (trung bình / trung vị): sparse 0.230 / 0.258, medium 0.337 / 0.339, dense 0.666 / 0.753; 177 người dùng chịu phạt `n < 20` | `AdaptiveMethod.alpha_of(u)` cho mọi u; thiết kế mục 6 (177) |

### 2.2. Giao thức chung (giống nhau cho cả 15 lần chạy)

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| N, C, R | 6040 client (1 người dùng = 1 client); 604 client mỗi vòng (`int(6040 × 0.1)`), rút không hoàn lại bằng `server_rng(S)`; 100 vòng | `server.py`, `rng.py` |
| Lượt tham gia theo seed | bảng 2.2.1 | đoạn mã gọi `server_rng(S).sample(range(6040), 604)` 100 lần như `server.py` |
| Gộp | FedAvg có trọng số, tích lũy float64 theo thứ tự người dùng tăng dần; μ = 0; `weight_decay = 0`. Trọng số client: `num_positives` (ba phương pháp họ BPR), `uniform` (PFedRec) — mặc định của phương pháp (`weight-policy=""`). Bảng phía phim theo `item_aggregation` của điểm chọn; bảng người dùng của Baseline luôn trung bình trên mọi client của vòng | `aggregate.py`, `server_app.py`, tinh chỉnh mục 2.3 |
| Đánh giá cuối | sau vòng 100, **mọi** người dùng được chấm trên danh sách validation **và** danh sách test (`targets="both"`) với trạng thái riêng đang giữ; không vòng tốt nhất, không khôi phục, không epoch hiệu chuẩn | `server.py` |
| Đánh giá trong vòng lặp | mỗi 5 vòng (vòng 5, 10, …, 100), chỉ các client của vòng, trên cả hai danh sách (máy chủ chấm mọi danh sách trong `targets`). Chỉ cột validation được dùng, cho đường học mô tả; cột test trong vòng lặp nằm trong `results.json`, **không được báo cáo, không được dùng, không được hiển thị** | `server.py`; mục 10, 7.11 |
| Lưu trạng thái | Flower: `save-states="all"` — trạng thái chung của mọi vòng (`global_state_round_XXX.pt`, và `server_state_round_XXX.npz` của Adaptive) trong thư mục lần chạy, chỉ trên máy trạm; trạng thái riêng nằm ở `FEDREC_V2_PRIVATE_DIR/<run_id>/user_<u>.pt` và không được chép. Lean: `--save-states none` | thiết kế mục 8, Giai đoạn 1, mục 5; `client_logic.py`, `transport.py` |
| Seed | 42, 43, 44. Chọn client, khởi tạo, thứ tự dữ liệu, mẫu âm huấn luyện, dropout suy ra từ (seed, người dùng, vòng, mục đích); danh sách đánh giá từ hằng số 20261215 | thiết kế mục 6; `seeding.py` |
| Mẫu âm huấn luyện | đều trên các phim không thuộc tập train của người dùng (phim validation và phim test có thể bị rút: không rò rỉ) | các `v2_method.py` |
| Máy | máy trạm, **CPU**: ứng dụng khai báo `num-gpus = 0`; 8 tiến trình client (`options.backend.init-args.num-cpus = 8`), `torch-threads = 1` ở máy chủ và client; lean: `--threads 1`, `OMP_NUM_THREADS=1`. Cả 30 lần chạy (15 Flower + 15 lean) và bốn cổng trên **một** máy và **một** bộ thư viện | `federated-v2/pyproject.toml` |
| Đường truyền | Flower simulation `local-simulation`, 6040 supernode; `message-timeout = 1800` giây cho mỗi lượt trao đổi (một client trễ = trả lời thiếu = hủy lần chạy) | `pyproject.toml`, `transport.py` |
| Ghi nhật ký | W&B project `federated-cf-protocol-v2`, entity **`vinh-federated-learning`** (ghim trong lệnh); W&B, thông báo cuối và console của `federated-v2` chỉ hiển thị điểm validation (commit `acb2ca5`, mục 2.5); runner lean **in** số test ra console (`lean_run.py`, thuộc `CODE_PATHS`, không sửa), nên wrapper chuyển đầu ra của nó vào tệp nhật ký của mục (mục 14.5) | `federated-v2/pyproject.toml`, `server_app.py`, `wandb_logging.py`, `lean_run.py` |

#### 2.2.1. Lấy mẫu client ở ba seed (tính lại, chỉ đọc)

| Seed | người dùng không bao giờ được chọn | lượt tham gia: nhỏ nhất / trung vị / trung bình / lớn nhất | ≤ 5 lượt | đúng 1 lượt | sparse có ≤ 5 lượt | vòng muộn nhất có người tham gia lần đầu | sha256 của `json.dumps(selected_clients_per_round)` |
|---|---|---|---|---|---|---|---|
| 42 | **0** | 1 / 10 / 10.00 / 22 | 5.8% | 2 | 48 | 83 | `6c03de4e23e51f094f7f07b3d537a8a03ca91928de483b89d46b553cbb032761` |
| 43 | **0** | 1 / 10 / 10.00 / 22 | 5.8% | 2 | 50 | 90 | `1548e4fb056d5410096e4b96286e8254e117c12f452265e2a2c0547d1097aa7e` |
| 44 | **0** | 1 / 10 / 10.00 / 23 | 5.7% | 2 | 36 | 75 | `2171b92b4112275e5cbe6a148cd1d6789e6f3ef24ab07e5140abc10bf0d5da7c` |

Hash: `hashlib.sha256(json.dumps(sel).encode()).hexdigest()` với `sel` = danh sách 100 danh sách số nguyên theo thứ tự rút
(đúng như khóa `selected_clients_per_round` của `results.json`), `json.dumps` với dấu phân cách mặc định. Đây là kiểm tra riêng
của bản đăng ký này (K9), khác `selection_sha256` của công cụ tinh chỉnh.

**Tính chất của giao thức (khai báo):** một người dùng không bao giờ được chọn sẽ được chấm với trạng thái riêng ban đầu của
seed. Ở ba seed này không có người dùng nào như vậy; K9 kiểm `never_sampled_users = []`. Hai người dùng mỗi seed chỉ tham gia
một lần; với Adaptive, ở lượt tham gia đầu tiên khi đã có prototype, huấn luyện dùng α = 0 và vector riêng không đổi (thiết kế
mục 8, "To declare with the tuning registration"), nên vector riêng của hai người dùng đó giữ khởi tạo.

### 2.3. Siêu tham số (chỗ trống, chép máy móc từ tinh chỉnh)

Nguồn duy nhất: `results/federated_v2/tuning_seed7/runs/SELECTED.json` bản cuối đã commit (tinh chỉnh mục 7.5), khóa
`selected.<cấu hình>.settings` và `selected.<cấu hình>.item_aggregation`. **Tệp này chưa tồn tại lúc viết.** Công cụ
`v2_final.py plan` (P1) dựng `results/federated_v2/final_runs/PLAN.json` từ nó; không có thay đổi nào khác. Chuỗi siêu tham số
của một cấu hình là `" ".join(f"{k}={_format(v)}" for k, v in settings.items())` theo thứ tự khóa của `settings` (giá trị cố
định của cấu hình trước, rồi các trục), `_format` của `scripts/thesis/v2_tuning.py` — đúng cách tinh chỉnh dựng lệnh `--set`.

| Cấu hình | `method` | chuỗi siêu tham số (`hparams` / `--set`) | `item-aggregation` | cờ chép từ `SELECTED.json` |
|---|---|---|---|---|
| `baseline` | baseline | `local_epochs=⟨selected.baseline.settings.local_epochs⟩ lr=⟨selected.baseline.settings.lr⟩` | ⟨`selected.baseline.item_aggregation`⟩ | lr: ⟨`selected.baseline.edge`⟩; K: ⟨`selected.baseline.axes.local_epochs`⟩ |
| `personalized` | personalized | `local_epochs=⟨selected.personalized.settings.local_epochs⟩ lr=⟨selected.personalized.settings.lr⟩` | ⟨`selected.personalized.item_aggregation`⟩ | lr: ⟨`.edge`⟩; K: ⟨`.axes.local_epochs`⟩ |
| `pfedrec` | pfedrec | `local_epochs=⟨selected.pfedrec.settings.local_epochs⟩ lr=⟨selected.pfedrec.settings.lr⟩ lr_eta=⟨selected.pfedrec.settings.lr_eta⟩` | ⟨`selected.pfedrec.item_aggregation`⟩ (lưới chỉ có `mean`) | lr: ⟨`.edge`⟩; K: ⟨`.axes.local_epochs`⟩; lr_eta: ⟨`.axes.lr_eta`⟩ |
| `adaptive_sum` (biến thể chính) | adaptive | `fusion_init=sum local_epochs=⟨selected.adaptive_sum.settings.local_epochs⟩ lr=⟨selected.adaptive_sum.settings.lr⟩` | ⟨`selected.adaptive_sum.item_aggregation`⟩ | lr: ⟨`.edge`⟩; K: ⟨`.axes.local_epochs`⟩ |
| `adaptive_module` (như bản đã trích dẫn; mô tả) | adaptive | `fusion_init=module local_epochs=⟨selected.adaptive_module.settings.local_epochs⟩ lr=⟨selected.adaptive_module.settings.lr⟩` | ⟨`selected.adaptive_module.item_aggregation`⟩ | lr: ⟨`.edge`⟩; K: ⟨`.axes.local_epochs`⟩ |

Cũng chép sang `PLAN.json` (mô tả, không đổi gì): `selected.<c>.above_itempop`, `selected.<c>.difference_to_itempop`,
`selection_on_edge`, `extension_sides`, và `wall_clock_seconds` của dòng điểm chọn trong `TUNING_TABLE.csv` (cho mục 12).
Một cấu hình có `above_itempop = false` trên validation vẫn đi vào các lần chạy cuối với điểm đã chọn (tinh chỉnh mục 7.4).

**Giá trị cố định (không tinh chỉnh), như tinh chỉnh mục 2.3** (đo lại bằng `effective_hparams(build_method(...))` với giá trị
mặc định): họ BPR `embedding_dim` 64, `dropout` 0.1, `batch_size` 256, `num_negatives` 1, BPR, Adam dựng lại ở mỗi lượt tham
gia; Adaptive thêm mạng riêng `mlp_hidden_dims` [512, 256, 128], fusion `concat`, α hierarchical-conditional, `prototype_momentum`
0.9, α học được theo người dùng tắt, item perturbation tắt, contrastive 0; PFedRec `latent_dim` 32, `batch_size` 256,
`num_negatives` 4, BCE, SGD hai lượt mỗi batch. K5 kiểm mọi siêu tham số của từng lần chạy bằng dòng điểm chọn của
`TUNING_TABLE.csv` (cột `hp_*`).

### 2.4. Mốc ItemPop

| ItemPop | toàn bộ (6040) | sparse (809) | medium (2322) | dense (2909) | Nguồn |
|---|---|---|---|---|---|
| **Test, danh sách v2**, NDCG@10 / HR@10 | **0.2397 / 0.4444** | — | — | — | thiết kế mục 6, "As built" (đã tính và đã xem trước chiến dịch; khai báo B7 của tinh chỉnh). **Không tính lại khi viết bản này**; số theo nhóm trên danh sách v2 chưa ai tính. Gói kết quả tính lại và phải khớp (K14) |
| Validation, danh sách v2, NDCG@10 | 0.24960448 | 0.300932 | 0.272188 | 0.217304 | `thesis.v2_tuning.itempop_validation(load_grid(GRID.json))`, tính lại |
| Validation, danh sách v2, HR@10 | 0.461093 | 0.530284 | 0.500000 | 0.410794 | như trên |
| Validation, danh sách v2, MRR | 0.2081 | 0.2511 | 0.2251 | 0.1826 | `1 / valid_rank` trên `itempop_frame(grid)`, tính lại |
| Test, **danh sách cũ** (cùng phim test), NDCG@10 | 0.2400 | 0.2879 | 0.2586 | 0.2118 | E10 (đã khai báo, không phải danh sách v2) |

ItemPop chấm mỗi phim bằng số người dùng có phim đó trong tập train; không tham số, không seed; độ lệch chuẩn NDCG@10 theo
người dùng trên validation 0.3195 (SE 0.0041), 53.9% người dùng có NDCG = 0, hạng trung vị 12. Mô hình xếp ngẫu nhiên: NDCG@10
kỳ vọng 0.0454, HR@10 0.10, MRR 0.0519 (giải tích trên 100 ứng viên).

### 2.5. Mã nguồn, công cụ, đầu vào nặng

| Hạng mục | Giá trị |
|---|---|
| HEAD lúc viết v1.1 | `acb2ca5` (thay đổi "chỉ validation" của `federated-v2`: W&B, thông báo và console không bao giờ hiển thị số test; 52 kiểm thử của ứng dụng qua, theo người điều phối) trên `b9af239` (phần ghi W&B và thông báo cuối, tắt mặc định) trên `69e2e87` (v1.0 của bản này). `69e2e87` đã có trên `origin/registration/v2-final-runs`; `origin/feat/clean-retraining-campaign` ở `87c84af`. Trong cây làm việc còn các tệp `thesis/` chưa commit (không thuộc `BOUND_PATHS`) |
| `CODE_PATHS` (đường dẫn wrapper tinh chỉnh ràng buộc vào `5a91cac`) | `scripts/foundation/fedrec_foundation`, `federated-baseline-cf/federated_baseline_cf`, `federated-personalized-cf/federated_personalized_cf`, `federated-pfedrec/federated_pfedrec`, `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf`, `data/derived_v2`. Các lần chạy cuối phải dùng **đúng** mã này (K3) |
| Đường dẫn ràng buộc của các lần chạy cuối (`BOUND_PATHS`) | `CODE_PATHS` + `federated-v2/` + `scripts/thesis/v2_final.py` + `scripts/thesis/v2_equivalence_gate.py` + `scripts/thesis/gate_stats.py` + wrapper + `results/federated_v2/final_runs/PLAN.json` |
| Ứng dụng Flower | `federated-v2/` (`server_app.py`, `client_app.py`, `client_logic.py`, `transport.py`, `wire.py`, `wandb_logging.py`); `flwr run` trả mã 0 cả khi ứng dụng hỏng: thành công = `results.json` có `status == "ok"` |
| Runner lean | `python -m fedrec_foundation.v2.lean_run` |
| Cổng tương đương | `scripts/thesis/v2_equivalence_gate.py` (sha256 `553e23b5…7f816fa61` lúc viết v1.0); hàm `compare(lean_dir, flower_dir, min_repeats)` được dùng lại cho đối chiếu từng lần chạy (P4); cần thêm một tùy chọn truyền khóa cấu hình cho lần chạy Flower (P7) |
| Thống kê | `scripts/thesis/gate_stats.py` (sha256 `0ea2e0ca…0f950c738` lúc viết v1.0): `wilcoxon_block`, `paired_bootstrap_ci`, `holm_adjust`; scipy 1.18.1, numpy 2.4.1 trên laptop |
| Công cụ mới (chưa có) | `scripts/thesis/v2_final.py` (`plan`, `crosscheck`, `analyse`), wrapper `.bug-investigation/run_v2_final_runs.sh` (mục 14.1) |
| Đầu vào nặng | không có; bundle nằm trong git. Đầu ra nặng (trạng thái chung mỗi vòng, trạng thái riêng) chỉ ở máy trạm (mục 11, 12) |

### 2.6. Những gì đã biết trước khi đăng ký (khai báo)

| # | Việc đã làm | Đã thấy gì | Hệ quả cho đăng ký này |
|---|---|---|---|
| E1 | Tinh chỉnh (Giai đoạn 3), seed 7, chỉ mục validation, máy trạm | **chưa thấy gì** lúc viết v1.0 và v1.1 (thư mục `runs/` và remote như ở đầu tệp) | siêu tham số là chỗ trống (mục 2.3); K0 kiểm thứ tự |
| E2 | B1, B2, B7 của tinh chỉnh (mục 2.6 của nó): bộ mô phỏng Baseline dưới giao thức cũ trên mục test; hai lần chạy thăm dò Personalized ở seed 7 dưới v2 (validation và test); ItemPop trên test | B1: 0.1544–0.2889; B2: test 0.2209 (K = 1, lr 0.005, `mean`) và 0.3111 (K = 5, lr 0.05, `rowwise`); ItemPop test 0.2397 | sai lệch Q14 của tinh chỉnh mang sang đây (mục 7.10); dùng trong F1, F2, F4 |
| E3 | Người viết bản này đọc `summary` theo nhóm của hai lần chạy B2 (`_workspace/G-improvement-recon-20261214/lean_smoke/*/results.json`) khi viết F7 (v1.0) | test NDCG@10 sparse / medium / dense: K = 1: 0.2638 / 0.2393 / 0.1943; K = 5 `rowwise`: 0.3643 / 0.3486 / 0.2664 | thông tin về mục test (Personalized, seed 7, ngoài lưới) dùng cho F7 |
| E4 | Các run đã trích dẫn dưới giao thức cũ: `results/federated/<module>/<run>/results.json`, khóa `final_metrics.best.sampled_ndcg@10` (và `final_metrics.best_round`) | Baseline `e81518` 0.1882 (vòng 83), Personalized `f18e64` 0.2275 (vòng 33), Adaptive `869730` 0.2144 (vòng 83), PFedRec `cf72e0` (có epoch hiệu chuẩn) 0.3447 (vòng 83); PFedRec `ef41ab` (không hiệu chuẩn) 0.3352 (vòng 100); ItemPop trên danh sách cũ 0.2400 (E10) | dùng trong F2, F8; ba run họ BPR **chưa học** (lỗi tối ưu, Giai đoạn 0), nên thứ tự của chúng không nói gì về các phương pháp đã sửa |
| E5 | Giai đoạn 0 (thiết kế mục 8) | bảng người dùng của Baseline đã trích dẫn vẫn ở thang khởi tạo; bảng phim của Baseline và Adaptive sụp (tỷ lệ 0.02–0.08 thang khởi tạo) | dùng trong F1, F3, F8 |
| E6 | Tìm mọi `results.json` của giao thức v2 trên laptop (`_workspace/`, `results/federated_v2/`, `~/.claude/jobs/`; số tệp tăng theo mỗi lần kiểm thử — 192 lúc viết v1.0) | chỉ seed 3, 7, 38; `targets="both"` chỉ ở hai lần chạy B2 | **chưa có lần chạy v2 nào ở seed 42, 43, 44**; trên máy trạm chỉ có tinh chỉnh (seed 7, validation) |
| E7 | Cổng tương đương trên laptop (thiết kế mục 8; sổ ghi Flower; thông điệp commit `b9af239`) | trên mã đã commit: `gate_after_review_171753` qua cho bốn phương pháp (seed 38, 12 người dùng tham gia hơn một lần); `gate_adaptive_sum_154737` qua cho `fusion_init="sum"`; sau phần ghi W&B (`b9af239`) cổng chạy lại và qua (`gate_after_wandb_195524`) | tính chất của mã trên laptop, không phải kết quả; phải chạy lại trên máy trạm (K4) |
| E8 | Đo thời gian (thiết kế mục 8) | Personalized, K = 1, 100 vòng, chỉ validation: Flower 883 s, lean 505 s (tỷ lệ 1.749) trên laptop | chỉ dùng cho mục 12 |
| E9 | Số theo nhóm của bốn run đã trích dẫn (đang in trong luận văn, `thesis/tables/numbers.tex`; khóa `final_metrics.best.sampled_ndcg@10/{sparse,medium,dense}`), đọc lại khi viết v1.1 | NDCG@10 toàn bộ / sparse / medium / dense: Baseline `e81518` 0.1882 / 0.2469 / 0.1994 / 0.1629; Personalized `f18e64` 0.2275 / 0.2726 / 0.2451 / 0.2009; PFedRec `cf72e0` 0.3447 / 0.4270 / 0.3802 / 0.2935; Adaptive `869730` 0.2144 / 0.2355 / 0.2264 / 0.1989 | F7 (sparse > dense ở cả bốn), F10 (ngược chiều, mục 9) |
| E10 | Tệp ItemPop theo người dùng ngày 14/12 (`_workspace/G-improvement-recon-20261214/itempop_per_user.csv`, danh sách cũ, cùng phim test); trung bình theo nhóm được người viết tính khi viết v1.1 | NDCG@10 toàn bộ 0.2400 (HR@10 0.4333); sparse 0.2879, medium 0.2586, dense 0.2118; phân vị phổ biến trung vị của phim test (`test_pop_pct`): sparse 0.904, medium 0.883, dense 0.811 | F7, F10 |
| E11 | Quyết định của tác giả về bốn điểm của mục 13.3 (khoảng (ii) và điều kiện (iii); ngưỡng hiệu; GVHD; nhánh riêng), ngày 15/12/2026 | lúc trả lời, **không có kết quả tinh chỉnh nào**: `tuning_seed7/runs/` chỉ có `.gitignore` và `.lock` rỗng, `origin/feat/clean-retraining-campaign` ở `87c84af` (theo người điều phối và kiểm lại khi viết v1.1). Các số test tác giả có thể đã thấy là những số khai báo ở E2, E4, E9 (các lần chạy thăm dò và các số đang in trong luận văn); chưa có số nào của seed 42–44 | các quyết định ghi ở mục 13.3 và 15; một câu trả lời đổi mục 5–9 sau khi `SELECTED.json` có trên remote sẽ là sai lệch (mục 7.12); các câu hỏi mở còn lại (mục 13.2) không đổi quy tắc |

## 3. Giao thức của một lần chạy (cấu hình c, seed S)

Mỗi mục của hàng đợi gồm một lần chạy Flower và một lần chạy lean cùng cấu hình và seed, trên cùng máy, có thể song song
(mỗi tiến trình một luồng; tính tất định không phụ thuộc việc chạy song song). Đường dẫn: `F=results/federated_v2/final_runs`,
`R=$F/runs/<c>/seed<S>`. Lệnh được `v2_final.py plan` dựng sẵn trong `PLAN.json` (P1); wrapper chỉ đọc chúng. Đầu ra console
của cả hai lần chạy đi vào tệp nhật ký của mục (`$R/flower.log`, `$R/lean.log`); terminal chỉ hiển thị trạng thái và phân loại.

**Flower** (chạy ở gốc repo):

```
FEDREC_V2_RESULTS_DIR=<repo>/$R/flower  FEDREC_V2_PRIVATE_DIR=<thư mục trên NVMe, ghi vào RUN.json> \
PYTHONPATH=<repo>/scripts/foundation:<repo>/federated-v2 \
timeout <T> flwr run <repo>/federated-v2 local-simulation --run-config \
  'method="<m>" run-seed=<S> num-server-rounds=100 fraction-train=0.1 eval-every=5 weight-policy="" item-aggregation="<A>" targets="both" save-states="all" hparams="<H>" torch-threads=1 run-label="final_runs/<c>/seed<S>" unpinned=false message-timeout=1800 wandb-enabled=true wandb-project="federated-cf-protocol-v2" wandb-entity="vinh-federated-learning"'
```

(m, A, H theo mục 2.3; kết quả nằm ở `$R/flower/<m>/<run_id>/`; khóa `wandb-*` như ở `b9af239`. T = max(24 giờ, 3 × thời gian dự
kiến của mục 12). Khi hết thời gian, wrapper giết **cả nhóm tiến trình** của lần chạy và chờ nó kết thúc trước khi làm gì khác.)

**Lean** (chạy trong `scripts/foundation`, như tinh chỉnh):

```
OMP_NUM_THREADS=1 PYTHONPATH=<repo>/scripts/foundation timeout <T> \
python -m fedrec_foundation.v2.lean_run --method <m> --seed <S> --rounds 100 --fraction-train 0.1 --eval-every 5 \
  --item-aggregation <A> --targets both --save-states none --threads 1 --out <repo>/$R/lean --set <k>=<v> ...
```

**Vòng lặp** (một mã cho cả hai đường, `fedrec_foundation/v2/server.py`; chi tiết từng phương pháp như tinh chỉnh mục 3):
1. Nạp bundle đã ghim (contract khác → dừng). Dựng phương pháp với giá trị cố định (mục 2.3) và chuỗi siêu tham số H.
2. Trạng thái chung ban đầu từ seed S; trạng thái máy chủ rỗng.
3. Mỗi vòng r = 1…100: rút 604 client bằng `server_rng(S)`; mỗi client chạy đúng hàm huấn luyện của module mình với các lần rút
   suy ra từ (S, u, r, mục đích); gộp (mục 2.2); Adaptive cập nhật prototype (momentum 0.9). Flower: trạng thái riêng của client
   đọc từ và ghi vào `FEDREC_V2_PRIVATE_DIR/<run_id>/user_<u>.pt`; một trạng thái thiếu hoặc thừa làm hủy lần chạy.
4. `save-states="all"` (Flower): trạng thái chung được ghi xuống đĩa trước khi chấm.
5. Mỗi 5 vòng: chấm các client của vòng trên hai danh sách (mục 2.2).
6. Phân kỳ: lean kết thúc với `status = "invalid_nonfinite"` (có `failed_round` nếu dừng trong huấn luyện hoặc khi trạng thái
   chung không hữu hạn; không có nếu điểm số cuối không hữu hạn). Flower: một phân kỳ trong huấn luyện của client làm **hủy**
   lần chạy (không `results.json`); trạng thái chung hoặc điểm số không hữu hạn cho `results.json` với `invalid_nonfinite`.
7. Sau vòng 100: chấm mọi người dùng trên hai danh sách; ghi `results.json` (nguyên khối), `per_user.csv` (8 cột) và
   `per_user.csv.meta.json`. Không ghi đè: runner từ chối thư mục đã có `results.json`; mỗi lần chạy Flower có `run_id` mới.

**Phân loại kết quả của một mục (ràng buộc; wrapper ghi vào `RUN.json`, người phân tích kiểm lại):**

| Loại | Điều kiện | Xử lý |
|---|---|---|
| (a) **hợp lệ** | Flower `status == "ok"`, lean `status == "ok"`, đối chiếu trùng (K12) | dùng trong phân tích |
| (b) **phân kỳ** | lean `invalid_nonfinite`, và Flower hoặc bị hủy không có `results.json`, hoặc có `invalid_nonfinite` | kết quả của cấu hình, không phải sự cố: **không chạy lại**, không tinh chỉnh lại, không thay thế; mục 7.7 |
| (c) **hủy do hạ tầng** | Flower không có `results.json` (hết thời gian, lỗi ray, máy khởi động lại, …) trong khi lean `ok` | chạy lại Flower (`run_id` mới; thư mục kết quả cũ giữ lại, nhãn `aborted` trong `RUN.json`; trạng thái riêng dở dang xử lý như mục 14.7), tối đa **3 lần thử**; mỗi lần thử một dòng trong `RESULT.md`; sau 3 lần: **lần chạy lean của mục thay thế, ở mọi seed**, mang nhãn (mục 7.7) |
| (d) **lệch** | cả hai có `results.json` nhưng đối chiếu không trùng, hoặc trạng thái hai bên khác nhau (một `ok`, một `invalid_nonfinite`) | **dừng hàng đợi**; K12 hỏng; không điền ô nào; xử lý theo mục 7.7 (hai nhánh) |
| (e) lean bị hủy | lean không có `results.json`, Flower có | chạy lại lean (thư mục dở dang đổi tên `lean.aborted.<n>`), tối đa 3 lần; sau đó như (d) |
| (f) **cả hai bị hủy** | không đường nào có `results.json` | chạy lại cả hai (mỗi đường tính một lần thử), tối đa 3 lần thử mỗi đường; nếu lean vẫn không xong sau 3 lần: như (d) (một tính toán tất định thất bại ba lần là lỗi, không phải hạ tầng) |

Vì mỗi lần chạy là tất định ở một máy, một bộ thư viện và một luồng (thiết kế mục 8, "Runner as built"), chạy lại một mục bị
hủy do hạ tầng không tạo bậc tự do lựa chọn: lần chạy thành công cho đúng các số mà lần bị hủy lẽ ra cho; và lần chạy lean trùng
từng byte với Flower ở mọi nơi đã đối chiếu, nên thay thế bằng lean không đổi số.

## 4. Các ô (cố định; không thêm, không bớt sau khi chạy)

15 lần chạy theo thứ tự (thứ tự cấu hình trong một seed = thứ tự của `GRID.json`):

| # | Cấu hình | `method` | Seed | Thư mục |
|---|---|---|---|---|
| 1 | `baseline` | baseline | 42 | `runs/baseline/seed42/` |
| 2 | `personalized` | personalized | 42 | `runs/personalized/seed42/` |
| 3 | `pfedrec` | pfedrec | 42 | `runs/pfedrec/seed42/` |
| 4 | `adaptive_sum` | adaptive | 42 | `runs/adaptive_sum/seed42/` |
| 5 | `adaptive_module` | adaptive | 42 | `runs/adaptive_module/seed42/` |
| 6–10 | như 1–5 | | 43 | `runs/<cấu hình>/seed43/` |
| 11–15 | như 1–5 | | 44 | `runs/<cấu hình>/seed44/` |

Cộng 15 lần chạy lean đối chiếu (một cho mỗi mục), bốn cổng tương đương trên máy trạm trước mục 1 (K4), và một lần tính ItemPop
trên mục test (K14). Không có ô nào lấy từ tinh chỉnh ngoài siêu tham số và cờ. Kiểm tra tái lập: đối chiếu lean của mọi lần
chạy (K12); không có lần chạy lặp lại nào khác.

## 5. Chấm điểm

- Một hàm cho mọi phương pháp (`fedrec_foundation/v2/ranking.py`): hạng của mục đích = 1 + số ứng viên có điểm cao hơn + số
  ứng viên có điểm bằng đứng trước trong danh sách; điểm lấy trước mọi hàm nén (logit). HR@10 = 1 nếu hạng ≤ 10;
  NDCG@10 = 1 / log2(hạng + 1) nếu hạng ≤ 10, ngược lại 0.
- **MRR** (định nghĩa của bản đăng ký này): q = 1 / hạng, hạng ∈ {1, …, 100}, **không có ngưỡng cắt** (không bao giờ bằng 0);
  MRR = trung bình của q. Tính từ cột `test_rank` / `valid_rank` của `per_user.csv`.
- Mọi đại lượng theo nhóm dùng cột `user_group` của `per_user.csv` (nhãn của bundle).
- Trung bình một lần chạy = trung bình theo người dùng (`summary` của `results.json` phải trùng với tính lại từ `per_user.csv`;
  người phân tích kiểm). s(m, u) và S̄_G(m) như mục 1.
- SE của một trung bình (mô tả) = độ lệch chuẩn mẫu theo người dùng (ddof = 1) / √n; độ lệch chuẩn qua seed: ddof = 1 trên ba
  giá trị.

## 6. Thống kê

**Đơn vị và ghép cặp.** Đơn vị là người dùng. Với một so sánh A − X trên nhóm G, vector d = (s(A, u) − s(X, u)) với u ∈ G. Ghép cặp
hợp lệ vì mọi cấu hình và mọi seed xếp hạng cùng danh sách test cố định của mỗi người dùng (K8) và `per_user.csv` sắp theo
`user_idx`. Với sàn, X = ItemPop và s(X, u) = ip(u).

**Ba điều kiện của một so sánh** (dùng chung cho H1, H2, "Nơi đặt" và sàn; chiều và họ ở bảng dưới):
- (i) p của Wilcoxon sau Holm trong họ của nó < 0.05;
- (ii) **khoảng ràng buộc** [L, U] = d̄ ± 1.96·√(SE_ng² + s_D²/3) nằm hẳn một bên của 0, với SE_ng = sd(d, ddof = 1)/√|G| (chọn
  công thức này thay cho độ lệch chuẩn bootstrap: tất định, cùng giá trị ở mọi máy) và s_D = độ lệch chuẩn (ddof = 1) của D_42,
  D_43, D_44. s_D²/3 là phương sai của trung bình ba seed do biến thiên giữa các seed;
- (iii) D_42, D_43, D_44 cùng dấu với chiều được kết luận (dấu chặt, không biên).

**Hàm (dùng lại từ `scripts/thesis/gate_stats.py`, nhập chứ không chép):**
- `wilcoxon_block(d)`: Wilcoxon signed-rank, `zero_method="wilcox"` (bỏ hiệu bằng 0), xấp xỉ chuẩn (`method="approx"`); trả
  `p_one_sided` (A > X), `p_two_sided`, `p_pratt_one_sided` (đọc thứ hai, giữ các hiệu bằng 0), `w_plus`, `w_minus`,
  `n_nonzero`, rank-biserial r = (W+ − W−) / (W+ + W−).
- p một phía ngược chiều (A < X) = `wilcoxon_block(−d)["p_one_sided"]`.
- `paired_bootstrap_ci(d_ndcg, d_hr)`: hiệu trung bình và khoảng phân vị 95% **chỉ theo người dùng**, 10 000 lần lấy lại người
  dùng có hoàn lại, seed 42 tạo bên trong hàm, NDCG và HR dùng cùng các lần lấy lại. MRR: gọi cùng hàm với hiệu MRR ở đối số thứ
  nhất và đọc `ci95_ndcg`. Khoảng bootstrap được tính và báo cáo cho mọi so sánh nhưng **chỉ để mô tả**; điều kiện (ii) dùng khoảng
  ràng buộc ở trên. Hệ quả của seed cố định: mọi so sánh trên cùng nhóm dùng cùng chỉ số lấy lại.
- `holm_adjust`: Holm step-down. Một p bằng `None` (mọi hiệu bằng 0) được thay bằng 1.0 **trước** khi hiệu chỉnh, để kích thước
  họ không đổi.
- **Mô tả, không bao giờ quyết định:** t ghép cặp trên ba hiệu theo seed, t = mean(D) / (sd(D, ddof = 1) / √3), 2 bậc tự do, p
  hai phía từ phân phối Student; luôn kèm câu "ba seed không đủ để mang một kiểm định; t chỉ để mô tả".

**Họ đa so sánh.**

| Họ | Thành phần | (i): p và hiệu chỉnh | Vai trò |
|---|---|---|---|
| H1⁺ | 6 so sánh `adaptive_sum` − X, X ∈ {`baseline`, `personalized`, `pfedrec`}, G ∈ {toàn bộ, sparse}; p một phía A > X | Holm trên 6 | ràng buộc ("được ủng hộ") |
| H1⁻ | cùng 6 so sánh; p một phía A < X | Holm trên 6, họ riêng | ràng buộc ("bị bác bỏ") |
| H2 | `personalized` − `baseline`, toàn bộ; p⁺ và p⁻ | không (họ một phần tử) | ràng buộc |
| H2 theo nhóm | sparse, medium, dense; p⁺ và p⁻ | Holm trên 3, từng chiều | báo cáo |
| Nơi đặt | `pfedrec` − `personalized` và `pfedrec` − `baseline`, toàn bộ; p hai phía | Holm trên 2 | ràng buộc cho câu báo cáo |
| Nơi đặt theo nhóm | hai so sánh × ba nhóm | không | mô tả |
| Sàn toàn bộ | 5 so sánh m − ItemPop, toàn bộ; p hai phía | Holm trên 5 | ràng buộc |
| Sàn sparse | 5 so sánh m − ItemPop, sparse; p hai phía | Holm trên 5, họ riêng | ràng buộc (câu đặt cạnh mọi phán định sparse của H1) |
| Mô tả | H1 ở medium và dense; `adaptive_sum` − `adaptive_module` (4 nhóm); sàn ở medium và dense | không | không bao giờ quyết định |

**Vì sao một phía cho H1 và H2, hai phía cho "Nơi đặt" và sàn.** H1 và H2 là giả thuyết có hướng nêu trước (thiết kế mục 10), như
kiểm định một phía của các đăng ký trước (`gate_stats.py`); chiều ngược được kiểm trong một họ riêng để "bị bác bỏ" là một kết
luận có kiểm soát. "Nơi đặt" và sàn không có hướng được đăng ký như giả thuyết, nên kiểm hai phía.

**Mức đã kiểm soát (theo người dùng).** Với ba seed này, coi các mô hình là cố định: (a) xác suất có ít nhất một "được ủng hộ" sai
trong sáu so sánh của H1 ≤ 0.05 (Holm trong H1⁺); tương tự ≤ 0.05 cho "bị bác bỏ" (H1⁻); xác suất có một phán định có hướng sai
bất kỳ ≤ 0.10. (b) H1 toàn thể "được ủng hộ" đòi cả sáu (phép thử giao–hợp, intersection–union): mức của nó ≤ 0.05 ngay cả không
cần Holm; Holm được giữ vì từng so sánh được báo cáo như một phán định riêng. (c) H2: 0.05 mỗi chiều. (d) "Nơi đặt", sàn toàn
bộ, sàn sparse: 0.05 hai phía trong từng họ. Các mức này chỉ nói về biến thiên giữa người dùng.

**Đặc tính vận hành (theo mô phỏng của người phản biện thống kê, 15/12/2026; giả định: độ lệch chuẩn giữa các seed của hiệu
trung bình 0.005–0.01, các giả định khác trong báo cáo của người phản biện, không lưu trong repo).** Với quy tắc v1.0 (điều kiện
(ii) chỉ dùng khoảng bootstrap theo người dùng), xác suất một "được ủng hộ" sai là 0.09–0.12 và một "bị bác bỏ" sai (ít nhất một
trong sáu) là 0.17–0.28: quy tắc v1.0 chỉ kiểm soát sai số giữa người dùng. Quy tắc v1.1 đưa phương sai giữa seed vào (ii);
tệp phát hiện không ghi số mô phỏng cho quy tắc mới, nên bản này không nêu số. Hai điều biết chắc: (1) s_D ước lượng từ ba giá
trị (2 bậc tự do), nên dùng hệ số 1.96 thay cho t₀.₉₇₅,₂ = 4.30 làm khoảng hẹp hơn khoảng t: sai số do seed được **giảm, không
được kiểm soát** ở một mức đã biết; (2) điều kiện (iii) riêng nó có xác suất 1/8 dưới giả thuyết không với nhiễu seed đối xứng
và độc lập. **Độ nhạy:** theo người phản biện, phép hội trên người dùng sparse chỉ ủng hộ được một hiệu cỡ 0.03 NDCG@10 trở lên;
trên toàn bộ người dùng, ngưỡng nhỏ hơn (cỡ 0.01, ước lượng của người viết từ SE ghép cặp dưới đây). "Không kết luận" vì vậy không
phải bằng chứng là không có hiệu.

**Vì sao cần cả Wilcoxon và khoảng.** Wilcoxon kiểm vị trí của phân phối hiệu (bỏ các hiệu bằng 0, rất nhiều ở NDCG@10), không
kiểm trung bình; hiệu trung bình là đại lượng được báo cáo. Điều kiện (ii) bảo đảm đại lượng báo cáo có cùng chiều với phán định,
kể cả khi tính biến thiên giữa các seed; điều kiện (iii) bảo đảm phán định không chỉ do một seed.

**Phạm vi của các kiểm định (phát biểu thẳng).** Phép thử Wilcoxon và khoảng bootstrap đo biến thiên **giữa người dùng**, với
ba seed này và cách lấy mẫu client này. Khoảng ràng buộc và điều kiện (iii) thêm một mô tả thô của biến thiên giữa các seed,
không phải một kiểm định ở mức đã biết. Không phép thử nào ở đây nói về: tập dữ liệu khác (chỉ MovieLens 1M); siêu tham số khác
(các cờ biên của tinh chỉnh được chép sang và một phán định liên quan tới cấu hình mang cờ phải nêu cờ đó; tinh chỉnh mục 7.5,
mục 7.8 ở đây); các lựa chọn kiến trúc đã cố định ở tinh chỉnh mục 2.3. Người dùng cũng không độc lập hoàn toàn: họ chia nhau
bảng phim chung đã huấn luyện; kiểm định coi các mô hình là cố định.

**Định cỡ (cỡ độ lớn, để đọc kết quả, không phải ngưỡng).** Ở một seed, SE ghép cặp của hiệu giữa hai cấu hình trên toàn bộ người
dùng đo được 0.0016–0.0035, trên sparse 0.0100 (tinh chỉnh mục 6, từ `per_user.csv` của B2/B3, cột validation). Trung bình ba
seed giảm nhiễu theo người dùng nhưng khoảng ràng buộc cộng thêm phương sai giữa seed; các số trên chỉ cho cỡ độ lớn.

**Không có ngưỡng hiệu tối thiểu cho phán định** (quyết định 2, mục 13.3). **Biên diễn đạt m = 0.01 NDCG@10**: chỉ đổi câu chữ (mục
7.8), không đổi phán định.

**Biên của dự đoán:** 0.001 NDCG là quy ước cố định của các đăng ký trước (tinh chỉnh mục 6), không phải ngưỡng nhiễu. Một dự
đoán "Đúng" không có nghĩa là có ý nghĩa thống kê (trừ F10, có quy tắc riêng).

## 7. Quy tắc quyết định và quy tắc báo cáo (ràng buộc)

### 7.1. Một so sánh của H1 (A = `adaptive_sum`, X ∈ {`baseline`, `personalized`, `pfedrec`}, G ∈ {toàn bộ, sparse})

Với p̃⁺ = p một phía A > X sau Holm trong H1⁺, p̃⁻ = p một phía A < X sau Holm trong H1⁻, [L, U] = khoảng ràng buộc (mục 6), D_s:
- **được ủng hộ** ⇔ p̃⁺ < 0.05 **và** L > 0 **và** D_42 > 0, D_43 > 0, D_44 > 0;
- **bị bác bỏ** ⇔ p̃⁻ < 0.05 **và** U < 0 **và** D_42 < 0, D_43 < 0, D_44 < 0;
- **không kết luận** ⇔ không thuộc hai trường hợp trên (hai trường hợp loại trừ nhau vì L > 0 và U < 0 không cùng xảy ra);
  `failed_conditions` ghi điều kiện nào không thỏa theo chiều của d̄: (i), (ii), (iii), hoặc tổ hợp;
- **không hợp lệ** ⇔ A hoặc X không có đủ ba seed hợp lệ (mục 7.7); không tính kiểm định nào cho so sánh này, và trong cả hai họ nó
  mang p = 1.0, nên kích thước họ Holm luôn là 6 (một so sánh thiếu không làm các so sánh khác dễ được ủng hộ hay bị bác bỏ hơn).
  Một đối thủ phân kỳ làm so sánh "không hợp lệ", **không bao giờ** là một lần Adaptive thắng (quyết định 5).
Mỗi so sánh được báo cáo bằng d̄, khoảng ràng buộc, khoảng bootstrap (mô tả), p̃⁺, p̃⁻, r, D_42 / D_43 / D_44 (bảng 4 của `RESULT.md`).

### 7.2. H1 toàn thể (thứ tự ưu tiên từ trên xuống)

1. **không được ủng hộ — Adaptive phân kỳ**: `adaptive_sum` có ít nhất một seed loại (b) (mục 3). Không tính so sánh nào.
2. **bị bác bỏ**: ít nhất một trong sáu so sánh "bị bác bỏ".
3. **được ủng hộ**: cả sáu "được ủng hộ".
4. **không phân định**: mọi trường hợp còn lại (có so sánh "không kết luận" hoặc "không hợp lệ", không có so sánh nào bị bác bỏ).
H1 trên người dùng sparse nằm **trong** họ sáu so sánh này, không phải một giả thuyết riêng (quyết định 3).

### 7.3. H2 (A = `personalized`, X = `baseline`)

Ràng buộc trên toàn bộ người dùng, cùng ba điều kiện như 7.1 với p⁺ và p⁻ thô (họ một phần tử): **được ủng hộ / bị bác bỏ /
không kết luận / không hợp lệ**. Theo nhóm (sparse, medium, dense): cùng quy tắc với Holm trên ba nhóm từng chiều; báo cáo, không
đổi phán định của H2. Câu báo cáo của H2 luôn kèm hệ quả của thiết kế (mục 12, câu 1): bảng người dùng của Baseline được gộp trung
bình trên mọi client của vòng, nên Baseline gần như không có phần riêng cho người dùng; H2 so sánh một vector người dùng riêng
với một mô hình gần như không cá nhân hóa, không phải với một vector chung đã học.

### 7.4. "Nơi đặt": PFedRec so với hai phương pháp họ BPR

Hai so sánh trên toàn bộ người dùng, `pfedrec` − `personalized` và `pfedrec` − `baseline`; p hai phía sau Holm trên hai (p̃),
khoảng ràng buộc, dấu theo seed: **PFedRec cao hơn** ⇔ p̃ < 0.05, L > 0, ba D_s > 0; **PFedRec thấp hơn** ⇔ p̃ < 0.05, U < 0, ba
D_s < 0; **không kết luận** ⇔ còn lại; **không hợp lệ** như 7.1. Theo nhóm: mô tả. Câu báo cáo luôn kèm điều kiện về kiến trúc
mặc định (mục 7.8): các phương pháp khác nhau ở nhiều hơn vị trí đặt phần riêng, nên hiệu không quy được cho riêng vị trí đặt.

### 7.5. Sàn (m so với ItemPop trên mục test)

Hai họ, mỗi họ năm so sánh: trên toàn bộ người dùng và trên 809 người dùng sparse. Với p̃ = p hai phía sau Holm trên năm trong họ,
khoảng ràng buộc của d̄(m, ItemPop) và D_s: **trên ItemPop** ⇔ p̃ < 0.05, L > 0, ba D_s > 0; **thấp hơn ItemPop** ⇔ p̃ < 0.05, U < 0,
ba D_s < 0; **không kết luận** ⇔ còn lại (câu báo cáo nêu điều kiện không thỏa, ví dụ một seed dưới ItemPop); **không hợp lệ** như
7.1. Một cấu hình "thấp hơn" hoặc "không kết luận" được báo cáo đúng như vậy, có số, không bị bỏ khỏi bảng. Medium và dense: mô tả.

### 7.6. Mô tả: `adaptive_sum` − `adaptive_module`

Bốn nhóm, cùng các đại lượng như 7.1 (p hai phía không hiệu chỉnh), không có phán định.

### 7.7. Lần chạy không hợp lệ, thay thế, lỗi và dừng

- Một (cấu hình, seed) **hợp lệ** khi thuộc loại (a) của mục 3, hoặc khi lần chạy lean thay thế nó sau ba lần hủy do hạ tầng.
- **Phân kỳ** (b): dòng của cấu hình ghi "phân kỳ ở seed S (vòng r)" cho seed đó; không chạy lại, không tinh chỉnh lại, không
  thay bằng seed khác. Cấu hình không có s(m, u); mọi so sánh có nó là "không hợp lệ (phân kỳ)". Số của các seed hợp lệ còn lại
  chỉ được báo cáo theo seed, kèm nhãn "trên < 3 seed".
- **Hủy do hạ tầng sau 3 lần thử** (c): ở **mọi** seed (kể cả 42), lần chạy lean của mục (cùng máy, `status == "ok"`) thay thế, mang
  nhãn "lean (hạ tầng)" trong mọi bảng; K12 không áp dụng cho mục đó (quyết định 6; câu "seed 42 is always Flower" của thiết kế mục 9
  gắn với một cửa sổ GPU không còn ràng buộc). Không có kết quả "thiếu seed vì hạ tầng".
- **Lệch** (d), hoặc (e)/(f) sau ba lần: dừng; không điền ô nào cho đến khi nguyên nhân được ghi ở mục 15. Hai nhánh:
  - sửa **ngoài** `CODE_PATHS` (ứng dụng `federated-v2`, wrapper, công cụ): phiên bản mới của đăng ký này; **chạy lại cả 15 mục**
    (mọi bản sửa trong `federated-v2/` đổi `source_sha256` của mọi lần chạy Flower); các lần chạy cũ được liệt kê trong bảng hủy;
    tinh chỉnh vẫn hợp lệ (K3 vẫn đúng);
  - sửa **trong** `CODE_PATHS`: các lần chạy cuối **vô hiệu** và được báo cáo như vậy; một chiến dịch mới cần đăng ký tinh chỉnh
    mới và đăng ký các lần chạy cuối mới, cả hai khai báo mọi số test đã thấy (kể cả của chiến dịch này).
- **Tinh chỉnh không đạt** (K1 hỏng): không mục nào bắt đầu; nguyên nhân được sửa và **toàn bộ lưới** chạy lại dưới một phiên bản
  mới của đăng ký tinh chỉnh; quy tắc ở đây không đổi; `PLAN.json` dựng lại từ `SELECTED.json` mới.
- **Chiến dịch bị dừng** (vì bất kỳ lý do nào ngoài các quy tắc trên, ví dụ quyết định của tác giả hay GVHD) sau khi mục 1 đã bắt
  đầu: mọi mục đã phân loại được báo cáo theo seed, mô tả, **không phán định** nào; lý do ghi ở mục 15; trạng thái thành `ĐÃ RÚT`
  hoặc ghi rõ phần đã chạy; báo cáo gửi GVHD gồm mọi mục đã chạy (quyết định 8 của tác giả, mục 13.3).
- Không nội suy, không phân tích "trên các seed còn lại" cho bất kỳ phán định nào.

### 7.8. Báo cáo: bảng và câu cố định (chọn trong `RESULT.md`, không viết lại)

Mọi văn bản đi vào luận văn không dùng thuật ngữ hạ tầng (máy trạm, CPU, lean, wrapper, W&B); tiêu đề các bảng và câu ghi "(chỉ khi
GVHD đồng ý)". Một so sánh đơn lẻ dùng "không kết luận"; chỉ H1 toàn thể dùng "không phân định". "Sparse" luôn được định nghĩa ở
lần đầu xuất hiện trong một câu: "809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh)".

**Cờ biên của tinh chỉnh.** Bảng 1 của `RESULT.md` chép cho mỗi cấu hình: cờ lr (`edge`: thấp nhất / bên trong / cao nhất, sau quy
tắc biên của tinh chỉnh), vị trí trên trục K và lr_eta (`axes`), `above_itempop` và `extension_sides`. Mọi phán định H1, H2, "Nơi
đặt" hay sàn liên quan tới một cấu hình mang cờ (lr ở biên, K = 16, lr_eta = 20) đi kèm câu cờ dưới đây. Cờ không đổi quy tắc.

**Bảng chính (chỉ khi GVHD đồng ý).** Một dòng mỗi cấu hình + một dòng ItemPop; cột: NDCG@10 trung bình ± độ lệch chuẩn qua ba
seed trên toàn bộ, sparse, medium, dense; HR@10 và MRR (toàn bộ) trung bình ± độ lệch chuẩn. Dòng `adaptive_module` ghi "(như bản đã
trích dẫn; mô tả)". Chú thích cố định, đặt **trên** bảng: "Giao thức v2: 6040 client (1 người dùng = 1 client), 604 client mỗi
vòng, 100 vòng; mọi người dùng được chấm ở vòng cuối với trạng thái riêng họ giữ lúc đó; mỗi người dùng một danh sách cố định gồm
mục test và 99 mục âm, chung cho mọi phương pháp và seed; trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44); siêu tham số chọn
trên mục validation với seed 7 từ một lưới đã đăng ký."

**Bảng so sánh ghép cặp (chỉ khi GVHD đồng ý).** H1 (6 dòng), H2 (1 dòng), "Nơi đặt" (2 dòng), sàn toàn bộ (5) và sàn sparse (5):
d̄ [khoảng ràng buộc], p sau Holm, r, dấu của ba hiệu theo seed, phán định. Phụ lục: bảng theo seed, bảng validation, khoảng
bootstrap, so sánh medium/dense, `adaptive_sum` − `adaptive_module`, t qua seed, đường học.

**Câu theo kết quả** ({…} điền từ bảng; "ở cấu hình đã chọn" = "ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký,
trên MovieLens 1M"):
- **H1 được ủng hộ:** "Ở cấu hình đã chọn, trên ba seed này, Adaptive (khởi tạo fusion đã sửa) có NDCG@10 trên mục test cao hơn
  Baseline ({d̄} [{L}, {U}] trên toàn bộ; {d̄} [{L}, {U}] trên sparse), Personalized ({…}; {…}) và PFedRec ({…}; {…}), trên toàn bộ
  6040 người dùng và trên 809 người dùng sparse (18–28 mục huấn luyện; không phải người dùng khởi đầu lạnh); điểm theo người dùng
  trung bình ba seed; Wilcoxon một phía, Holm trên sáu so sánh, p < 0.05; khoảng 95% gồm biến thiên giữa các seed nằm trên 0;
  hiệu dương ở cả ba seed."
- **H1 bị bác bỏ:** "H1 bị bác bỏ ở cấu hình đã chọn: Adaptive (khởi tạo fusion đã sửa) thấp hơn {X} trên {nhóm} (hiệu {d̄} [{L},
  {U}], p sau Holm {p̃⁻}, âm ở cả ba seed)." — một câu cho mỗi so sánh bị bác bỏ.
- **H1 không phân định:** "H1 không được ủng hộ ở cấu hình đã chọn." rồi, cho mỗi so sánh "không kết luận", đúng một câu theo điều
  kiện không thỏa:
  - (ii) không thỏa (khoảng chứa 0): "Dữ liệu không phân biệt được Adaptive với {X} trên {nhóm} (hiệu {d̄} [{L}, {U}])."
  - chỉ (i) không thỏa: "Adaptive cao hơn {X} trên {nhóm} theo khoảng ({d̄} [{L}, {U}]) và ở cả ba seed, nhưng p sau Holm là {p̃}
    (≥ 0.05): không kết luận."
  - chỉ (iii) không thỏa: "Khoảng của hiệu giữa Adaptive và {X} trên {nhóm} nằm {trên / dưới} 0 ({d̄} [{L}, {U}]), nhưng hiệu ngược
    dấu ở seed {S} (D = {D_S}): không kết luận."
  - (i) và (iii) cùng không thỏa: ghép hai câu trên.
  — kèm câu độ nhạy cố định: "Với ba seed, quy tắc này chỉ ủng hộ được một hiệu trên người dùng sparse cỡ 0.03 NDCG@10 trở lên;
  'không kết luận' không phải bằng chứng là không có hiệu."
- **Adaptive phân kỳ:** "H1 không được ủng hộ: ở cấu hình đã chọn, Adaptive (khởi tạo fusion đã sửa) phân kỳ ở seed {S}."
- **So sánh không hợp lệ vì đối thủ:** "So sánh với {X} không phán định được vì {X} phân kỳ ở seed {S}."
- **Sàn sparse cạnh mọi phán định sparse của H1** (luôn có): "Trên 809 người dùng sparse, ItemPop đạt {ip_sparse}; Adaptive {ở trên
  / thấp hơn / không kết luận so với} mốc này (hiệu {d̄} [{L}, {U}])."
- **Biên diễn đạt m = 0.01:** một so sánh "được ủng hộ" (hoặc "bị bác bỏ", "PFedRec cao hơn/thấp hơn", "trên/thấp hơn ItemPop") với
  |d̄| < 0.01 thêm "(hiệu nhỏ hơn 0.01 NDCG@10)"; một so sánh "không kết luận" có cả khoảng ràng buộc trong (−0.01, 0.01) thêm "nếu có
  khác biệt thì nhỏ hơn 0.01 NDCG@10". Phán định không đổi.
- **H2:** "Personalized {cao hơn / thấp hơn / không kết luận so với} Baseline trên toàn bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁺
  hoặc p⁻}{, điều kiện không thỏa: …}). Bảng người dùng của Baseline được gộp trung bình trên mọi client của vòng, nên Baseline
  gần như không có phần riêng cho người dùng: H2 so sánh một vector người dùng riêng với một mô hình gần như không cá nhân hóa,
  không phải với một vector chung đã học."
- **Nơi đặt:** "Ở cấu hình mặc định của từng phương pháp (kiến trúc, hàm mất mát, số mẫu âm, chiều nhúng và bộ tối ưu khác nhau;
  chỉ ba trục được tinh chỉnh), PFedRec {cao hơn / thấp hơn / không kết luận so với} {Personalized / Baseline} trên toàn bộ người
  dùng (hiệu {d̄} [{L}, {U}], p sau Holm {p̃}); hiệu này không quy được cho riêng vị trí đặt phần riêng."
- **Sàn:** "{X} thấp hơn mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}], p sau Holm {p̃}, âm ở cả ba seed)." /
  "{X} không kết luận được so với ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}]; điều kiện không thỏa: {…}, ví dụ
  {X} dưới ItemPop ở seed {S})." / "{X} trên mốc ItemPop trên mục test, {toàn bộ / sparse} (hiệu {d̄} [{L}, {U}])."
- **Cờ:** "Siêu tham số của {X} nằm ở {biên dưới / biên trên} của dải tốc độ học đã thử (hoặc ở K = 16, hoặc ở lr_eta = 20); tối ưu
  có thể nằm ngoài dải."
- **Phạm vi (luôn có):** "Phép thử theo người dùng đo biến thiên giữa người dùng với ba seed và cách lấy mẫu client này; biến thiên
  giữa các lần huấn luyện chỉ được mô tả bằng khoảng có tính ba seed và dấu theo seed; không câu nào nói về tập dữ liệu, siêu tham
  số hay kiến trúc khác."
- **Biến thể như bản đã trích dẫn (luôn có, mô tả):** "Với khởi tạo fusion của module như bản đã trích dẫn, NDCG@10 trên mục test là
  {S̄} ± {SD} (hiệu với biến thể chính {d̄} [{L}, {U}]); đây là mô tả, không phải kiểm định."
- **Số cũ cạnh số mới** (mục 7.9): hai danh sách và câu cố định.
- Một kiểm tra tin cậy hỏng → không báo cáo bảng nào (mục 8).

### 7.9. Số cũ cạnh số mới

Khi một số của giao thức cũ (các run đã trích dẫn, E4, E9) đứng cạnh một số ở đây, hai danh sách được nêu:
- **Giao thức (năm):** danh sách cố định so với rút lại mỗi vòng; quy tắc xếp hạng khi điểm bằng nhau (cũ: mục đích đứng đầu; mới:
  theo vị trí ngẫu nhiên có seed); mỗi người dùng ít hơn một tương tác huấn luyện; vòng cuối so với vòng tốt nhất; mẫu âm huấn
  luyện sạch so với rò rỉ (thiết kế mục 6, "As built").
- **Huấn luyện (bảy):** weight decay ở mức bộ tối ưu, dựng lại ở mỗi lượt tham gia → không có; hệ số proximal 0.01 → 0; epoch hiệu
  chuẩn cuối (PFedRec, Adaptive) → bỏ; vector người dùng ban đầu của Personalized lớn hơn khoảng mười lần → khởi tạo chung cho ba
  phương pháp họ BPR; siêu tham số đã trích dẫn → K, lr, quy tắc gộp đã tinh chỉnh; chính sách trọng số client không module nào áp
  → áp theo từng phương pháp; một lần chạy GPU không seed → ba lần chạy CPU có seed. Với Adaptive còn nêu: phạt `n < 20` áp cho
  177 người dùng thay vì 86 (thiết kế mục 6).
- **Câu cố định:** "Khác biệt giữa số cũ và số mới không thể quy cho riêng một yếu tố nào trong các yếu tố trên." Không có phép thử
  thống kê nào giữa số cũ và số mới.

### 7.10. Lạc quan do chọn lọc

- Số **test** của các lần chạy này không mang lạc quan của việc chọn: việc chọn dùng mục validation và seed 7; ở đây seed mới
  và mục test chưa bao giờ được dùng để chọn.
- Số **validation** của các lần chạy này mang độ khớp của siêu tham số với chính các mục validation đó (chúng được chọn để tốt
  trên các mục này, dù ở seed khác); chúng chỉ được báo cáo mô tả (F4).
- **Cái mang sang (sai lệch Q14 của tinh chỉnh):** vùng lưới được đặt bởi người đã thấy số test của B1 (Baseline, giao thức cũ,
  cùng phim test), B2 (Personalized, v2, seed 7) và ItemPop; với PFedRec qua cấu hình bài báo và run đã trích dẫn. Số test ở đây
  là có điều kiện trên vùng lưới đó. Thêm E3, E9, E10: người viết bản đăng ký này đã đọc số test theo nhóm của B2, của bốn run đã
  trích dẫn và của ItemPop trên danh sách cũ khi viết các dự đoán.

### 7.11. Không dừng giữa chừng; không ai thấy số test trước khi phân loại xong; GVHD

- Cả 15 lần chạy được làm theo thứ tự đăng ký **bất kể số của chúng**. Không lần chạy nào bị dừng, lặp, bỏ hay đổi thứ tự vì số của
  nó (chỉ các quy tắc của mục 3 và 7.7).
- **Không kênh tự động nào hiển thị một số test trước khi cả 15 mục được phân loại** (quyết định 7): (i) W&B, thông báo cuối và
  console của `federated-v2` chỉ hiển thị điểm validation (commit `acb2ca5`, P2); (ii) wrapper chuyển đầu
  ra của Flower và lean vào tệp nhật ký của mục, terminal chỉ hiển thị trạng thái và phân loại (runner lean in số test ra console);
  (iii) mỗi mục chỉ commit `RUN.json` và `CROSSCHECK.json` (không chứa số test); các tệp chứa số test (`results.json`, `per_user.csv`
  của cả hai đường) được commit **một lần**, sau khi cả 15 mục được phân loại; `analyse` từ chối chạy trước đó; (iv) `RESULT.md`
  mục 0 có dòng "ai đã thấy số test nào trước khi việc phân loại hoàn tất". Không ô nào của `RESULT.md` được điền trước đó.
- **GVHD (quyết định 8 của tác giả, 15/12/2026; cô không được báo trước các lần chạy):** mọi phán định ở đây, kể cả phán định âm,
  được báo cho GVHD dù kết quả thế nào; nếu chiến dịch dừng sau khi
  mục 1 đã bắt đầu, báo cáo gửi cô gồm mọi mục đã chạy (mục 7.7). Việc số có vào luận văn hay không vẫn do cô quyết.

### 7.12. Thay đổi sau bảng tinh chỉnh hoặc sau mục 1

- Một thay đổi mục 5–9 (chấm điểm, thống kê, quy tắc, kiểm tra tin cậy, dự đoán), kể cả một thay đổi của một quyết định ở mục 13.3,
  ghi vào một commit **có** commit thêm `SELECTED.json` làm tổ tiên — hoặc đẩy lên `origin/registration/v2-final-runs` sau khi
  `SELECTED.json` đã có trên remote — là **sai lệch**, được ghi "viết sau khi bảng tinh chỉnh đã có", và phán định theo phiên bản
  trước đó được báo cáo **trước** phán định theo phiên bản mới. Nếu bảng tinh chỉnh lên remote trước khi v1.1 được đẩy lên nhánh
  riêng, `REG` = `69e2e87` (v1.0) và mọi sửa đổi của v1.1 là sai lệch theo nghĩa này (các quyết định của tác giả ở E11 vẫn được ghi
  là đã làm trước khi có kết quả tinh chỉnh, theo mục 15).
- Mọi thay đổi mục 5–8 sau khi mục 1 đã bắt đầu: một dòng ở mục 15, và kết quả theo quy tắc gốc vẫn được báo cáo trước (K16).

## 8. Kiểm tra tin cậy (bắt buộc; một kiểm tra hỏng là dừng, không điền ô kết quả nào)

`REG` = commit của phiên bản README có hiệu lực khi mục 1 bắt đầu (mục 15; ghi vào `PLAN.json` bởi `v2_final.py plan
--registration`). `S_ADD` = commit đầu tiên thêm `results/federated_v2/tuning_seed7/runs/SELECTED.json`. `REG_RUN` = commit cuối
cùng thay đổi một đường dẫn của `BOUND_PATHS` (mục 2.5), tính lại ở mỗi lần khởi động và ghi vào `RUN.json` của từng mục.

| # | Kiểm tra | Điều kiện đạt | Khi nào, ai kiểm |
|---|---|---|---|
| K0 | Đăng ký trước bảng tinh chỉnh | (a) **tổ tiên:** `git merge-base --is-ancestor S_ADD REG` **sai** (bảng không là tổ tiên của bản đăng ký); `git merge-base --is-ancestor REG REG_RUN` đúng; điều tương tự (`S_ADD` không là tổ tiên) cho **mọi** commit đã thay đổi mục 5–9 của README trước mục 1, nếu không thì mục 7.12 áp dụng. (b) **nhánh remote** (quyết định 9 của tác giả): `REG` và mọi commit đó có trên `origin/registration/v2-final-runs` (`git merge-base --is-ancestor <commit> origin/registration/v2-final-runs` đúng); thời điểm đẩy từng commit lên nhánh này và thời điểm đẩy `S_ADD` lên `origin/feat/clean-retraining-campaign` được đọc từ lịch sử hoạt động (push) của kho trên GitHub và ghi vào `RESULT.md`; một commit thay đổi mục 5–9 được đẩy **sau** `S_ADD` là sai lệch (mục 7.12). Lúc viết v1.1: `69e2e87` đã có trên nhánh riêng trong khi `origin/feat/clean-retraining-campaign` còn ở `87c84af`. (c) nhánh được tích hợp bằng merge, **không bao giờ** rebase (rebase làm mất bằng chứng tổ tiên và đổi mã commit). Ngày commit được ghi nhưng không phải bằng chứng (đặt được bằng tay) | `v2_final.py plan`, wrapper (bước 0) và người phân tích |
| K1 | Tinh chỉnh xong và đạt | README tinh chỉnh ở trạng thái `ĐÃ CHẠY`; `tuning_seed7/RESULT.md` có T0–T10 đều ĐẠT; `SELECTED.json` đã commit; mọi cấu hình có `valid_points ≥ 1`. Hỏng → mục 7.7 | trước mục 1; người phân tích |
| K2 | `PLAN.json` là bản chép máy móc | `v2_final.py plan` chạy lại từ `SELECTED.json` đã commit cho `PLAN.json` trùng từng byte với bản đã commit; 15 mục đúng thứ tự mục 4; với mọi mục `parse_overrides(hparams.split())` = `settings`, `item_aggregation` = `SELECTED.json`; `selected_sha256` = sha256 của `SELECTED.json` đã commit; `wandb-entity` = `vinh-federated-learning` | trước mục 1; công cụ + người phân tích |
| K3 | Mã = mã của tinh chỉnh | `git diff --quiet 5a91cac REG_RUN -- CODE_PATHS` đúng; `environment.source_sha256` của mọi lần chạy **lean** bằng `SELECTED.json` → `provenance.source_sha256[<method>]` | trước mục 1 (wrapper) và sau (người phân tích) |
| K4 | Cổng tương đương trên máy trạm | do wrapper chạy ở bước 0, trước mục 1: bốn lần `v2_equivalence_gate.py` (mục 14.3) đều có `GATE.json` với `passed = true` và mỗi phương pháp `users_trained_more_than_once ≥ 5`; `environment.hostname` trong `results.json` của các lần chạy cổng là máy chạy; `environment.git_commit` của chúng là `REG_RUN` hoặc một commit không khác `REG_RUN` ở `BOUND_PATHS`; `GATE.json` và các `results.json` đó được commit (chỉ chứa số validation) | wrapper (từ chối chạy mục nào nếu hỏng) + người phân tích |
| K5 | Cấu hình đúng | mỗi lần chạy (Flower và lean): `config.method`, `run_seed` = PLAN; `num_rounds` = 100, `fraction_train` = 0.1, `eval_every` = 5, `targets` = `both`, `item_aggregation` = PLAN, `weight_policy` = `num_positives` (BPR) / `uniform` (PFedRec), `device` = cpu; Flower `save_states` = `all`, `transport` = `flower`; lean `save_states` = `none`; `config.hparams` của Flower = của lean = siêu tham số của dòng điểm chọn trong `TUNING_TABLE.csv` (mọi cột `hp_*`, so sánh số) | người phân tích (công cụ `analyse` từ chối nếu sai) |
| K6 | Trạng thái và phân loại | mỗi mục có phân loại (a)–(f) trong `RUN.json` khớp với các `results.json`; số lần thử ≤ 3 mỗi đường; không mục (d) nào còn mở; mỗi thay thế bằng lean có ba lần Flower bị hủy ghi lại | người phân tích |
| K7 | Người dùng và cột | `per_user.csv` của mọi lần chạy hợp lệ (cả hai đường): 6040 dòng, cột đúng `user_idx, user_group, valid_rank, valid_hr10, valid_ndcg10, test_rank, test_hr10, test_ndcg10`, `user_idx` = 0…6039, không giá trị thiếu, nhóm 809 / 2322 / 2909; `summary` của `results.json` = tính lại từ `per_user.csv` | công cụ `analyse` + người phân tích |
| K8 | Bundle | `bundle_contract` của mọi `results.json` và `per_user.csv.meta.json` = `84c2ce45…8c64dd` | công cụ `analyse` (từ chối bảng của bundle khác) |
| K9 | Lấy mẫu client | `clients_per_round` = 604; 100 danh sách, mỗi danh sách 604 người dùng khác nhau; sha256 của `json.dumps(selected_clients_per_round)` = giá trị của seed ở mục 2.2.1; `never_sampled_users` = []; `train_loss_per_round` có 100 giá trị hữu hạn; `in_loop` có 20 dòng (vòng 5, 10, …, 100) | người phân tích |
| K10 | Một máy, một bộ thư viện | một `hostname` cho cả 30 lần chạy và bốn cổng; một giá trị mỗi `torch_version`, `numpy_version`, `python_version`; một `flwr_version` và một `ray_version` cho 15 lần chạy Flower; `torch_threads` = 1 ở mọi lần chạy; luồng client trong `transport` = 1; `message-timeout` = 1800 trong `transport`. Phiên bản thư viện và tên máy được **so với** `provenance` của `SELECTED.json` và ghi lại; khác nhau thì khai báo, **không** dừng | người phân tích (chép giá trị vào `RESULT.md`) |
| K11 | Mã và cây sạch | `git_dirty` = false ở mọi lần chạy; mọi `git_commit` là `REG_RUN` của mục đó (ghi trong `RUN.json`) hoặc một commit không khác nó ở `BOUND_PATHS`; một `source_sha256` cho mỗi `method` trong các lần chạy Flower và một trong các lần chạy lean | wrapper + người phân tích |
| K12 | Đối chiếu lean | mỗi mục (a): `CROSSCHECK.json` có `identical = true` — `per_user.csv` trùng từng byte; `final_global_sha256`, `final_server_state_sha256`, `selected_clients_per_round`, `train_loss_per_round`, `in_loop`, `summary`, `never_sampled_users`, `nonfinite_users`, `status`, `bundle_contract` bằng nhau; `hparams` và `weight_policy` bằng nhau; ≥ 5 người dùng tham gia hơn một lần (hàm `compare` của `v2_equivalence_gate.py`). `per_user.csv` của lean **luôn** được commit (cùng các tệp chứa số test, mục 7.11) để người phân tích chạy lại `compare` trên laptop và để một seed thay bằng lean dựng lại được | wrapper (dừng hàng đợi nếu sai) + người phân tích |
| K13 | Đĩa, trạng thái riêng, thời gian chờ | `RUN.json` ghi dung lượng trống trước và sau, đường dẫn trạng thái riêng; mục Adaptive chỉ bắt đầu khi còn ≥ 10 GB trống trên hệ tệp của trạng thái riêng (≥ 3 GB với mục khác); sau mục hợp lệ thư mục trạng thái riêng có đúng 6040 tệp `user_<u>.pt`; bước lưu trữ có manifest sha256 được kiểm trước khi xóa bản gốc; mọi lần hết thời gian được ghi, nhóm tiến trình đã bị giết và không còn tiến trình mồ côi trước lần thử sau | wrapper + người phân tích |
| K14 | ItemPop tái lập | công cụ `analyse` tính ItemPop trên bundle: test NDCG@10 và HR@10 làm tròn 4 chữ số = 0.2397 và 0.4444; validation = 0.24960448 (8 chữ số) và HR@10 0.461093 | công cụ + người phân tích |
| K15 | Đủ, đúng thứ tự, không ghi đè | 15 mục có phân loại; thời điểm bắt đầu tăng theo thứ tự mục 4; mỗi thư mục `flower/<method>/<run_id>/` có đúng một `results.json`; các tệp `results.json`, `per_user.csv`, `per_user.csv.meta.json`, `CROSSCHECK.json` dưới `runs/` chỉ được thêm một lần và không bao giờ sửa (`git log --diff-filter=M` rỗng cho chúng; `RUN.json`, `RUNS_SHA256.txt`, `QUEUE.json` được phép cập nhật); `RUNS_SHA256.txt` khớp mọi tệp đã commit | người phân tích |
| K16 | Công cụ phân tích cố định trước khi chạy | `v2_final.py` và `gate_stats.py` được commit trước mục 1 (tổ tiên của `REG_RUN` của mục 1); `ANALYSIS.json` ghi `tool_sha256` = sha256 của `git show <REG_RUN của mục 1>:scripts/thesis/v2_final.py` và `gate_stats_sha256` tương tự; **mọi thay đổi mục 5–8 hoặc công cụ sau khi mục 1 đã bắt đầu** là một dòng ở mục 15, và kết quả theo quy tắc và bản công cụ gốc vẫn được báo cáo trước | người phân tích |
| K17 | Không ai thấy số test trước khi phân loại xong | mỗi commit của wrapper trước khi 15 mục được phân loại chỉ chứa `RUN.json`, `CROSSCHECK.json`, `QUEUE.json` và tệp cổng; các tệp chứa số test được thêm trong **một** commit sau đó; `ANALYSIS.json` ghi thời điểm chạy `analyse` sau commit đó; mã của `federated-v2` ở `REG_RUN` có thay đổi "chỉ validation" (kiểm thử của ứng dụng qua); dòng "ai đã thấy số test nào" của `RESULT.md` được điền | người phân tích |

Mỗi lần chạy bị hủy hay chạy lại được ghi một dòng trong `RESULT.md` (ngày, mục, lần thử, lý do, xử lý), kể cả khi không có ô
nào được tạo ra. Kết quả của một lần chạy bị hủy không được dùng để sửa bất kỳ mục nào đã đăng ký.

## 9. Dự đoán đăng ký trước

**Quy tắc phán định chung** (như tinh chỉnh mục 9): mỗi dự đoán là một bất đẳng thức; **Đúng** nếu nó thỏa với biên 0.001;
**Sai** nếu chiều ngược lại thỏa với biên 0.001; **Không phân biệt** nếu đại lượng quyết định nằm trong ±0.001 quanh ngưỡng, hoặc
một cấu hình cần cho dự đoán không có đủ ba seed hợp lệ (trừ khi dự đoán nêu cách khác; F10 có quy tắc riêng). Biên 0.001 là quy
ước (mục 6). Mọi đại lượng là trung bình qua ba seed trên mục test (trừ F4, F6). IP_T là giá trị tái lập ở K14.

**Liên hệ với tinh chỉnh.** F1 và F3 dựa trên lập luận "Baseline ≈ mức phổ biến" mà D1, D3, D7 của tinh chỉnh kiểm trên mục
validation. Tinh chỉnh mục 9 ghi rằng nếu D1, D3 hoặc D7 Sai thì lập luận đó "phải được viết lại trước khi đăng ký các lần chạy
cuối". Bản này được đăng ký **trước** bảng tinh chỉnh: nếu D1, D3 hoặc D7 Sai, một dòng ở mục 15 ghi rằng tiền đề của F1 và F3 đã
bị bác bỏ trên mục validation; F1, F3 và mọi quy tắc **không đổi** (sai lệch Q9).

**Độ rủi ro.** F2 (với Personalized, PFedRec), F4 và F7 rủi ro thấp: E2, E3, E4, E9, E10 gần như đã cho biết câu trả lời. F1 và F3
phụ thuộc lập luận về Baseline. F6 không có bằng chứng nhiều seed nào và một phần do nhiễu quyết định. F8–F10 là về đóng góp C2;
bằng chứng duy nhất đo được cho F10 (E9) đi ngược chiều.

| # | Dự đoán | Lập luận | Quyết định bởi |
|---|---|---|---|
| F1 | **H2 rõ rệt:** d̄_toàn bộ(`personalized`, `baseline`) > 0.02 | hàng người dùng của Baseline gộp trung bình trên 604 client nên mỗi lượt chỉ đổi w_u ≈ 1/600 cập nhật cục bộ với người dùng có số mục trung bình (tinh chỉnh mục 2.3); Giai đoạn 0: bảng người dùng của Baseline đã trích dẫn vẫn ở thang khởi tạo (E5) → Baseline gần mức phổ biến (F3). Vector riêng của Personalized nhận đủ cập nhật; B2 (Personalized ngoài lưới) cách ItemPop khoảng 0.071 trên mục test (0.3111 so với 0.2397) — đó là khoảng cách tới ItemPop, **không** phải một hiệu Personalized − Baseline; nếu Baseline gần ItemPop, hiệu H2 có thể cỡ đó. Ngưỡng 0.02 chừa chỗ cho rủi ro đã nêu ở D5/D7 của tinh chỉnh: ở lr và K lớn Baseline học được người dùng dense (48% số người dùng) | `COMPARISONS.csv`, dòng H2 toàn bộ, `mean_diff_ndcg` |
| F2 | **Trên mức phổ biến:** d̄_toàn bộ(m, ItemPop) > 0 với m ∈ {`personalized`, `pfedrec`, `adaptive_sum`}. Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 3/3 thỏa; Sai nếu ≥ 1 ngược; còn lại Không phân biệt | PFedRec tự bù pha loãng bằng tốc độ học bảng phim; các run PFedRec đã trích dẫn (giao thức cũ, C = 0.1, cấu hình bài báo) đạt 0.3447 (`cf72e0`) và 0.3352 (`ef41ab`) so với ItemPop cũ 0.2400 (E4, E10). Personalized: B2 +0.071 trên ItemPop. `adaptive_sum` có đường CF của Personalized (pha với prototype) cộng mạng riêng, với lr, K đã tinh chỉnh. Rủi ro thật cho `adaptive_sum`: không có bằng chứng hợp lệ nào (run Adaptive đã trích dẫn chưa học, E4). Không dự đoán cho `baseline` (F3) và `adaptive_module` | `COMPARISONS.csv`, ba dòng sàn toàn bộ, `mean_diff_ndcg` |
| F3 | **Baseline ở gần mức phổ biến:** \|S̄_toàn bộ(`baseline`) − IP_T\| ≤ 0.03. Đúng nếu ≤ 0.029; Sai nếu > 0.031 | như F1; cùng lập luận với D7 của tinh chỉnh, nay trên mục test qua ba seed | `COMPARISONS.csv`, dòng sàn `baseline` toàn bộ |
| F4 | **Test thấp hơn validation:** V̄_toàn bộ(m) − S̄_toàn bộ(m) > 0 cho cả năm cấu hình (trung bình qua seed của cùng các lần chạy). Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 5/5 thỏa; Sai nếu ≥ 1 ngược | (i) tính chất của mục giữ lại: ItemPop 0.2496 trên validation, 0.2397 trên test (−0.0099); mục test là tương tác mới nhất, và khi thời điểm bằng nhau phim có chỉ số lớn nhất bị giữ lại (mới hơn, ít phổ biến hơn; thiết kế mục 6); (ii) B2: 0.3343 → 0.3111 và 0.2347 → 0.2209; (iii) siêu tham số được chọn trên chính các mục validation này (mục 7.10) | `MAIN_TABLE.csv`, `target` valid và test, nhóm toàn bộ, `ndcg10`, `mean_over_seeds` |
| F5 | **Sửa khởi tạo fusion không làm Adaptive kém đi:** S̄_toàn bộ(`adaptive_sum`) − S̄_toàn bộ(`adaptive_module`) > −0.003. Đúng nếu > −0.002; Sai nếu < −0.004 | như D4a của tinh chỉnh (cùng ngưỡng): khởi tạo `sum` bỏ được các client đẩy bảng phim ngược chiều (49.8% người dùng có trọng số CF âm ở seed 7 với `module`); lớp fusion vẫn học được; ở lr đã tinh chỉnh dấu có thể đổi sớm nên khác biệt có thể biến mất, vì vậy ngưỡng cho phép "không khác" | `COMPARISONS.csv`, dòng mô tả `adaptive_sum` − `adaptive_module`, toàn bộ |
| F6 | **Ổn định qua seed:** độ lệch chuẩn qua ba seed (ddof = 1) của NDCG@10 toàn bộ trên mục test < 0.01 cho cả năm cấu hình. Đúng nếu cả năm < 0.009; Sai nếu ít nhất một > 0.011; cấu hình có < 3 seed hợp lệ → Không phân biệt cho cả dự đoán trừ khi đã có một cấu hình > 0.011 | mỗi trung bình theo seed lấy trên 6040 người dùng với cùng danh sách; seed chỉ đổi khởi tạo, thứ tự client, dropout và mẫu âm. Bằng chứng duy nhất: B2 và B3 chỉ khác hạt giống dropout, chênh 0.00009 (tinh chỉnh mục 6). **Rủi ro (nhiễu quyết định một phần):** một độ lệch chuẩn từ ba giá trị có 2 bậc tự do; nếu phân phối chuẩn, P(SD ước lượng > c) = exp(−c²/σ²): với σ thật 0.008, xác suất SD ước lượng > 0.011 là 0.15 cho một cấu hình và khoảng 0.56 cho ít nhất một trong năm; với σ = 0.006: 0.035 và khoảng 0.16. Một "Sai" của F6 vì vậy là bằng chứng yếu; cấu hình chọn ở biên lr có thể thật sự không ổn định | `MAIN_TABLE.csv`, test, toàn bộ, `ndcg10`, `sd_over_seeds` |
| F7 | **Sparse cao hơn dense:** S̄_sparse(m) − S̄_dense(m) > 0 cho cả năm cấu hình. Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 5/5 thỏa; Sai nếu ≥ 1 ngược | mục giữ lại của người dùng sparse thường là phim phổ biến (phân vị phổ biến trung vị của phim test: sparse 0.904, dense 0.811; E10), mà mọi phương pháp chấm cao qua bias phim và bảng phim chung. Bằng chứng: ItemPop trên validation v2: 0.3009 / 0.2173; ItemPop trên test, danh sách cũ: 0.2879 / 0.2118 (E10); B3 (validation): 0.2763 / 0.2046; B2 trên test (E3): 0.2638 / 0.1943 và 0.3643 / 0.2664; bốn run đã trích dẫn (E9): sparse > dense ở cả bốn | `MAIN_TABLE.csv`, test, sparse và dense, `ndcg10` |
| F8 | **H1 không được ủng hộ:** phán định H1 toàn thể (mục 7.2) ≠ "được ủng hộ". Đúng nếu là "bị bác bỏ", "không phân định" hoặc "không được ủng hộ — Adaptive phân kỳ"; Sai nếu "được ủng hộ" (không có Không phân biệt) | (1) với α học được tắt, α cố định trong [0.1, 0.95] theo luật, nên điểm CF của Adaptive dùng p_hiệu dụng = α·p_riêng + (1 − α)·p_chung: phần riêng của người dùng bị co về prototype quần thể (α trung vị 0.457) và Adaptive không thể tái tạo đúng điểm của Personalized; (2) ở lượt tham gia đầu tiên khi đã có prototype, vector riêng không đổi (α = 0) và vector chưa huấn luyện được gửi lên prototype với trọng số đầy đủ (thiết kế mục 8): khoảng một trong mười lượt của mỗi người dùng mất cho vector riêng; (3) mạng riêng 197 633 tham số chỉ học từ khoảng 164 mục của chính người dùng (18–28 với sparse) qua khoảng 10 × K lượt; ngoài ra (4) yêu cầu của H1 rất chặt: sáu so sánh, kể cả trên sparse với độ nhạy cỡ 0.03 (mục 6). **Không** có bằng chứng hợp lệ nào về thứ tự giữa các phương pháp: các run đã trích dẫn có Adaptive dưới Personalized và PFedRec (E4), nhưng ba run họ BPR chưa học (E5), nên thứ tự đó không nói gì về các phương pháp đã sửa. **Ba kịch bản (ghi nhận, không phải phán định)** theo d̄_toàn bộ(`adaptive_sum`, `personalized`): A "ngang Personalized" \|d̄\| ≤ 0.005; B "thua Personalized" d̄ < −0.005; C "hơn Personalized" d̄ > 0.005. Kỳ vọng: A hoặc B. Đại lượng phân biệt: d̄ và khoảng ràng buộc của nó | `RESULT.md` bảng 5 (phán định H1 toàn thể); `COMPARISONS.csv`, dòng H1 `personalized` toàn bộ (kịch bản) |
| F9 | **Adaptive hơn Baseline:** so sánh H1 `adaptive_sum` − `baseline` trên toàn bộ người dùng là "được ủng hộ". Đúng nếu "được ủng hộ"; Sai nếu "bị bác bỏ"; Không phân biệt nếu "không kết luận" hoặc "không hợp lệ" | Baseline gần mức phổ biến (F3); `adaptive_sum` có vector và mạng riêng nhận đủ cập nhật cục bộ và một bảng phim chung học được; F2 kỳ vọng nó trên ItemPop | `COMPARISONS.csv`, dòng H1 `baseline` toàn bộ, `verdict` |
| F10 | **Cơ chế cho người dùng sparse (tương đối):** Δ = d̄_sparse(`adaptive_sum`, `personalized`) − d̄_dense(`adaptive_sum`, `personalized`) > 0. **Quy tắc riêng:** SE_Δ = √(var_sparse(d)/809 + var_dense(d)/2909 + s_Δ²/3), var theo người dùng (ddof = 1) của hiệu đã trung bình ba seed, s_Δ = độ lệch chuẩn (ddof = 1) của ba giá trị D_s,sparse − D_s,dense. Đúng nếu Δ > 2·SE_Δ; Sai nếu Δ < −2·SE_Δ; còn lại Không phân biệt | α theo nhóm (mục 2.1): sparse trung bình 0.230, dense 0.666, nên với người dùng sparse điểm CF dùng phần lớn (khoảng 77%) prototype quần thể — sở thích của quần thể, gần với độ phổ biến, vốn mạnh nhất ở người dùng sparse (ItemPop validation 0.3009 so với 0.2173; danh sách cũ 0.2879 so với 0.2118, E10); người dùng dense giữ phần lớn vector riêng. **Bằng chứng duy nhất đo được đi ngược chiều:** ở các run đã trích dẫn (E9), Adaptive − Personalized là −0.0371 trên sparse và −0.0020 trên dense (Δ = −0.0351), nhưng các mô hình đó chưa học (E5); rủi ro cao. Nếu F10 Sai, cơ chế mà luận văn dựa vào cho người dùng sparse không cho thấy cả một hiệu ứng tương đối, ngay ở nơi nó phải mạnh nhất | `COMPARISONS.csv`, dòng H1 `personalized` sparse và dòng mô tả `personalized` dense; `ANALYSIS.json` (Δ, SE_Δ) |

## 10. Chẩn đoán ngoài các ô (mô tả; không bao giờ là đại lượng quyết định)

- **Đường học.** Với mỗi cấu hình và seed, ở vòng 5, 10, …, 100: NDCG@10 và HR@10 validation trung bình trên các client của vòng
  (`in_loop`), cạnh NDCG@10 và HR@10 validation của **ItemPop trên đúng các client đó** (điểm phổ biến của mẫu vòng, thiết kế Giai
  đoạn 5), và loss huấn luyện mỗi vòng. Với một seed, mẫu client của mọi cấu hình giống nhau, nên cột ItemPop giống nhau giữa các
  cấu hình. Cột test trong vòng lặp không được chép, không được vẽ.
- **Số validation của cùng các lần chạy:** bảng như bảng chính, cho F4 và mô tả (mục 7.10).
- **Theo seed:** mọi ô của bảng chính ở từng seed.
- **`adaptive_sum` − `adaptive_module`:** mục 7.6.
- Không phân tích nào khác (ví dụ α theo người dùng, phân rã điểm CF / mạng riêng, trạng thái chung theo vòng) nếu không có
  một đăng ký riêng; mọi chẩn đoán thêm cần tác giả (và GVHD nếu vào luận văn) duyệt.

## 11. Đầu ra

Mọi đường dẫn dưới `results/federated_v2/final_runs/`. Cột "commit" cho biết **khi nào**: "mỗi mục" (ngay sau mục, không chứa số
test) hoặc "cuối" (một lần, sau khi cả 15 mục được phân loại, mục 7.11).

| Tệp | Nội dung | Ở đâu |
|---|---|---|
| `README.md`, `RESULT.md` | bản này; mẫu kết quả | commit |
| `PLAN.json` | (P1) `registration_commit` (`REG`), `selected_file`, `selected_sha256`, `selected_commit`, `tuning_registered_commit` (`5a91cac…`), `itempop_valid`, `runs`: 15 mục {`index`, `configuration`, `method`, `seed`, `item_aggregation`, `settings`, `hparams`, `flags` {`edge`, `axes`, `above_itempop`}, `flower_run_config`, `lean_command`, `results_dir`, `tuning_wall_clock_seconds`, `expected_minutes`, `timeout_seconds`}, `extension_sides`, `selection_on_edge` | commit (trước mục 1) |
| `QUEUE.json` | (P3) đầu ra bước 0 của wrapper: máy, phiên bản thư viện, số lõi, bộ nhớ, dung lượng trống, `REG`, `REG_RUN`, kết quả K0/K3/K4, thời gian dự kiến; cập nhật ở mỗi lần khởi động | commit (mỗi lần khởi động) |
| `GATE_WORKSTATION/{default,adaptive_sum,rowwise,final_keys}/GATE.json` và `…/{lean,flower}/…/results.json` | bốn cổng tương đương trên máy trạm (K4); chỉ số validation; `per_user.csv` của cổng chỉ ở máy trạm | commit (bước 0) |
| `runs/<c>/seed<S>/RUN.json` | (P3) `configuration`, `seed`, `index`, `reg_run`, `attempts` [{`path` (flower/lean), `start`, `end`, `exit_code`, `timed_out`, `process_group_killed`, `results_status`, `run_dir`, `private_dir`, `free_gb_before`, `free_gb_after`}], `classification` (a–f), `lean_substituted`, `crosscheck_identical`, `private_state` {`action`, `archive_path`, `manifest_sha256`, `files`, `bytes`}, `host`; **không chứa số test** | commit (mỗi mục) |
| `runs/<c>/seed<S>/CROSSCHECK.json` | (P4) đầu ra của `compare` + sha256 của hai `per_user.csv` + đường dẫn hai thư mục; **không chứa số test** | commit (mỗi mục) |
| `runs/<c>/seed<S>/flower/<method>/<run_id>/results.json`, `per_user.csv`, `per_user.csv.meta.json` | lần chạy Flower: `results.json` schema 2 (như tinh chỉnh mục 11, thêm `environment.flwr_version`, `ray_version`, `transport`); `per_user.csv` 8 cột (K7) | commit (cuối) |
| `runs/<c>/seed<S>/lean/results.json`, `per_user.csv`, `per_user.csv.meta.json` | lần chạy lean đối chiếu; **luôn** commit cả `per_user.csv` | commit (cuối) |
| `runs/<c>/seed<S>/flower/<method>/<run_id>/global_state_round_XXX.pt`, `server_state_round_XXX.npz` | trạng thái chung mỗi vòng (mục 12) | máy trạm, rồi lưu trữ (git bỏ qua `*.pt`; wrapper không bao giờ thêm `*.npz`) |
| `runs/<c>/seed<S>/{flower,lean,wrapper}.log` | nhật ký (ghi nối tiếp; có số test của runner lean) | máy trạm, không đọc trước khi phân loại xong |
| `runs/RUNS_SHA256.txt` | sha256 của mọi tệp kết quả dưới `runs/` | commit (cuối) |
| `analysis/MAIN_TABLE.csv` | (P5) cột `configuration, method, target, group, metric, n_users, valid_seeds, value_seed42, value_seed43, value_seed44, mean_over_seeds, sd_over_seeds, label`; `target` ∈ {test, valid}, `group` ∈ {all, sparse, medium, dense}, `metric` ∈ {ndcg10, hr10, mrr}; dòng ItemPop có `configuration = itempop` (ba giá trị bằng nhau, độ lệch chuẩn 0); `label` = "lean (hạ tầng)" hoặc rỗng | commit |
| `analysis/COMPARISONS.csv` | (P5) cột `family, comparison, a, b, group, n, binding, sided, mean_diff_ndcg, se_user, s_d, ci95_bind_low, ci95_bind_high, ci95_boot_ndcg_low, ci95_boot_ndcg_high, mean_diff_hr, ci95_boot_hr_low, ci95_boot_hr_high, mean_diff_mrr, ci95_boot_mrr_low, ci95_boot_mrr_high, n_nonzero, w_plus, w_minus, rank_biserial_r, p_greater, p_less, p_two_sided, p_pratt_greater, holm_family_size, holm_greater, holm_less, holm_two_sided, d_seed42, d_seed43, d_seed44, t_over_seeds, p_t_over_seeds, failed_conditions, within_margin, verdict`; `family` ∈ {H1, H2, H2_group, placement, placement_group, floor_all, floor_sparse, floor_group, descriptive} | commit |
| `analysis/PER_USER_MEAN.csv.gz` | (P5) `user_idx, user_group`, ItemPop (`itempop_test_rank`, `itempop_test_ndcg10`, `itempop_test_hr10`, `itempop_valid_rank`, …) và với mỗi cấu hình s(m, u) cho NDCG@10, HR@10, MRR trên test và validation | commit |
| `analysis/LEARNING_CURVES.csv` | (P5) `configuration, seed, round, train_loss, n, valid_ndcg10, valid_hr10, itempop_valid_ndcg10, itempop_valid_hr10` (100 dòng mỗi lần chạy; cột trong vòng lặp trống ở vòng không chấm) | commit |
| `analysis/ANALYSIS.json` | (P5) `tool_sha256`, `tool_commit`, `gate_stats_sha256`, thời điểm chạy, phiên bản scipy / numpy, sha256 của mọi tệp đầu vào, ItemPop (test và validation, toàn bộ và theo nhóm), phân loại 15 mục, phán định (H1 từng so sánh và toàn thể, H2, "Nơi đặt", sàn), đại lượng của F1–F10 (kể cả Δ và SE_Δ của F10) | commit |

## 12. Chi phí

**Thời gian (ước lượng; con số thật thay chỗ trống khi bảng tinh chỉnh về).** Với mỗi cấu hình: thời gian dự kiến của một lần
chạy Flower = ⟨`TUNING_TABLE.csv`: `wall_clock_seconds` của dòng điểm chọn⟩ × 883 / 505 (= × 1.749). Tỷ lệ 1.749 chỉ đo cho
Personalized, K = 1, trên laptop (E8), nơi máy chủ là nút cổ chai; ở K lớn, huấn luyện chiếm ưu thế và 8 tiến trình client chạy
song song, nên Flower có thể nhanh hơn ước lượng (thậm chí nhanh hơn lean). Lần chạy lean đối chiếu chạy song song và kéo dài
khoảng `wall_clock_seconds` của tinh chỉnh (cùng máy). Theo tốc độ laptop (tinh chỉnh mục 12, phút mỗi lần chạy lean ở K = 1 /
4 / 16: Personalized 8.4 / 17.6 / 54.5, Baseline 18 / 43.5 / 145.5, PFedRec 15 / 33.9 / 109.4, Adaptive 50 / 88.8 / 244.0):

| Trường hợp | lean, phút mỗi seed (5 cấu hình) | Flower ước lượng, phút mỗi seed | 15 lần chạy Flower nối tiếp | giờ CPU của 15 lần chạy lean |
|---|---|---|---|---|
| mọi cấu hình chọn K = 1 | 141.4 | 247.3 | ≈ 12.4 giờ | ≈ 7.1 |
| mọi cấu hình chọn K = 16 | 797.4 | 1394.6 | ≈ 69.7 giờ | ≈ 39.9 |

Cộng bốn cổng tương đương (ngắn: theo sổ ghi Flower, Personalized 3 vòng × 120 client mất 70 s kể cả khởi động trên laptop) và
phân tích trên laptop (phút). **GPU: 0** (ứng dụng khai báo `num-gpus = 0`).

**Bộ nhớ.** Lean Adaptive giữ trạng thái riêng của mọi người dùng trong bộ nhớ: khoảng 6.8 GiB ở vòng 100 (tinh chỉnh mục 12).
Flower: 8 tiến trình client, khoảng 0.6 GB mỗi tiến trình khi rảnh (sổ ghi Flower), trạng thái riêng trên đĩa.

**Đĩa (đo bằng `torch.save` vào bộ nhớ đệm của trạng thái ban đầu, seed 42).**

| Cấu hình | trạng thái chung một vòng | × 100 vòng (`save-states="all"`) | trạng thái riêng một người dùng | × 6040 người dùng |
|---|---|---|---|---|
| `baseline` | 2 536 409 B | 253.6 MB | 1 261 B (từ điển rỗng) | 7.6 MB |
| `personalized` | 965 601 B | 96.6 MB | 2 021 B | 12.2 MB |
| `pfedrec` | 476 197 B | 47.6 MB | 1 769 B | 10.7 MB |
| `adaptive_sum`, `adaptive_module` (mỗi) | 965 601 B (+ prototype) | 96.6 MB | 794 815 B | **4.80 GB** |

Trạng thái riêng của một người dùng Adaptive là **cùng một trạng thái đo theo hai cách**: 790 804 B là số byte của các tensor
(197 701 tham số × 4 byte; 4.78 GB cho 6040 người dùng; tinh chỉnh mục 2.3), 794 815 B là kích thước tệp `torch.save` (thêm phần
mô tả của tệp; 4.80 GB). Mỗi seed: trạng thái chung ≈ 591 MB, trạng thái riêng ≈ 9.63 GB; ba seed: ≈ 1.77 GB và ≈ 28.9 GB nếu giữ
hết. Trong lúc chạy, trên NVMe chỉ cần chỗ cho mục đang chạy (Adaptive ≈ 4.9 GB) nếu bước lưu trữ (mục 14.5 bước 8) được làm sau
mỗi mục. Tệp commit: ≈ 2.0 MB mỗi mục (Flower và lean `results.json` + `per_user.csv`, JSON nhỏ), ≈ 30 MB cho 15 mục, cộng
`analysis/` (≈ 1 MB); kích thước `per_user.csv` 8 cột lấy từ tệp B2 (264 521 B), `results.json` từ B2 (723 337 B) — ước lượng.

## 13. Quyết định của người thực hiện (minh bạch)

### 13.1. Khác với văn bản của thiết kế, bản giao việc, hay các tệp khác

| # | Văn bản | Ở đây | Hệ quả |
|---|---|---|---|
| Q1 | Thiết kế Giai đoạn 4: "Twelve runs: Baseline, Personalized, PFedRec, Adaptive … seeds 42, 43, 44" | 15 lần chạy (5 cấu hình × 3 seed), theo phương án (c) và tinh chỉnh mục 1 | H1 chỉ trên `adaptive_sum`; `adaptive_module` là dòng mô tả |
| Q2 | Thiết kế mục 12.3: "the cross-check run with the lean runner on the laptop"; thiết kế Giai đoạn 2 (điều kiện bàn giao): "a lean cross-check of every final run (byte-identical per-user table on the workstation)" | đối chiếu trên **máy trạm**, cùng máy với lần chạy Flower | trùng từng byte chỉ kiểm được trên cùng máy và cùng bộ thư viện; laptop không tạo ra số nào của các lần chạy cuối |
| Q3 | Thiết kế mục 9: cửa sổ GPU, dự phòng lean chỉ cho seed 43, 44, "seed 42 is always Flower"; Giai đoạn 4 "Flower, workstation" | ứng dụng chỉ dùng CPU, cửa sổ GPU không ràng buộc; cả 15 lần chạy là Flower; sau 3 lần hủy do hạ tầng, lean thay thế ở **mọi** seed (quyết định 6) | không có kết quả "thiếu seed vì hạ tầng" |
| Q4 | Thiết kế mục 8, Giai đoạn 1, mục 5: "in-loop validation and test metrics of the sampled clients" | máy chủ chấm cả hai danh sách trong vòng lặp, nhưng cột test trong vòng lặp không được báo cáo, không được dùng, không được hiển thị | không có "vòng tốt nhất" nào có thể được đọc ra |
| Q5 | Thiết kế mục 10: "Sanity floor: every method is above ItemPop" | hai họ (toàn bộ, sparse), hai phía, Holm trên năm, cùng ba điều kiện | một cấu hình thấp hơn hoặc không kết luận được so với ItemPop được báo cáo đúng như vậy |
| Q6 | Thiết kế mục 10: "the registration states the test and the threshold" | ba điều kiện (p sau Holm, khoảng gồm biến thiên giữa seed, dấu ở ba seed); **không** ngưỡng hiệu tối thiểu; biên diễn đạt 0.01 | quyết định 1, 2 |
| Q7 | Bản giao việc: "Launch wrapper for one final run" | **một** wrapper hàng đợi chạy 15 mục theo thứ tự, mỗi mục cùng một thủ tục; khởi động lại được | `scripts/remote/start_run.sh` không truyền tham số cho wrapper (`start_run.sh <wrapper.sh> [tmux-name]`) |
| Q8 | `federated-v2/claude.md`: "a selected configuration never diverges, so the final runs are not affected" | không giả định: chọn ở seed 7 không bảo đảm hội tụ ở seed 42–44; phân loại (b) dựa vào lần chạy lean (mục 3) | trên Flower một phân kỳ trông như một lần hủy; lean phân biệt hai trường hợp |
| Q9 | Tinh chỉnh mục 9: "Nếu D1, D3 hoặc D7 Sai: lập luận … phải được viết lại trước khi đăng ký các lần chạy cuối" | đăng ký **trước** bảng tinh chỉnh; nếu D1, D3 hoặc D7 Sai, một dòng ở mục 15 ghi lại; F1, F3 và các quy tắc không đổi | F1, F3 có thể Sai vì chính lý do đó; điều này được biết trước |
| Q10 | Thiết kế mục 8, Giai đoạn 1, mục 5: "the global state of every round on the workstation" | `save-states="all"` cho Flower (≈ 1.77 GB cho 15 lần chạy); lean `none` | trạng thái chung theo vòng có sẵn cho phân tích sau (thiết kế mục 3), không dùng ở đây |
| Q11 | `CLAUDE.md`: "Log per-round metrics to CSV + console + W&B" | console và W&B trực tiếp (chỉ validation); CSV theo vòng (`LEARNING_CURVES.csv`) dựng sau từ `results.json` | cùng nội dung validation; số test theo vòng không đi ra ngoài `results.json` |
| Q12 | `CLAUDE.md`: "Also report `hit_rate@10`, `mrr`" (không định nghĩa MRR) | MRR = trung bình 1 / hạng trên 100 ứng viên, không ngưỡng cắt | không so được trực tiếp với một MRR có ngưỡng cắt |
| Q13 | Thiết kế Giai đoạn 4: "all four methods at seed 42 first" | trong một seed, thứ tự của `GRID.json`: baseline, personalized, pfedrec, adaptive_sum, adaptive_module | — |
| Q14 | Thiết kế mục 6: ItemPop test "to be re-produced with the results package before it is cited" | K14: tái lập bằng công cụ phân tích, phải khớp 0.2397 / 0.4444 | số theo nhóm của ItemPop trên test v2 lần đầu được tính bởi công cụ, sau 15 lần chạy |
| Q15 | Bản giao việc: "number of never-sampled users per seed reported (they are scored with their initial private state)" | đã tính: 0 ở cả ba seed; K9 kiểm `never_sampled_users = []` | tính chất được khai báo nhưng không ảnh hưởng ba seed này |
| Q16 | Bản giao việc: H2 "same three conditions, a family of its own" | phán định ràng buộc là một so sánh (họ một phần tử, p thô); theo nhóm Holm trên ba, báo cáo | — |
| Q17 | Phần ghi W&B (`b9af239`) hiển thị số test trong vòng lặp và trong thông báo | thay đổi "chỉ validation" (commit `acb2ca5`): W&B, thông báo, console không hiển thị số test, luôn luôn (không có công tắc); runner lean vẫn in số test (thuộc `CODE_PATHS`, không sửa) → đầu ra vào tệp nhật ký | quyết định 7; P2 |
| Q18 | `scripts/remote/finish_run.sh` chỉ biết bố cục `results/federated/<module>/<run_id>/` | bước commit và lưu trữ của v2 nằm trong wrapper (P3, P6) | — |
| Q19 | Wrapper tinh chỉnh (dòng 166): đẩy kết quả lên nhánh; nếu nhánh đã đi tiếp, lần đẩy thất bại | bản đăng ký được đẩy lên nhánh riêng `registration/v2-final-runs` (quyết định 9 của tác giả; v1.0 đã đẩy), không lên `feat/clean-retraining-campaign` trước khi kết quả tinh chỉnh được đẩy; tích hợp bằng merge | lần đẩy của wrapper tinh chỉnh không bị chặn; nhánh riêng cho một dấu thời gian độc lập với máy của tác giả |
| Q20 | Luận văn (cây làm việc) H2: "Keeping the user vector private beats averaging it under matched BPR hyper-parameters" | mỗi cấu hình ở siêu tham số riêng do tinh chỉnh chọn; Personalized và Baseline có thể có K, lr, quy tắc gộp khác nhau | H2 ở đây không phải "matched hyper-parameters"; nếu kết quả vào luận văn, câu của H2 trong luận văn phải được viết lại (việc của tác giả) |
| Q21 | Tinh chỉnh mục 2.3: "Một kết quả H1 âm sẽ được phát biểu là 'ở kiến trúc đã trích dẫn, K ≤ 16'" | câu H1 dùng "ở cấu hình chọn trên mục validation (seed 7) từ lưới đã đăng ký, trên MovieLens 1M" (F-04) | phạm vi của câu hẹp đúng bằng phạm vi của phép thử |
| Q22 | Phản biện F-17 ("re-run all fifteen") và P-F04 ("re-run exactly the items whose Flower source hash changed") cho nhánh sửa ngoài `CODE_PATHS` | chạy lại cả 15 mục | mọi bản sửa trong `federated-v2/` đổi `source_sha256` của mọi lần chạy Flower, nên hai phán quyết trùng nhau trong trường hợp đó; với bản sửa chỉ ở wrapper hay công cụ, chạy lại cả 15 là lựa chọn thận trọng hơn |
| Q23 | Phản biện P-F01: K0 phủ "mọi commit thay đổi mục 6–7" | K0 phủ mọi commit thay đổi mục 5–9 (thêm chấm điểm, kiểm tra tin cậy, dự đoán) | rộng hơn phán quyết; không hẹp hơn ở điểm nào |

### 13.2. Câu hỏi mở cho tác giả (không câu nào đổi quy tắc quyết định; trả lời trước lần chạy đầu tiên, ghi vào mục 15)

1. **Trạng thái riêng và trạng thái chung theo vòng** sau kiểm toán: lưu trữ sang HDD (mặc định của mục 14.5; ≈ 31 GB tổng, ổ HDD có
   đủ chỗ không?) hay xóa?
2. **Head của PFedRec so với code chính thức:** code chính thức (`IJCAI-23-PFedRec/`, chưa có trên laptop) khởi tạo head của mỗi
   người dùng từ một bản sao chung hay ngẫu nhiên riêng? Kiểm trên máy trạm trước khi viết phần luận văn liên quan (tinh chỉnh mục
   2.6) — không ảnh hưởng các lần chạy.
3. **Thời gian chờ** mỗi lần chạy max(24 giờ, 3 × dự kiến) và tổng 12–70 giờ (ước lượng theo laptop) có chấp nhận được trên máy trạm
   dùng chung không?

Đã đóng ngày 15/12/2026 bằng quyết định của tác giả: báo GVHD trước mục 1 (không báo; quyết định 8) và đẩy bản đăng ký lên một nhánh
riêng trên remote (có; quyết định 9).

### 13.3. Quyết định ràng buộc (từ v1.1; một thay đổi sau khi `SELECTED.json` có trên remote là sai lệch, mục 7.12)

"Tác giả" = quyết định của tác giả ngày 15/12/2026, trước khi có bất kỳ kết quả tinh chỉnh nào (E11). "Người điều phối" = mặc định
của danh sách sửa (`03_fix_list.md`), giữ nguyên là quyết định của người điều phối.

| # | Điểm | Quyết định ràng buộc | Ai quyết | Phương án đã cân nhắc |
|---|---|---|---|---|
| 1 | Khoảng của điều kiện (ii); điều kiện (iii) | d̄ ± 1.96·√(SE_ng² + s_D²/3), SE_ng = sd/√n; khoảng bootstrap theo người dùng vẫn được tính, chỉ để mô tả; điều kiện (iii) giữ | **tác giả xác nhận** | khoảng bootstrap theo người dùng (v1.0); bỏ (iii) |
| 2 | Ngưỡng hiệu tối thiểu | không có cho phán định; biên diễn đạt m = 0.01 NDCG@10 (mục 7.8) | **tác giả xác nhận** | một ngưỡng cho phán định (ví dụ d̄ > 0.005) |
| 3 | H1 trên người dùng sparse | nằm trong họ sáu so sánh của H1 | người điều phối | một giả thuyết riêng với họ riêng |
| 4 | Mức và số phía | một phía 0.05 mỗi chiều, hai họ Holm (H1⁺, H1⁻); mức theo người dùng ở mục 6 | người điều phối | hai phía 0.05 (0.025 mỗi chiều) |
| 5 | Đối thủ phân kỳ | so sánh "không hợp lệ", không bao giờ là Adaptive thắng | người điều phối | tính là Adaptive thắng |
| 6 | Ba lần hủy do hạ tầng | lần chạy lean của mục thay thế, ở mọi seed, có nhãn | người điều phối | không thay thế (seed thiếu) |
| 7 | Số test trước khi phân loại xong | không kênh tự động nào hiển thị (W&B, thông báo, console chỉ validation, `acb2ca5`; commit theo mục không chứa số test) | người điều phối | hiển thị |
| 8 | GVHD | cô **không** được báo trước các lần chạy; mọi phán định, kể cả âm, được báo cho cô dù kết quả thế nào; dừng sau mục 1 → báo cáo đủ mọi mục đã chạy. Không có điều kiện tiên quyết "báo GVHD trước mục 1" | **tác giả chọn** | báo cô trước mục 1 |
| 9 | Bằng chứng thứ tự | bản đăng ký được đẩy lên nhánh riêng `origin/registration/v2-final-runs` (v1.0 `69e2e87` đã đẩy; v1.1 đẩy ngay khi commit) — **tác giả chọn**; K0 kiểm tổ tiên và nhánh remote; tích hợp bằng merge, không bao giờ rebase — người điều phối | tác giả + người điều phối | chỉ commit cục bộ |

## 14. Kế hoạch chạy

### 14.1. Điều kiện tiên quyết (chưa có trừ khi ghi khác; README chạy được như đã viết khi tất cả xong)

| # | Điều kiện | Kiểm bằng (kiểm thử phải qua) | Trạng thái |
|---|---|---|---|
| P0 | README qua vòng phản biện; phát hiện sửa tại chỗ, một dòng ở mục 15; v1.1 được commit và đẩy lên `origin/registration/v2-final-runs` trước khi bảng tinh chỉnh được thấy (K0) | dòng nhật ký; K0 | phản biện của v1.0 xong (phiên bản này); v1.0 đã đẩy; commit và đẩy v1.1 chưa làm |
| P1 | `scripts/thesis/v2_final.py plan --selected results/federated_v2/tuning_seed7/runs/SELECTED.json --table results/federated_v2/tuning_seed7/runs/TUNING_TABLE.csv --registration <REG> --out results/federated_v2/final_runs/PLAN.json` | kiểm thử trên `SELECTED.json` tổng hợp: 15 mục đúng thứ tự mục 4; `parse_overrides(hparams.split()) == settings` với mọi mục; `item_aggregation`, cờ, `wall_clock_seconds` chép đúng; chạy hai lần cho tệp trùng từng byte; từ chối một `SELECTED.json` thiếu cấu hình, có cấu hình lạ, hoặc chưa được commit trong HEAD; từ chối khi `S_ADD` là tổ tiên của `REG` (K0); lệnh Flower (kèm `wandb-entity="vinh-federated-learning"`) và lean dựng ra khớp mục 3 (so chuỗi) | chưa có |
| P2 | Phần ghi W&B, thông báo cuối và console của `federated-v2` chỉ hiển thị điểm validation, luôn luôn | kiểm thử của ứng dụng: bảng theo người dùng giống hệt khi bật và tắt ghi; không số test nào trong dữ liệu gửi W&B, thông báo hay dòng console khi `targets="both"`; một lỗi W&B sau khi mở không làm mất lần chạy | **xong:** phần ghi W&B commit `b9af239`; thay đổi "chỉ validation" commit `acb2ca5` (52 kiểm thử của ứng dụng qua, theo người điều phối; tôi không chạy lại) |
| P3 | Wrapper `.bug-investigation/run_v2_final_runs.sh` (mục 14.5) | chạy thử trên bundle tổng hợp (`unpinned=true`, 2 vòng, 2 mục): Flower + lean + đối chiếu + danh sách tệp commit; `flwr` giả trả mã 0 mà không có `results.json` → mục bị phân loại hủy, không phải thành công; lean `invalid_nonfinite` + Flower bị hủy → (b), không chạy lại; Flower bị hủy + lean `ok` → chạy lại với `run_id` mới, sau 3 lần → thay bằng lean có nhãn, ở bất kỳ seed nào; cả hai bị hủy → (f); hết thời gian → nhóm tiến trình bị giết, không còn tiến trình mồ côi; từ chối khởi động khi `PLAN.json` chưa commit, khi `BOUND_PATHS` khác `REG_RUN` hoặc có thay đổi chưa commit, khi K0, K3 hoặc một cổng hỏng; chạy bốn cổng ở bước 0 và commit chúng; bỏ qua **chỉ** mục đã phân loại (a), (b) hoặc thay bằng lean; trước khi 15 mục được phân loại chỉ commit `RUN.json`, `CROSSCHECK.json`, `QUEUE.json` và tệp cổng, sau đó commit các tệp chứa số test trong một commit; terminal không bao giờ in một số test (kiểm bằng cách tìm `test_ndcg10` / `test_hr10` trong đầu ra terminal của lần chạy thử); ghi dung lượng trống và thư mục trạng thái riêng vào `RUN.json`; từ chối một mục Adaptive khi còn < 10 GB | chưa có |
| P4 | `v2_final.py crosscheck --flower <dir> --lean <dir> --out <R>/CROSSCHECK.json` (dùng `v2_equivalence_gate.compare`) | hai thư mục giống nhau → `identical = true`; đổi một byte trong `per_user.csv` → false; `hparams` khác → false; ghi sha256 của hai `per_user.csv`; tệp ra không chứa khóa hay giá trị điểm test nào | chưa có |
| P5 | `v2_final.py analyse --plan results/federated_v2/final_runs/PLAN.json --runs results/federated_v2/final_runs/runs --out results/federated_v2/final_runs/analysis` | trên bảng theo người dùng tổng hợp: **từ chối chạy** khi chưa đủ 15 mục được phân loại hoặc các tệp chứa số test chưa được commit (K17); từ chối bảng của bundle khác, của cấu hình khác PLAN, bảng thiếu người dùng hay trùng người dùng; seed phân kỳ → "không hợp lệ" theo mục 7.7; seed thay bằng lean → dùng, có nhãn; A = X + 0.05 mọi người dùng, ba seed như nhau → "được ủng hộ"; A = X − 0.05 → "bị bác bỏ"; A = X → "không kết luận" với `failed_conditions` đúng; một seed ngược dấu → "không kết luận", điều kiện (iii); hiệu lớn nhưng ba seed tản mát (s_D lớn) → khoảng ràng buộc chứa 0, điều kiện (ii); khoảng ràng buộc khớp công thức mục 6 (so với tính tay); kích thước họ Holm 6 / 1 / 3 / 2 / 5 / 5, `None` và so sánh không hợp lệ → 1.0; MRR = trung bình 1 / hạng; độ lệch chuẩn ddof = 1; F10 dùng SE_Δ của mục 9; các hàm thống kê được nhập từ `gate_stats.py` (kiểm bằng monkeypatch); ItemPop tái lập được so với 0.2397 / 0.4444 (K14); cột ItemPop của đường học = trung bình ItemPop trên đúng các client của vòng | chưa có |
| P6 | Bước lưu trữ trạng thái riêng và trạng thái chung (trong wrapper) | trên thư mục tổng hợp: chép sang đích, kiểm manifest sha256 từng tệp, chỉ sau đó thay bản gốc bằng liên kết; một tệp sai → không xóa gì, in `[CHECK]` | chưa có |
| P7 | Cổng tương đương có tùy chọn `--flower-config '<khóa=giá trị …>'` (nối vào `--run-config` của lần chạy Flower, không đổi lần chạy lean) và cổng thứ tư (mục 14.3) | kiểm thử của cổng: khóa được truyền tới lần chạy Flower (đọc lại từ `config` của `results.json`); một khóa đặt `targets="both"` bị từ chối (cổng chỉ validation); bốn `GATE.json` có `passed = true` trên máy trạm | công cụ có sẵn, tùy chọn chưa có; chưa chạy trên máy trạm |
| P8 | Tinh chỉnh xong (K1); `PLAN.json` được dựng (P1) và commit | K1, K2 | chưa |

### 14.2. Tiền kiểm trên laptop tại `REG_RUN`

```bash
REPO=$(git rev-parse --show-toplevel)
for m in federated-baseline-cf federated-personalized-cf federated-pfedrec federated-adaptive-personalized-cf; do
  (cd "$REPO/$m" && FEDREC_SKIP_SLOW=1 PYTHONPATH="$REPO/scripts/foundation:$REPO/$m" \
     python -m pytest tests/test_v2_method.py -q -p no:cacheprovider) || echo "FAIL: $m"
done
(cd "$REPO/scripts/foundation" && python -m pytest tests/test_v2_server.py tests/test_v2_tuning.py -q -p no:cacheprovider) || echo "FAIL: runner"
(cd "$REPO/federated-v2" && PYTHONPATH="$REPO/scripts/foundation:$REPO/federated-v2" python -m pytest tests -q -p no:cacheprovider) || echo "FAIL: federated-v2"
# kiểm thử của v2_final.py (P1, P4, P5) và của cổng (P7) — đường dẫn do người xây công cụ ghi vào mục 15
git diff --quiet 5a91cac REG_RUN -- scripts/foundation/fedrec_foundation federated-baseline-cf/federated_baseline_cf \
  federated-personalized-cf/federated_personalized_cf federated-pfedrec/federated_pfedrec \
  federated-adaptive-personalized-cf/federated_adaptive_personalized_cf data/derived_v2 && echo "K3 ok"
git merge-base --is-ancestor S_ADD REG && echo "K0 FAIL" || echo "K0 ok (S_ADD không là tổ tiên của REG)"
python scripts/thesis/v2_final.py plan --selected results/federated_v2/tuning_seed7/runs/SELECTED.json \
  --table results/federated_v2/tuning_seed7/runs/TUNING_TABLE.csv --registration REG --out /tmp/PLAN.check.json \
  && cmp /tmp/PLAN.check.json results/federated_v2/final_runs/PLAN.json && echo "K2 ok"
```

Số kiểm thử qua được ghi vào `RESULT.md` (bảng 0).

### 14.3. Bốn cổng tương đương (chạy bởi wrapper ở bước 0, trên máy trạm, trước mục 1; K4)

```bash
G=results/federated_v2/final_runs/GATE_WORKSTATION
python scripts/thesis/v2_equivalence_gate.py --out $G/default
python scripts/thesis/v2_equivalence_gate.py --out $G/adaptive_sum --methods adaptive --set fusion_init=sum
python scripts/thesis/v2_equivalence_gate.py --out $G/rowwise --item-aggregation rowwise --set local_epochs=2 --set lr=0.05
python scripts/thesis/v2_equivalence_gate.py --out $G/final_keys \
  --flower-config 'save-states="all" wandb-enabled=true wandb-project="federated-cf-protocol-v2" wandb-entity="vinh-federated-learning"'
```

(mặc định: seed 38, 3 vòng, 2% client, `min_repeats` 5; chỉ validation. Cổng thứ hai phủ biến thể chính, cổng thứ ba dùng thiết lập
của cổng `rowwise` đã qua trên laptop (gộp theo hàng, K = 2, lr 0.05), nay ở seed mặc định 38, cổng thứ tư dùng các khóa của các
lần chạy cuối (lưu trạng thái mỗi vòng, W&B bật) trên lần chạy Flower. `--flower-config` là P7. Một cổng đã commit được dùng lại
ở lần khởi động sau nếu cùng máy và commit của nó không khác `REG_RUN` ở `BOUND_PATHS`.)

### 14.4. Khởi động

`scripts/remote/start_run.sh .bug-investigation/run_v2_final_runs.sh v2final` (quy trình `/train-remote`; `MIN_FREE_GB` mặc định
40 của `start_run.sh` giữ nguyên). Một wrapper chạy cả hàng đợi; khởi động lại cùng lệnh sẽ tiếp tục từ mục chưa xong. Laptop
không đẩy lên nhánh này trong suốt hàng đợi.

### 14.5. Các bước của wrapper (yêu cầu cho P3; `F=results/federated_v2/final_runs`)

0. **Tiền kiểm (mỗi lần khởi động):** có `PLAN.json`, `README.md`; `REG_RUN` = `git log -1 --format=%H -- BOUND_PATHS` (chưa commit
   → dừng). Dừng nếu `git diff REG_RUN HEAD` khác rỗng trên `BOUND_PATHS`, hoặc có thay đổi chưa commit ở đó. Dừng nếu K3 sai
   (`git diff --quiet 5a91cac REG_RUN -- CODE_PATHS`) hoặc K0 sai (`git merge-base --is-ancestor S_ADD REG` đúng, hoặc
   `git merge-base --is-ancestor REG REG_RUN` sai; `REG` đọc từ `PLAN.json`). Bundle ghim nạp được; `flwr`, `ray`, `torch`, `numpy`,
   `pandas`, `wandb` nhập được và W&B đã đăng nhập. Chạy bốn cổng (mục 14.3) nếu chưa có cổng hợp lệ cho máy và mã này; một cổng
   hỏng → dừng. Ghi `QUEUE.json` (máy, phiên bản, số lõi, bộ nhớ, dung lượng trống, `REG`, `REG_RUN`, kết quả K0/K3/K4, tổng
   `expected_minutes` của các mục chưa xong); commit `QUEUE.json` và tệp cổng. Khóa `flock` trên `$F/runs/.lock`.
1. Với mỗi mục theo thứ tự của `PLAN.json`: bỏ qua **chỉ** khi `RUN.json` đã commit có phân loại (a), (b) hoặc thay bằng lean; một
   mục dừng ở (d)/(e)/(f) được làm lại sau khi nguyên nhân được ghi ở mục 15 (mục 7.7).
2. Ghi dung lượng trống của hệ tệp chứa trạng thái riêng; dừng nếu dưới ngưỡng (K13).
3. Khởi động lần chạy lean ở nền (bỏ qua nếu `$R/lean/results.json` đã có), đầu ra vào `$R/lean.log`.
4. Chạy Flower dưới `timeout <T>` trong một nhóm tiến trình riêng, đầu ra vào `$R/flower.log`; hết thời gian → giết cả nhóm và chờ;
   tìm thư mục `run_id` mới duy nhất dưới `$R/flower/<m>/`; thành công **chỉ** khi `results.json` có `status == "ok"`.
5. Chờ lean; phân loại (a)–(f) (mục 3); chạy lại theo quy tắc (tối đa 3 lần thử mỗi đường); sau 3 lần Flower bị hủy với lean `ok`:
   thay bằng lean có nhãn; (d) hoặc (e)/(f) sau 3 lần → in `[CHECK]`, ghi `RUN.json`, commit, dừng hàng đợi. Terminal chỉ in mục,
   lần thử, trạng thái và phân loại.
6. `v2_final.py crosscheck` → `$R/CROSSCHECK.json`.
7. Ghi `$R/RUN.json` (kèm `REG_RUN` của lần khởi động); commit **chỉ** `RUN.json` và `CROSSCHECK.json` với thông điệp
   `chore(results): protocol v2 final run <c> seed <S> classified`; đẩy lên nhánh.
8. Lưu trữ (mặc định; câu hỏi mở 1): chép thư mục trạng thái riêng và các `global_state_round_*.pt` / `server_state_round_*.npz` sang
   `$ARCHIVE_ROOT/federated_v2/final_runs/<c>/seed<S>/<run_id>/` (`ARCHIVE_ROOT` mặc định `/mnt/nfs-data/vinh_dataset/movie-rec`,
   như `finish_run.sh`), kiểm manifest sha256, rồi thay bản gốc bằng liên kết; ghi vào `RUN.json` (commit nhỏ thứ hai). Không bao
   giờ chép trạng thái của một lần chạy **đang** chạy sang HDD.
9. Sang mục tiếp theo. Một liên kết Flower tại một thời điểm.
10. **Sau khi cả 15 mục được phân loại:** commit trong **một** commit mọi `results.json`, `per_user.csv`, `per_user.csv.meta.json`
    của cả hai đường và `runs/RUNS_SHA256.txt`, thông điệp `chore(results): protocol v2 final runs — per-user tables (all fifteen
    items classified)`; đẩy; in `[DONE] 15/15 classified` (không số nào).

### 14.6. Sau khi chạy

1. Laptop: `git pull` (merge, không rebase).
2. Kiểm K0–K17 (mục 8) từ các tệp đã commit; chạy lại `compare` cho 15 mục từ các tệp đã commit (K12).
3. `python scripts/thesis/v2_final.py analyse --plan $F/PLAN.json --runs $F/runs --out $F/analysis` tại công cụ của `REG_RUN` của
   mục 1 (K16).
4. Điền `RESULT.md` (mọi bảng, phán định, F1–F10, câu báo cáo, dòng "ai đã thấy số test nào"); README: dòng trạng thái thành
   `ĐÃ CHẠY` và một dòng ở mục 15. Rồi chuyển sang phản biện kết quả (methodology-critic + numbers-auditor) trước khi bất kỳ số nào
   vào báo cáo cho GVHD hay luận văn; báo cáo cho GVHD theo quyết định 8 (mục 13.3).

### 14.7. Gián đoạn và chạy lại

- Hàng đợi khởi động lại được: mục đã phân loại (a), (b) hoặc thay bằng lean được bỏ qua; lần chạy Flower dở dang giữ thư mục của nó
  (nhãn `aborted` trong `RUN.json`) và trạng thái riêng dở dang được lưu trữ hoặc xóa theo câu hỏi mở 1 sau khi ghi; lần chạy lại có
  `run_id` mới. Lần chạy lean dở dang (không có `results.json`) được đổi tên `lean.aborted.<n>`.
- Mỗi lần khởi động lại được ghi một dòng trong `RESULT.md` (ngày, mục, dòng báo lỗi, lần thử) và một bản `QUEUE.json` mới. Nhật ký
  ghi nối tiếp; nhật ký chung của `start_run.sh` bị ghi đè khi khởi động lại, nên dòng báo lỗi được chép trước.
- Không có kết quả nào bị ghi đè: runner từ chối thư mục đã có `results.json`; wrapper từ chối làm lại mục đã phân loại.
- Cho đến bước 10, các tệp chứa số test chỉ có trên máy trạm; nếu chúng mất, các mục liên quan được chạy lại (tất định).

## 15. Nhật ký thay đổi

| Ngày | Phiên bản | Thay đổi | Không đổi |
|---|---|---|---|
| 2026-12-15 | 1.0 | Đăng ký trước, viết khi tinh chỉnh đang chạy và **trước khi bảng tinh chỉnh được thấy**: câu hỏi, đầu vào (số tính lại từ tệp, chỉ đọc; không số test nào của mô hình đã huấn luyện), giao thức và phân loại kết quả, 15 ô, chấm điểm, thống kê, quy tắc H1/H2/sàn, kiểm tra tin cậy K0–K16, dự đoán F1–F10, chẩn đoán, đầu ra, chi phí, quyết định Q1–Q19, câu hỏi mở 1–12, kế hoạch chạy P0–P8; mẫu `RESULT.md`. Commit `69e2e87` (15/12/2026 20:15 +07); đẩy lên `origin/registration/v2-final-runs` ngày 15/12/2026, khi `origin/feat/clean-retraining-campaign` còn ở `87c84af` (không có kết quả tinh chỉnh) | — |
| 2026-12-15 | 1.1 | Sau phản biện (`_workspace/A-v2-final-runs/02_review_findings_statistics.md` F-01…F-18, `02_review_findings_protocol.md` P-F01…P-F16, `02_numbers_audit.md`, `03_fix_list.md`), vẫn **trước khi bất kỳ kết quả tinh chỉnh nào được thấy**: `results/federated_v2/tuning_seed7/runs/` chỉ có `.gitignore` và một `.lock` rỗng (0 byte, 15/12 19:48); `origin/feat/clean-retraining-campaign` ở `87c84af`; `origin/registration/v2-final-runs` ở `69e2e87`; HEAD `acb2ca5` (thay đổi "chỉ validation" của `federated-v2`) trên `b9af239` (phần ghi W&B). **Quyết định của tác giả, 15/12/2026, trước khi có bất kỳ kết quả tinh chỉnh nào (E11), ghi là quyết định của tác giả, không phải mặc định của người điều phối:** (1) điều kiện (ii) dùng khoảng gồm phương sai giữa seed và điều kiện (iii) được giữ — **xác nhận**; (2) không ngưỡng hiệu tối thiểu cho phán định, biên diễn đạt m = 0.01 NDCG — **xác nhận**; (3) GVHD **không** được báo trước các lần chạy; thay vào đó cam kết: mọi phán định, kể cả âm, được báo cho cô dù kết quả thế nào, dừng sau mục 1 kèm báo cáo đủ mọi mục đã chạy — **chọn**; không có điều kiện tiên quyết "báo GVHD trước mục 1", câu hỏi đó đóng; (4) đẩy bản đăng ký lên nhánh riêng `registration/v2-final-runs` — **chọn**, đã làm cho v1.0, v1.1 sẽ được đẩy ngay khi commit; K0 kiểm tổ tiên và nhánh remote, merge không bao giờ rebase; câu hỏi đó đóng. Các quyết định 3, 4, 5, 6, 7 và phần "tổ tiên, merge" của 9 (mục 13.3) là của người điều phối, ràng buộc từ v1.1. **Hai điểm chặn:** câu "không phân định" nay nêu điều kiện không thỏa, kèm câu độ nhạy (F-02); mọi câu hỏi mở từng đổi quy tắc có một mặc định ràng buộc (mục 13.3), thay đổi sau bảng tinh chỉnh là sai lệch với phán định theo mặc định báo cáo trước (P-F01, mục 7.12). **Thống kê:** điều kiện (ii) dùng khoảng gồm biến thiên giữa seed, khoảng bootstrap chỉ mô tả (F-01); mức theo người dùng và đặc tính vận hành (F-01, F-11); biên diễn đạt 0.01 (F-12); "cỡ độ lớn" (F-16). **Họ mới:** "Nơi đặt" (F-09), sàn sparse (F-05); sàn có điều kiện dấu theo seed (F-13). **Câu báo cáo:** viết lại theo F-02, F-03, F-04, F-06, F-10, F-12, F-13, F-18; "không kết luận" cho một so sánh, "không phân định" chỉ cho H1. **Vai trò:** H1 cho C2, H2 và "Nơi đặt" cho C1, theo `thesis/chapters/01_introduction.tex` (F-08); sai lệch Q20, Q21. **Giao thức:** lean thay thế ở mọi seed sau ba lần hủy (P-F03); hai nhánh khi lệch, chạy lại cả 15 mục (P-F04, F-17, Q22); tinh chỉnh không đạt (P-F06); dừng giữa chừng có báo cáo đủ (F-07); GVHD (P-F02); K0 bằng tổ tiên, merge không rebase (P-F07, quyết định 9, Q23); `per_user.csv` của lean luôn commit (P-F08); K15 chỉ cho tệp kết quả (P-F09); `REG_RUN` theo `BOUND_PATHS`, ghi theo mục (P-F10); hai danh sách số cũ / số mới và câu cố định (P-F11); không số test nào trước khi phân loại xong, K17 (P-F12); cổng thứ tư và tùy chọn `--flower-config`, cổng chạy ở bước 0 (P-F13); E9, E10, ItemPop "trên danh sách v2" (P-F14); giết nhóm tiến trình, loại (f) (P-F15); W&B đã commit `b9af239`, `wandb-entity` ghim, K10 so với tinh chỉnh, E4 dẫn khóa tệp, `QUEUE.json` (P-F16). **Dự đoán:** F1 sửa câu về B2 (kiểm toán, ghi chú 4), F6 nêu rủi ro nhiễu, F8 bỏ lập luận (4) sai (F-15), F10 quy tắc ±2 SE và bằng chứng ngược chiều của E9 (F-14). **Số:** E6 không ghi số tệp cố định; hai cách đo trạng thái riêng của Adaptive; "Giai đoạn 1.5" → thiết kế mục 8, Giai đoạn 1, mục 5. **Câu hỏi mở:** còn 3, không câu nào đổi quy tắc (mục 13.2); không thêm điều kiện tiên quyết "báo GVHD trước mục 1" mà phản biện đề xuất (lựa chọn 3 của tác giả). **Sửa số:** mã đầy đủ của v1.0 là `69e2e87dd55f256f0b634a7775512024955c705f` (bản nháp ghi sai phần đuôi). Số tính lại khi viết v1.1: `git diff 5a91cac acb2ca5 -- CODE_PATHS` rỗng; E9 từ bốn `results.json`; E10 từ `itempop_per_user.csv`; xác suất của F6 (giải tích, χ² 2 bậc tự do); t₀.₉₇₅,₂ = 4.30 | mục 2.1–2.4 (trừ ghi chú), 2.2.1, 4, 5; lưới; siêu tham số (chỗ trống); hướng và ngưỡng của F1–F9; hướng của F10 |
| 2026-12-15 | 1.1 | Đã commit: v1.1 = `43bbd8a` (`43bbd8a167c58c63b3a87dfa30f9f68ae8d13d55`), đẩy lên `origin/registration/v2-final-runs` cùng ngày, khi `origin/feat/clean-retraining-campaign` vẫn ở `87c84af` (chưa có kết quả tinh chỉnh nào). Dòng này và mã commit ở đầu tệp là thay đổi duy nhất của commit kế tiếp | mục 1–14 |
