# Các lần chạy cuối của giao thức v2 — 5 cấu hình × 3 seed trên mục test, giả thuyết H1/H2 (Giai đoạn 4–5 của chiến dịch huấn luyện lại)

**Trạng thái: ĐĂNG KÝ TRƯỚC, CHƯA CHẠY.** Phiên bản 1.0, ngày 15/12/2026. Commit đăng ký: — (ghi vào mục 15 khi commit;
commit này **không được chứa** `results/federated_v2/tuning_seed7/runs/SELECTED.json`, xem K0).

**GVHD.** GVHD chưa được báo về chiến dịch huấn luyện lại. Quyết định gần nhất của cô (30/11/2026, phương án (a): giữ bản
luận văn hiện tại, không chạy lại) vẫn có hiệu lực cho đến khi cô quyết định khác. Kết quả của các lần chạy này chỉ vào luận
văn nếu cô đồng ý với chiến dịch; cho đến lúc đó mọi kết quả ở đây là tài liệu nội bộ. Khi số cũ và số mới đứng cạnh nhau,
năm khác biệt của giao thức được nêu (mục 7.8).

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
vào các lần chạy cuối); quyết định của tác giả ngày 15/12/2026, phương án (c) (thiết kế mục 8).

**Thời điểm đăng ký.** Bản này được viết khi tinh chỉnh (Giai đoạn 3) đang chạy trên máy trạm; bảng của nó chưa về và người
viết chưa thấy `TUNING_TABLE.csv` hay `SELECTED.json`. Giả thuyết, kiểm định, quy tắc quyết định, kiểm tra tin cậy và dự đoán
vì vậy không thể bị bảng tinh chỉnh định hình. Siêu tham số của các lần chạy được ghi bằng **chỗ trống mang tên trường nguồn**
trong `SELECTED.json` và được chép máy móc (mục 2.3); không có lựa chọn nào khác. Kết quả chỉ được điền vào `RESULT.md` cùng
thư mục (ô không có trong mẫu thì không báo cáo). Khi lần chạy cuối đầu tiên bắt đầu, mục 1–14 bị đóng băng; mọi thay đổi
sau đó là một dòng mới ở mục 15 kèm ngày và lý do.

## Tóm tắt (đọc 1 phút)

- **Câu hỏi:** ở siêu tham số do tinh chỉnh chọn (mục validation, seed 7), trên **mục test**, trung bình ba seed (42, 43,
  44), `adaptive_sum` có NDCG@10 cao hơn từng `baseline`, `personalized`, `pfedrec` trên toàn bộ 6040 người dùng **và** trên
  809 người dùng sparse không (H1); `personalized` có cao hơn `baseline` không (H2); mỗi cấu hình đứng ở đâu so với ItemPop
  (sàn). (mục 1)
- **15 lần chạy Flower** (5 cấu hình × 3 seed) trên máy trạm, CPU, giao thức v2 như đã ghim (bundle `84c2ce45…`, N = 6040,
  C = 0.1, R = 100, chấm toàn bộ người dùng ở vòng cuối, không vòng tốt nhất, không khôi phục, không epoch thêm),
  `targets="both"`; thứ tự: năm cấu hình ở seed 42, rồi 43, rồi 44. Mỗi lần chạy Flower được đối chiếu với một lần chạy lean
  cùng cấu hình, cùng seed, cùng máy: bảng theo người dùng phải trùng từng byte. (mục 3, 4)
- **Đơn vị phân tích:** điểm của người dùng trung bình qua ba seed, s(m, u); mọi so sánh ghép cặp theo người dùng. (mục 1, 6)
- **Quy tắc H1 (ràng buộc), mỗi so sánh trong sáu:** "được ủng hộ" khi (i) p Wilcoxon một phía sau Holm (họ sáu so sánh) <
  0.05, (ii) khoảng bootstrap 95% của hiệu trung bình nằm hẳn trên 0, (iii) hiệu trung bình dương ở cả ba seed; "bị bác bỏ"
  khi ba điều kiện gương thỏa theo chiều ngược; còn lại "không phân biệt". H1 được ủng hộ chỉ khi cả sáu được ủng hộ; bị bác
  bỏ khi ít nhất một bị bác bỏ. Không có ngưỡng hiệu tối thiểu (câu hỏi mở). (mục 7.1–7.2)
- **H2** cùng ba điều kiện, toàn bộ người dùng (ràng buộc), theo nhóm (báo cáo). **Sàn:** mỗi cấu hình so với ItemPop trên mục
  test, hai phía, Holm trên năm. (mục 7.3–7.4)
- **Không bao giờ là đại lượng quyết định:** `adaptive_sum` so với `adaptive_module`; HR@10, MRR; nhóm medium và dense; số
  validation của cùng các lần chạy; trung bình ± độ lệch chuẩn qua seed; t ghép cặp trên ba hiệu theo seed; đường học. (mục
  6, 10)
- **Kiểm tra tin cậy:** K0–K16; hỏng là dừng, không điền ô nào. **Dự đoán:** F1–F10, trong đó F8: H1 **không** được ủng hộ.
  (mục 8, 9)
- **Chưa có (điều kiện tiên quyết, mục 14.1):** công cụ `scripts/thesis/v2_final.py` (`plan`, `crosscheck`, `analyse`),
  wrapper hàng đợi `.bug-investigation/run_v2_final_runs.sh` (kèm bước lưu trữ trạng thái riêng), commit của phần ghi W&B
  (đã xây trong cây làm việc, chưa commit), cổng tương đương chạy lại trên máy trạm.
- **Chi phí ước lượng:** 12–70 giờ thời gian tường cho 15 lần chạy Flower theo tốc độ laptop (tùy K được chọn), GPU = 0;
  con số thật lấy từ bảng tinh chỉnh khi nó về. (mục 12)

---

## 1. Câu hỏi và mục đích

**Ký hiệu.** Cấu hình m ∈ {`baseline`, `personalized`, `pfedrec`, `adaptive_sum`, `adaptive_module`}; seed s ∈ {42, 43, 44};
người dùng u ∈ {0, …, 6039}; nhóm G ∈ {toàn bộ (6040), sparse (809), medium (2322), dense (2909)}.
- n_s(m, u): NDCG@10 của người dùng u trên **danh sách test** cố định của mình, chấm sau vòng 100 với trạng thái riêng u
  đang giữ, trong lần chạy (m, s) (cột `test_ndcg10` của `per_user.csv`). Tương tự h_s(m, u) (HR@10, `test_hr10`) và
  q_s(m, u) = 1 / `test_rank` (MRR, mục 5).
- **s(m, u) = [n_42(m, u) + n_43(m, u) + n_44(m, u)] / 3** — đơn vị phân tích (thiết kế mục 10).
- S̄_G(m) = trung bình của s(m, u) trên u ∈ G (bằng trung bình qua seed của trung bình nhóm từng seed).
- Với một so sánh A − X: d(u) = s(A, u) − s(X, u); **d̄_G(A, X)** = trung bình của d(u) trên G;
  **D_s,G(A, X)** = trung bình trên G của n_s(A, u) − n_s(X, u) (hiệu của một seed).
- ip(u): NDCG@10 của ItemPop trên danh sách test của u (không có seed). IP_T: trung bình của ip(u) trên 6040 người dùng
  (đã khai báo 0.2397, phải tái lập, K14).
- Số validation của cùng các lần chạy: v_s(m, u), V̄_G(m), định nghĩa như trên với cột `valid_ndcg10`.

**Câu hỏi.** Ở siêu tham số do tinh chỉnh chọn, trên mục test, qua ba seed:
1. (H1) `adaptive_sum` có NDCG@10 cao hơn từng `baseline`, `personalized`, `pfedrec`, trên toàn bộ người dùng và trên người
   dùng sparse không?
2. (H2) `personalized` có NDCG@10 cao hơn `baseline` trên toàn bộ người dùng không?
3. (Sàn) mỗi cấu hình ở trên, dưới, hay không phân biệt được với ItemPop trên mục test?

**Dùng cho:** bảng chính và các so sánh ghép cặp của luận văn (nếu GVHD đồng ý với chiến dịch); phán định của luận điểm
chính (H1, `CLAUDE.md`, mục "Thesis Claim") và của H2; câu giới hạn chọn theo kết quả (mục 7.7).

**Không dùng cho:**
- chọn bất cứ thứ gì: siêu tham số, vòng, biến thể, seed. Không có gì được chọn sau khi chạy; không vòng tốt nhất;
- một lần kiểm định H1 thứ hai trên `adaptive_module` (tinh chỉnh mục 1: dòng mô tả, cái giá của khởi tạo như bản đã trích
  dẫn);
- so sánh PFedRec với dải của bài báo: dải đó chỉ áp cho tham gia đầy đủ (`fraction=1.0`) (`federated-pfedrec/claude.md`);
  ở đây PFedRec chạy ở C = 0.1 với siêu tham số do tinh chỉnh chọn;
- bất kỳ kết luận nào từ điểm số trong vòng lặp (validation hay test) ngoài đường học mô tả (mục 10);
- số validation của các lần chạy này như hiệu năng của phương pháp: chúng mang độ khớp của việc chọn với chính các mục
  validation đó (mục 7.9); chúng chỉ được báo cáo mô tả và dùng cho F4.

## 2. Đầu vào cố định

Mọi con số trong mục này được tính lại ngày 15/12/2026 bằng đoạn Python chỉ đọc, chạy ở gốc repo với
`PYTHONPATH=scripts/foundation:scripts`, ở HEAD `87c84af` (mã của `scripts/foundation/fedrec_foundation`, bốn gói phương pháp và
`data/derived_v2` giống hệt commit `5a91cac`: `git diff 5a91cac HEAD` trên các đường dẫn đó rỗng); nguồn ghi bên cạnh từng số.
Không có số nào của mục test của một mô hình đã huấn luyện được tính khi viết bản này.

### 2.1. Dữ liệu, danh sách và nhóm

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Bundle | `data/derived_v2/`, contract `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd` = `EXPECTED_CONTRACT_SHA256` (bundle khác bị từ chối); `split_hash f1c32be320e5606ed963978719042492ba74d076edd7d6cdea41123bd2a7f689` | `load_bundle_v2().index` |
| Kích thước | 6040 người dùng, 3706 phim, 988 129 dòng huấn luyện | `split.num_users`, `num_items`, `num_train` |
| Tách dữ liệu | test = tương tác mới nhất, validation = tương tác mới thứ hai, train = phần còn lại; thời điểm bằng nhau phá hòa theo chỉ số phim (giữ lại phim có chỉ số lớn nhất). Mục test trùng mục test của luận văn cho cả 6040 người dùng | thiết kế mục 6, "As built" |
| Danh sách test | mỗi người dùng một danh sách cố định: phim test + 99 phim âm (`test_candidates`, 6040 × 100), phim test ở vị trí ngẫu nhiên có seed (`test_pos_index`); seed danh sách 20261215; không phụ thuộc vòng, phương pháp hay seed huấn luyện. Danh sách validation (6040 × 100) rút độc lập; hai danh sách chung trung bình 2.8 phim âm, không danh sách nào chứa mục đích của danh sách kia | `bundle.lists` (hình dạng đo lại); thiết kế mục 6 |
| Nhóm người dùng (nhãn báo cáo, không phải lựa chọn) | sparse 809 (18–28 mục train, trung vị 22), medium 2322 (29–98, trung vị 53), dense 2909 (99–2312, trung vị 211). Định nghĩa của luận văn: số tương tác không kể mục test, nửa mở [0, 30) / [30, 100) / [100, ∞) | `split.user_group`, `np.diff(split.train_indptr)` |
| α của Adaptive (luật hierarchical-conditional, thống kê train v2) | toàn bộ: nhỏ nhất 0.100, trung vị 0.457, trung bình 0.481, lớn nhất 0.904; **theo nhóm** (trung bình / trung vị): sparse 0.230 / 0.258, medium 0.337 / 0.339, dense 0.666 / 0.753; 177 người dùng chịu phạt `n < 20` | `AdaptiveMethod.alpha_of(u)` cho mọi u; thiết kế mục 6 (177) |

### 2.2. Giao thức chung (giống nhau cho cả 15 lần chạy)

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| N, C, R | 6040 client (1 người dùng = 1 client); 604 client mỗi vòng (`int(6040 × 0.1)`), rút không hoàn lại bằng `server_rng(S)`; 100 vòng | `server.py`, `rng.py` |
| Lượt tham gia theo seed | xem bảng 2.2.1 | đoạn mã gọi `server_rng(S).sample(range(6040), 604)` 100 lần như `server.py` |
| Gộp | FedAvg có trọng số, tích lũy float64 theo thứ tự người dùng tăng dần; μ = 0; `weight_decay = 0`. Trọng số client: `num_positives` (ba phương pháp họ BPR), `uniform` (PFedRec) — mặc định của phương pháp (`weight-policy=""`). Bảng phía phim theo `item_aggregation` của điểm chọn (`mean` / `rowwise`); bảng người dùng của Baseline luôn trung bình trên mọi client của vòng | `aggregate.py`, `server_app.py`, tinh chỉnh mục 2.3 |
| Đánh giá cuối | sau vòng 100, **mọi** người dùng được chấm trên danh sách validation **và** danh sách test (`targets="both"`) với trạng thái riêng đang giữ; không vòng tốt nhất, không khôi phục, không epoch hiệu chuẩn | `server.py` |
| Đánh giá trong vòng lặp | mỗi 5 vòng (vòng 5, 10, …, 100), chỉ các client của vòng, trên cả hai danh sách (máy chủ chấm mọi danh sách trong `targets`). Chỉ cột validation được dùng, cho đường học mô tả; cột test trong vòng lặp **không được báo cáo và không được dùng** | `server.py`; mục 10 |
| Lưu trạng thái | Flower: `save-states="all"` — trạng thái chung của mọi vòng (`global_state_round_XXX.pt`, và `server_state_round_XXX.npz` của Adaptive) trong thư mục lần chạy, chỉ trên máy trạm (git bỏ qua `*.pt`); trạng thái riêng nằm ở `FEDREC_V2_PRIVATE_DIR/<run_id>/user_<u>.pt` và không được chép. Lean: `--save-states none` | thiết kế Giai đoạn 1.5; `client_logic.py`, `transport.py` |
| Seed | 42, 43, 44. Chọn client, khởi tạo, thứ tự dữ liệu, mẫu âm huấn luyện, dropout suy ra từ (seed, người dùng, vòng, mục đích); danh sách đánh giá từ hằng số 20261215 | thiết kế mục 6; `seeding.py` |
| Mẫu âm huấn luyện | đều trên các phim không thuộc tập train của người dùng (phim validation và phim test có thể bị rút: không rò rỉ) | các `v2_method.py` |
| Máy | máy trạm, **CPU**: ứng dụng khai báo `num-gpus = 0`; 8 tiến trình client (`options.backend.init-args.num-cpus = 8`), `torch-threads = 1` ở máy chủ và client; lean: `--threads 1`, `OMP_NUM_THREADS=1`. Cả 30 lần chạy (15 Flower + 15 lean) trên **một** máy và **một** bộ thư viện | `federated-v2/pyproject.toml` |
| Đường truyền | Flower simulation `local-simulation`, 6040 supernode; `message-timeout = 1800` giây cho mỗi lượt trao đổi (một client trễ = trả lời thiếu = hủy lần chạy) | `pyproject.toml`, `transport.py` |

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
| **Test**, NDCG@10 / HR@10 | **0.2397 / 0.4444** | — | — | — | thiết kế mục 6, "As built" (đã tính và đã xem trước chiến dịch; khai báo B7 của tinh chỉnh). **Không tính lại khi viết bản này**; số theo nhóm chưa ai tính. Gói kết quả tính lại và phải khớp (K14) |
| Validation, NDCG@10 | 0.24960448 | 0.300932 | 0.272188 | 0.217304 | `thesis.v2_tuning.itempop_validation(load_grid(GRID.json))`, tính lại |
| Validation, HR@10 | 0.461093 | 0.530284 | 0.500000 | 0.410794 | như trên |
| Validation, MRR | 0.2081 | 0.2511 | 0.2251 | 0.1826 | `1 / valid_rank` trên `itempop_frame(grid)`, tính lại |

ItemPop chấm mỗi phim bằng số người dùng có phim đó trong tập train; không tham số, không seed; độ lệch chuẩn NDCG@10 theo
người dùng trên validation 0.3195 (SE 0.0041), 53.9% người dùng có NDCG = 0, hạng trung vị 12. Mô hình xếp ngẫu nhiên: NDCG@10
kỳ vọng 0.0454, HR@10 0.10, MRR 0.0519 (giải tích trên 100 ứng viên).

### 2.5. Mã nguồn, công cụ, đầu vào nặng

| Hạng mục | Giá trị |
|---|---|
| HEAD lúc viết | `87c84af` (nhánh `feat/clean-retraining-campaign`, đã push theo `_workspace/A-v2-tuning/run_meta.json`); cây làm việc có thay đổi **chưa commit** trong `federated-v2/` (phần ghi W&B, P2) và trong `thesis/` |
| Mã của tinh chỉnh | commit đăng ký `5a91cac`; đường dẫn được wrapper tinh chỉnh ràng buộc (`CODE_PATHS` của `.bug-investigation/run_v2_tuning_seed7.sh`): `scripts/foundation/fedrec_foundation`, `federated-baseline-cf/federated_baseline_cf`, `federated-personalized-cf/federated_personalized_cf`, `federated-pfedrec/federated_pfedrec`, `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf`, `data/derived_v2`. Các lần chạy cuối phải dùng **đúng** mã này (K3) |
| Ứng dụng Flower | `federated-v2/` (`server_app.py`, `client_app.py`, `client_logic.py`, `transport.py`, `wire.py`); `flwr run` trả mã 0 cả khi ứng dụng hỏng: thành công = `results.json` có `status == "ok"` |
| Runner lean | `python -m fedrec_foundation.v2.lean_run` |
| Cổng tương đương | `scripts/thesis/v2_equivalence_gate.py` (sha256 `553e23b5…7f816fa61` lúc viết); hàm `compare(lean_dir, flower_dir, min_repeats)` được dùng lại cho đối chiếu từng lần chạy (P4) |
| Thống kê | `scripts/thesis/gate_stats.py` (sha256 `0ea2e0ca…0f950c738` lúc viết): `wilcoxon_block`, `paired_bootstrap_ci`, `holm_adjust`; scipy 1.18.1, numpy 2.4.1 trên laptop |
| Công cụ mới (chưa có) | `scripts/thesis/v2_final.py` (`plan`, `crosscheck`, `analyse`), wrapper `.bug-investigation/run_v2_final_runs.sh` (mục 14.1) |
| Đầu vào nặng | không có; bundle nằm trong git. Đầu ra nặng (trạng thái chung mỗi vòng, trạng thái riêng) chỉ ở máy trạm (mục 11, 12) |

### 2.6. Những gì đã biết trước khi đăng ký (khai báo)

| # | Việc đã làm | Đã thấy gì | Hệ quả cho đăng ký này |
|---|---|---|---|
| E1 | Tinh chỉnh (Giai đoạn 3), seed 7, chỉ mục validation, máy trạm | **chưa thấy gì**: bảng chưa về lúc viết | siêu tham số là chỗ trống (mục 2.3); K0 kiểm thứ tự |
| E2 | B1, B2, B7 của tinh chỉnh (mục 2.6 của nó): bộ mô phỏng Baseline dưới giao thức cũ trên mục test; hai lần chạy thăm dò Personalized ở seed 7 dưới v2 (validation và test); ItemPop trên test | B1: 0.1544–0.2889; B2: test 0.2209 (K = 1, lr 0.005, `mean`) và 0.3111 (K = 5, lr 0.05, `rowwise`); ItemPop test 0.2397 | sai lệch Q14 của tinh chỉnh mang sang đây (mục 7.9); dùng trong F1, F2, F4 |
| E3 | Người viết bản này đọc `summary` theo nhóm của hai lần chạy B2 (`_workspace/G-improvement-recon-20261214/lean_smoke/*/results.json`) khi viết F7 | test NDCG@10 sparse / medium / dense: K = 1: 0.2638 / 0.2393 / 0.1943; K = 5 `rowwise`: 0.3643 / 0.3486 / 0.2664 | thông tin về mục test (của Personalized, seed 7, ngoài lưới) dùng cho F7; khai báo để minh bạch |
| E4 | Các run đã trích dẫn dưới giao thức cũ (thiết kế mục 1; tinh chỉnh D6a) | NDCG@10 Baseline / Personalized / Adaptive 0.1882 / 0.2275 / 0.2144, PFedRec 0.3447, ItemPop cũ 0.2400; run PFedRec `ef41ab` chấm toàn bộ ở vòng 100: 0.3352 | dùng trong F2, F8; ba run họ BPR bị lỗi tối ưu (thiết kế mục 1), không phải mức của phương pháp đã sửa |
| E5 | Giai đoạn 0 (thiết kế mục 8) | bảng người dùng của Baseline đã trích dẫn vẫn ở thang khởi tạo | dùng trong F1, F3 |
| E6 | Tìm mọi `results.json` của giao thức v2 trên laptop (`_workspace/`, `results/federated_v2/`, `~/.claude/jobs/`; 192 tệp) | chỉ seed 3, 7, 38; `targets="both"` chỉ ở hai lần chạy B2 | **chưa có lần chạy v2 nào ở seed 42, 43, 44**; trên máy trạm chỉ có tinh chỉnh (seed 7, validation) |
| E7 | Cổng tương đương trên laptop (thiết kế mục 8; sổ ghi Flower) | trên mã đã commit: `gate_after_review_171753` qua cho bốn phương pháp (seed 38, 12 người dùng tham gia hơn một lần); `gate_adaptive_sum_154737` qua cho `fusion_init="sum"`; sau phần ghi W&B (chưa commit) `gate_after_wandb_195524` qua theo sổ ghi | tính chất của mã trên laptop, không phải kết quả; phải chạy lại trên máy trạm (K4) |
| E8 | Đo thời gian (thiết kế mục 8) | Personalized, K = 1, 100 vòng, chỉ validation: Flower 883 s, lean 505 s (tỷ lệ 1.749) trên laptop | chỉ dùng cho mục 12 |

## 3. Giao thức của một lần chạy (cấu hình c, seed S)

Mỗi mục của hàng đợi gồm một lần chạy Flower và một lần chạy lean cùng cấu hình và seed, trên cùng máy, có thể song song
(mỗi tiến trình một luồng; tính tất định không phụ thuộc việc chạy song song). Đường dẫn: `F=results/federated_v2/final_runs`,
`R=$F/runs/<c>/seed<S>`. Lệnh được `v2_final.py plan` dựng sẵn trong `PLAN.json` (P1); wrapper chỉ đọc chúng.

**Flower** (chạy ở gốc repo):

```
FEDREC_V2_RESULTS_DIR=<repo>/$R/flower  FEDREC_V2_PRIVATE_DIR=<thư mục trên NVMe, ghi vào RUN.json> \
PYTHONPATH=<repo>/scripts/foundation:<repo>/federated-v2 \
timeout <T> flwr run <repo>/federated-v2 local-simulation --run-config \
  'method="<m>" run-seed=<S> num-server-rounds=100 fraction-train=0.1 eval-every=5 weight-policy="" item-aggregation="<A>" targets="both" save-states="all" hparams="<H>" torch-threads=1 run-label="final_runs/<c>/seed<S>" unpinned=false message-timeout=1800 wandb-enabled=true'
```

(m, A, H theo mục 2.3; kết quả nằm ở `$R/flower/<m>/<run_id>/`; khóa `wandb-*` theo phần ghi W&B đang xây, P2 — nếu tên khóa
đổi khi commit, chuỗi trong `PLAN.json` theo bản đã commit và mục 15 ghi lại trước lần chạy đầu tiên. T = max(24 giờ, 3 × thời
gian dự kiến của mục 12).)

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
| (b) **phân kỳ** | lean `invalid_nonfinite`, và Flower hoặc bị hủy không có `results.json`, hoặc có `invalid_nonfinite` | kết quả của cấu hình, không phải sự cố: **không chạy lại**, không tinh chỉnh lại, không thay thế; mục 7.5 |
| (c) **hủy do hạ tầng** | Flower không có `results.json` (hết thời gian, lỗi ray, máy khởi động lại, …) trong khi lean `ok` | chạy lại Flower (`run_id` mới; thư mục kết quả cũ giữ lại, ghi nhãn `aborted` trong `RUN.json`; trạng thái riêng dở dang xử lý như mục 14.7), tối đa **3 lần thử**; mỗi lần thử một dòng trong `RESULT.md`; sau 3 lần: mục 7.5 |
| (d) **lệch** | cả hai có `results.json` nhưng đối chiếu không trùng, hoặc trạng thái hai bên khác nhau (một `ok`, một `invalid_nonfinite`) | **dừng hàng đợi**; K12 hỏng; không điền ô nào cho đến khi nguyên nhân được tìm và ghi ở mục 15. Đây là lỗi của một trong hai đường |
| (e) lean bị hủy | lean không có `results.json`, Flower có | chạy lại lean (thư mục dở dang đổi tên `lean.aborted.<n>`), tối đa 3 lần; sau đó như (d) |

Vì mỗi lần chạy là tất định ở một máy, một bộ thư viện và một luồng (thiết kế mục 8, "Runner as built"), chạy lại một mục bị
hủy do hạ tầng không tạo bậc tự do lựa chọn: lần chạy thành công cho đúng các số mà lần bị hủy lẽ ra cho.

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

Cộng 15 lần chạy lean đối chiếu (một cho mỗi mục), ba lần chạy cổng tương đương trên máy trạm trước mục 1 (K4), và một lần
tính ItemPop trên mục test (K14). Không có ô nào lấy từ tinh chỉnh ngoài siêu tham số và cờ. Kiểm tra tái lập: đối chiếu lean
của mọi lần chạy (K12); không có lần chạy lặp lại nào khác.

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

**Hàm (dùng lại từ `scripts/thesis/gate_stats.py`, nhập chứ không chép):**
- `wilcoxon_block(d)`: Wilcoxon signed-rank, `zero_method="wilcox"` (bỏ hiệu bằng 0), xấp xỉ chuẩn (`method="approx"`); trả
  `p_one_sided` (A > X), `p_two_sided`, `p_pratt_one_sided` (đọc thứ hai, giữ các hiệu bằng 0), `w_plus`, `w_minus`,
  `n_nonzero`, rank-biserial r = (W+ − W−) / (W+ + W−).
- p một phía ngược chiều (A < X) = `wilcoxon_block(−d)["p_one_sided"]`.
- `paired_bootstrap_ci(d_ndcg, d_hr)`: hiệu trung bình và khoảng phân vị 95%, 10 000 lần lấy lại người dùng có hoàn lại, seed 42
  tạo bên trong hàm, NDCG và HR dùng cùng các lần lấy lại. MRR: gọi cùng hàm với hiệu MRR ở đối số thứ nhất và đọc `ci95_ndcg`.
  Hệ quả của seed cố định: mọi so sánh trên cùng nhóm dùng cùng chỉ số lấy lại.
- `holm_adjust`: Holm step-down. Một p bằng `None` (mọi hiệu bằng 0) được thay bằng 1.0 **trước** khi hiệu chỉnh, để kích thước
  họ không đổi.
- Theo seed: D_42, D_43, D_44 (mục 1).
- **Mô tả, không bao giờ quyết định:** t ghép cặp trên ba hiệu theo seed, t = mean(D) / (sd(D, ddof = 1) / √3), 2 bậc tự do, p
  hai phía từ phân phối Student; luôn kèm câu "ba seed không đủ để mang một kiểm định; t chỉ để mô tả".

**Họ đa so sánh.**

| Họ | Thành phần | Hiệu chỉnh | Vai trò |
|---|---|---|---|
| H1⁺ | 6 p một phía `adaptive_sum` > X, X ∈ {`baseline`, `personalized`, `pfedrec`}, G ∈ {toàn bộ, sparse} | Holm trên 6 | ràng buộc ("được ủng hộ") |
| H1⁻ | 6 p một phía `adaptive_sum` < X, cùng 6 so sánh | Holm trên 6, họ riêng | ràng buộc ("bị bác bỏ") |
| H2 | 1 so sánh `personalized` − `baseline`, toàn bộ; p⁺ và p⁻ | không (họ một phần tử) | ràng buộc |
| H2 theo nhóm | sparse, medium, dense; p⁺ và p⁻ | Holm trên 3, từng chiều | báo cáo |
| Sàn | 5 p hai phía (m − ItemPop, toàn bộ) | Holm trên 5 | ràng buộc (câu "trên / dưới / không phân biệt với ItemPop") |
| Mô tả | H1 ở medium và dense; `adaptive_sum` − `adaptive_module` (4 nhóm); sàn theo nhóm | không | không bao giờ quyết định |

**Vì sao một phía cho "được ủng hộ".** H1 và H2 là giả thuyết có hướng nêu trước (thiết kế mục 10), như kiểm định một phía của
các đăng ký trước (`gate_stats.py`). Chiều ngược được kiểm riêng để "bị bác bỏ" là một kết luận có kiểm soát chứ không chỉ là
"không được ủng hộ". Mỗi chiều ở mức 0.05 sau Holm; vì điều kiện (ii) còn đòi khoảng 95% hai phía nằm hẳn một bên của 0, một phán
định có hướng ngầm đòi thêm mức khoảng 2.5% một phía cho hiệu trung bình. (Mức và số phía là câu hỏi mở 4.)

**Vì sao cần cả Wilcoxon và khoảng bootstrap.** Wilcoxon kiểm vị trí của phân phối hiệu (bỏ các hiệu bằng 0, rất nhiều ở
NDCG@10), không kiểm trung bình; hiệu trung bình là đại lượng được báo cáo. Điều kiện (ii) bảo đảm đại lượng báo cáo có cùng
chiều với phán định. Điều kiện (iii) bảo đảm phán định không chỉ do một seed.

**Phạm vi của các kiểm định (phát biểu thẳng).** Các kiểm định theo người dùng đo biến thiên **giữa người dùng**, với ba seed
này và cách lấy mẫu client này: chúng trả lời "với các mô hình đã huấn luyện này, hiệu có lệch khỏi 0 trên quần thể người dùng
không". Chúng **không** đo:
- biến thiên giữa các lần huấn luyện (seed): điều kiện (iii) và độ lệch chuẩn qua seed chỉ mô tả nó, với ba seed;
- tập dữ liệu khác (chỉ MovieLens 1M);
- siêu tham số khác: siêu tham số do tinh chỉnh chọn; các cờ biên của tinh chỉnh được chép sang và một phán định liên quan tới
  cấu hình mang cờ phải nêu cờ đó (tinh chỉnh mục 7.5; mục 7.6 ở đây);
- các lựa chọn kiến trúc đã cố định ở tinh chỉnh mục 2.3 (kích thước nhúng, mạng riêng, số mẫu âm, Adam dựng lại mỗi lượt,
  α hierarchical-conditional cố định, …). Một kết quả H1 âm được phát biểu "ở kiến trúc đã trích dẫn, K ≤ 16" (tinh chỉnh mục
  2.3).
Người dùng cũng không độc lập hoàn toàn: họ chia nhau bảng phim chung đã huấn luyện; kiểm định coi các mô hình là cố định.

**Định cỡ (để đọc kết quả, không phải ngưỡng).** Ở một seed, SE ghép cặp của hiệu giữa hai cấu hình trên toàn bộ người dùng đo
được 0.0016–0.0035, trên sparse 0.0100 (tinh chỉnh mục 6, từ `per_user.csv` của B2/B3, cột validation). Trung bình ba seed
giảm nhiễu theo người dùng, nên đây là mức trên. Hệ quả: trên sparse (809 người dùng), một hiệu nhỏ hơn khoảng 0.02 khó được ủng
hộ; trên toàn bộ, khoảng 0.007.

**Không có ngưỡng hiệu tối thiểu.** "Hơn" nghĩa là ba điều kiện của mục 7.1, không đòi d̄ vượt một mức cho trước (câu hỏi mở 1).

**Biên của dự đoán:** 0.001 NDCG là quy ước cố định của các đăng ký trước (tinh chỉnh mục 6), không phải ngưỡng nhiễu. Một dự
đoán "Đúng" không có nghĩa là có ý nghĩa thống kê.

## 7. Quy tắc quyết định và quy tắc báo cáo (ràng buộc)

### 7.1. Một so sánh của H1 (A = `adaptive_sum`, X ∈ {`baseline`, `personalized`, `pfedrec`}, G ∈ {toàn bộ, sparse})

Với p̃⁺ = p một phía A > X sau Holm trong họ H1⁺, p̃⁻ = p một phía A < X sau Holm trong họ H1⁻, [L, U] = khoảng bootstrap 95%
của d̄_G(A, X), D_s = D_s,G(A, X):
- **được ủng hộ** ⇔ p̃⁺ < 0.05 **và** L > 0 **và** D_42 > 0, D_43 > 0, D_44 > 0;
- **bị bác bỏ** ⇔ p̃⁻ < 0.05 **và** U < 0 **và** D_42 < 0, D_43 < 0, D_44 < 0;
- **không phân biệt** ⇔ không thuộc hai trường hợp trên (hai trường hợp loại trừ nhau vì L > 0 và U < 0 không cùng xảy ra);
- **không hợp lệ** ⇔ A hoặc X không có đủ ba seed hợp lệ (mục 7.5); khi đó không tính kiểm định nào cho so sánh này, và trong
  cả hai họ nó mang p = 1.0, nên kích thước họ Holm luôn là 6 (lựa chọn bảo thủ: một so sánh thiếu không làm các so sánh khác dễ
  được ủng hộ hay bị bác bỏ hơn).
So sánh nhỏ nhất được báo cáo bằng d̄ ± khoảng, p̃⁺, p̃⁻, r, D_42 / D_43 / D_44 (bảng 4 của `RESULT.md`).

### 7.2. H1 toàn thể (thứ tự ưu tiên từ trên xuống)

1. **không được ủng hộ — Adaptive phân kỳ**: `adaptive_sum` có ít nhất một seed loại (b) (mục 3). Không tính so sánh nào.
2. **bị bác bỏ**: ít nhất một trong sáu so sánh "bị bác bỏ".
3. **được ủng hộ**: cả sáu "được ủng hộ".
4. **không phân định**: mọi trường hợp còn lại (có so sánh "không phân biệt" hoặc "không hợp lệ", không có so sánh nào bị bác bỏ).

### 7.3. H2 (A = `personalized`, X = `baseline`)

Ràng buộc trên toàn bộ người dùng, cùng ba điều kiện như 7.1 với p⁺ và p⁻ thô (họ một phần tử): **được ủng hộ / bị bác bỏ /
không phân biệt / không hợp lệ**. Theo nhóm (sparse, medium, dense): cùng quy tắc với Holm trên ba nhóm từng chiều; báo cáo, không
đổi phán định của H2.

### 7.4. Sàn (m so với ItemPop trên mục test, toàn bộ người dùng)

Với p̃ = p hai phía sau Holm trên năm cấu hình và [L, U] của d̄(m, ItemPop): **trên ItemPop** ⇔ p̃ < 0.05 và L > 0; **dưới ItemPop**
⇔ p̃ < 0.05 và U < 0; **không phân biệt với ItemPop** ⇔ còn lại. Theo seed D_s được báo cáo (mô tả). Một cấu hình "dưới" hoặc
"không phân biệt" được báo cáo đúng như vậy (câu ở 7.7), không bị bỏ khỏi bảng và không đổi gì khác. Theo nhóm: mô tả.

### 7.5. Lần chạy không hợp lệ và seed thiếu

- Một (cấu hình, seed) **hợp lệ** chỉ khi thuộc loại (a) của mục 3.
- **Phân kỳ** (b): dòng của cấu hình ghi "phân kỳ ở seed S (vòng r)" cho seed đó; không chạy lại, không tinh chỉnh lại, không
  thay bằng seed khác. Cấu hình không có s(m, u); mọi so sánh có nó là "không hợp lệ (phân kỳ)". Số của các seed hợp lệ còn lại
  chỉ được báo cáo theo seed, kèm nhãn "trên < 3 seed".
- **Hủy do hạ tầng sau 3 lần thử** (c): hàng đợi dừng và tác giả được báo. Seed 43 hoặc 44: lần chạy lean đối chiếu của cùng mục
  (cùng máy, `status == "ok"`) thay thế, mang nhãn "lean (thiết kế mục 9)" trong mọi bảng, và được tính là seed hợp lệ cho mục
  7.1–7.4; K12 không áp dụng cho mục đó (dự phòng của thiết kế mục 9; câu hỏi mở 6). Seed 42: không thay thế (thiết kế mục 9: "seed 42 is always Flower"); cấu hình thiếu seed
  42 cho đến khi một lần chạy Flower thành công; mọi thay đổi để nó thành công là một dòng ở mục 15 và không được chạm
  `CODE_PATHS` (nếu chạm, toàn bộ chiến dịch phải đăng ký lại).
- **Lệch** (d): dừng; không điền ô nào cho đến khi nguyên nhân được ghi ở mục 15. Nếu nguyên nhân là lỗi mã, bản sửa là một
  phiên bản mới của đăng ký này, mọi lần chạy bị ảnh hưởng được chạy lại (lần chạy mới, `run_id` mới) và các lần chạy cũ được
  liệt kê trong bảng lần chạy bị hủy.
- Không có phép nội suy, không có phân tích "trên các seed còn lại" cho bất kỳ phán định nào.

### 7.6. Cờ biên của tinh chỉnh

Bảng 1 của `RESULT.md` chép cho mỗi cấu hình: cờ lr (`edge`: thấp nhất / bên trong / cao nhất, sau quy tắc biên của tinh chỉnh),
vị trí trên trục K và lr_eta (`axes`), `above_itempop` và `extension_sides`. Mọi phán định H1, H2 hay sàn liên quan tới một cấu hình
mang cờ (lr ở biên, K = 16, lr_eta = 20) đi kèm câu cờ ở 7.7. Cờ không đổi quy tắc.

### 7.7. Báo cáo: bảng và câu cố định (chọn trong `RESULT.md`, không viết lại)

**Bảng chính (luận văn).** Một dòng mỗi cấu hình + một dòng ItemPop; cột: NDCG@10 trung bình ± độ lệch chuẩn qua ba seed trên
toàn bộ, sparse, medium, dense; HR@10 và MRR (toàn bộ) trung bình ± độ lệch chuẩn. Dòng `adaptive_module` ghi "(như bản đã trích
dẫn; mô tả)". Chú thích cố định, đặt **trên** bảng: "Giao thức v2: 6040 client (1 người dùng = 1 client), 604 client mỗi vòng,
100 vòng; mọi người dùng được chấm ở vòng cuối với trạng thái riêng họ giữ lúc đó; mỗi người dùng một danh sách cố định gồm mục
test và 99 mục âm, chung cho mọi phương pháp và seed; trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44); siêu tham số chọn trên
mục validation với seed 7; Flower, CPU."

**Bảng so sánh ghép cặp (luận văn).** H1 (6 dòng), H2 (1 dòng), sàn (5 dòng): d̄ [khoảng 95%], p sau Holm, r, dấu của ba hiệu theo
seed, phán định. Phụ lục: bảng theo seed, bảng validation, so sánh medium/dense, `adaptive_sum` − `adaptive_module`, t qua seed,
đường học.

**Câu theo kết quả** ({…} điền từ bảng):
- H1 được ủng hộ: "Ở siêu tham số chọn trên mục validation, Adaptive (khởi tạo fusion đã sửa) có NDCG@10 trên mục test cao hơn
  Baseline, Personalized và PFedRec, trên toàn bộ 6040 người dùng và trên 809 người dùng sparse (điểm theo người dùng trung bình
  ba seed; Wilcoxon một phía, Holm trên sáu so sánh, p < 0.05; khoảng bootstrap 95% của hiệu trên 0; hiệu dương ở cả ba seed)."
- H1 bị bác bỏ: "H1 bị bác bỏ ở kiến trúc đã trích dẫn, K ≤ 16: Adaptive (khởi tạo fusion đã sửa) thấp hơn {X} trên {nhóm} (hiệu
  {d̄} [{L}, {U}], p sau Holm {p̃⁻}, âm ở cả ba seed)."
- H1 không phân định: "H1 không được ủng hộ ở kiến trúc đã trích dẫn, K ≤ 16: dữ liệu không phân biệt được Adaptive với {X} trên
  {nhóm} (hiệu {d̄} [{L}, {U}])."
- Adaptive phân kỳ: "H1 không được ủng hộ: ở siêu tham số đã chọn, Adaptive (khởi tạo fusion đã sửa) phân kỳ ở seed {S}."
- So sánh không hợp lệ vì đối thủ: "So sánh với {X} không phán định được vì {X} {phân kỳ / thiếu seed} ở seed {S}."
- H2 được ủng hộ / bị bác bỏ / không phân biệt: "Personalized {cao hơn / thấp hơn / không phân biệt được với} Baseline trên toàn
  bộ người dùng (hiệu {d̄} [{L}, {U}], p {p⁺ hoặc p⁻})."
- Sàn: "{X} không vượt mốc ItemPop trên mục test (hiệu {d̄} [{L}, {U}])" / "{X} không phân biệt được với ItemPop trên mục test";
  không câu nào nếu "trên ItemPop".
- Cờ: "Siêu tham số của {X} nằm ở {biên dưới / biên trên} của dải tốc độ học đã thử (hoặc ở K = 16, hoặc ở lr_eta = 20); tối ưu
  có thể nằm ngoài dải."
- Phạm vi (luôn có): "Các kiểm định đo biến thiên giữa người dùng với ba seed và cách lấy mẫu client này; chúng không đo biến
  thiên giữa các lần huấn luyện, và không nói về tập dữ liệu, siêu tham số hay kiến trúc khác."
- Biến thể như bản đã trích dẫn (luôn có, mô tả): "Với khởi tạo fusion của module như bản đã trích dẫn, NDCG@10 trên mục test là
  {S̄} ± {SD} (hiệu với biến thể chính {d̄} [{L}, {U}]); đây là mô tả, không phải kiểm định."
- Một kiểm tra tin cậy hỏng → không báo cáo bảng nào (mục 8).

### 7.8. Số cũ cạnh số mới

Khi một số của giao thức cũ (các run đã trích dẫn) đứng cạnh một số ở đây, năm khác biệt được nêu (thiết kế mục 6, "As
built"): danh sách cố định so với rút lại mỗi vòng; quy tắc phá hòa; mỗi người dùng ít hơn một tương tác huấn luyện; vòng cuối
so với vòng tốt nhất; mẫu âm huấn luyện sạch so với rò rỉ. Với Adaptive còn nêu: phạt `n < 20` áp cho 177 người dùng thay vì 86
(thiết kế mục 6). Không có phép thử thống kê nào giữa số cũ và số mới.

### 7.9. Lạc quan do chọn lọc

- Số **test** của các lần chạy này không mang lạc quan của việc chọn: việc chọn dùng mục validation và seed 7; ở đây seed mới
  và mục test chưa bao giờ được dùng để chọn.
- Số **validation** của các lần chạy này mang độ khớp của siêu tham số với chính các mục validation đó (chúng được chọn để tốt
  trên các mục này, dù ở seed khác); chúng chỉ được báo cáo mô tả (F4).
- **Cái mang sang (sai lệch Q14 của tinh chỉnh):** vùng lưới được đặt bởi người đã thấy số test của B1 (Baseline, giao thức cũ,
  cùng phim test), B2 (Personalized, v2, seed 7) và ItemPop; với PFedRec qua cấu hình bài báo và run đã trích dẫn. Số test ở đây
  là có điều kiện trên vùng lưới đó. Thêm E3: người viết bản đăng ký này đã đọc số test theo nhóm của B2 khi viết F7.

### 7.10. Không dừng giữa chừng

Cả 15 lần chạy được làm theo thứ tự đăng ký **bất kể số của chúng**. Không lần chạy nào bị dừng, lặp, bỏ hay đổi thứ tự vì số
của nó (chỉ quy tắc hạ tầng của mục 3 và 7.5). W&B và thông báo cuối lần chạy hiển thị số (kể cả số test) của từng lần chạy;
thấy chúng không đổi được gì: mục 1–14 đã đóng băng. Không ô nào của `RESULT.md` được điền trước khi cả 15 mục được phân loại.
Nếu chiến dịch bị dừng vì lý do khác (quyết định của tác giả hay GVHD), lý do được ghi ở mục 15, không phán định H1/H2 nào được
viết, và trạng thái thành `ĐÃ RÚT` hoặc ghi rõ phần đã chạy.

## 8. Kiểm tra tin cậy (bắt buộc; một kiểm tra hỏng là dừng, không điền ô kết quả nào)

`REG` = commit đăng ký của bản này (mục 15). `REG_RUN` = commit cuối cùng thay đổi `results/federated_v2/final_runs/PLAN.json`
(wrapper ràng buộc mã vào commit này, mục 14.5). `CODE_PATHS` như mục 2.5.

| # | Kiểm tra | Điều kiện đạt | Khi nào, ai kiểm |
|---|---|---|---|
| K0 | Đăng ký trước bảng tinh chỉnh | `git cat-file -e REG:results/federated_v2/tuning_seed7/runs/SELECTED.json` **thất bại** (tệp không có trong cây của `REG`); ngày commit của `REG` trước ngày của commit đầu tiên thêm `SELECTED.json` (`git log --diff-filter=A -- …/SELECTED.json`) | trước mục 1; người phân tích |
| K1 | Tinh chỉnh xong và đạt | README tinh chỉnh ở trạng thái `ĐÃ CHẠY`; `tuning_seed7/RESULT.md` có T0–T10 đều ĐẠT; `SELECTED.json` đã commit; mọi cấu hình có `valid_points ≥ 1` | trước mục 1; người phân tích |
| K2 | `PLAN.json` là bản chép máy móc | `v2_final.py plan` chạy lại từ `SELECTED.json` đã commit cho `PLAN.json` trùng từng byte với bản đã commit; 15 mục đúng thứ tự mục 4; với mọi mục `parse_overrides(hparams.split())` = `settings`, `item_aggregation` = `SELECTED.json`; `selected_sha256` = sha256 của `SELECTED.json` đã commit | trước mục 1; công cụ + người phân tích |
| K3 | Mã = mã của tinh chỉnh | `git diff --quiet 5a91cac REG_RUN -- CODE_PATHS` đúng; `environment.source_sha256` của mọi lần chạy **lean** bằng `SELECTED.json` → `provenance.source_sha256[<method>]` | trước mục 1 (wrapper) và sau (người phân tích) |
| K4 | Cổng tương đương trên máy trạm | tại `REG_RUN`, trên đúng máy chạy, trước mục 1: ba lần `v2_equivalence_gate.py` (mục 14.3) đều có `GATE.json` với `passed = true` và mỗi phương pháp `users_trained_more_than_once ≥ 5`; `environment.hostname` và `environment.git_commit` trong `results.json` của các lần chạy cổng là máy chạy và `REG_RUN`; `GATE.json` và các `results.json` đó được commit | wrapper (từ chối khởi động nếu thiếu) + người phân tích |
| K5 | Cấu hình đúng | mỗi lần chạy (Flower và lean): `config.method`, `run_seed` = PLAN; `num_rounds` = 100, `fraction_train` = 0.1, `eval_every` = 5, `targets` = `both`, `item_aggregation` = PLAN, `weight_policy` = `num_positives` (BPR) / `uniform` (PFedRec), `device` = cpu; Flower `save_states` = `all`, `transport` = `flower`; lean `save_states` = `none`; `config.hparams` của Flower = của lean = siêu tham số của dòng điểm chọn trong `TUNING_TABLE.csv` (mọi cột `hp_*`, so sánh số) | người phân tích (công cụ `analyse` từ chối nếu sai) |
| K6 | Trạng thái và phân loại | mỗi mục có phân loại (a)–(e) trong `RUN.json` khớp với các `results.json`; số lần thử ≤ 3; không mục (d) nào còn mở | người phân tích |
| K7 | Người dùng và cột | `per_user.csv` của mọi lần chạy hợp lệ: 6040 dòng, cột đúng `user_idx, user_group, valid_rank, valid_hr10, valid_ndcg10, test_rank, test_hr10, test_ndcg10`, `user_idx` = 0…6039, không giá trị thiếu, nhóm 809 / 2322 / 2909; `summary` của `results.json` = tính lại từ `per_user.csv` | công cụ `analyse` + người phân tích |
| K8 | Bundle | `bundle_contract` của mọi `results.json` và `per_user.csv.meta.json` = `84c2ce45…8c64dd` | công cụ `analyse` (từ chối bảng của bundle khác) |
| K9 | Lấy mẫu client | `clients_per_round` = 604; 100 danh sách, mỗi danh sách 604 người dùng khác nhau; sha256 của `json.dumps(selected_clients_per_round)` = giá trị của seed ở mục 2.2.1; `never_sampled_users` = []; `train_loss_per_round` có 100 giá trị hữu hạn; `in_loop` có 20 dòng (vòng 5, 10, …, 100) | người phân tích |
| K10 | Một máy, một bộ thư viện | một `hostname` cho cả 30 lần chạy và ba cổng; một giá trị mỗi `torch_version`, `numpy_version`, `python_version`; một `flwr_version` và một `ray_version` cho 15 lần chạy Flower; `torch_threads` = 1 ở mọi lần chạy; luồng client trong `transport` = 1; `message-timeout` = 1800 trong `transport` | người phân tích (chép giá trị vào `RESULT.md`) |
| K11 | Mã và cây sạch | `git_dirty` = false ở mọi lần chạy; mọi `git_commit` là `REG_RUN` hoặc một commit không khác `REG_RUN` ở đường dẫn nào wrapper kiểm (mục 14.5 bước 0); một `source_sha256` cho mỗi `method` trong các lần chạy Flower và một trong các lần chạy lean | wrapper + người phân tích |
| K12 | Đối chiếu lean | mỗi mục (a): `CROSSCHECK.json` có `identical = true` — `per_user.csv` trùng từng byte; `final_global_sha256`, `final_server_state_sha256`, `selected_clients_per_round`, `train_loss_per_round`, `in_loop`, `summary`, `never_sampled_users`, `nonfinite_users`, `status`, `bundle_contract` bằng nhau; `hparams` và `weight_policy` bằng nhau; ≥ 5 người dùng tham gia hơn một lần (hàm `compare` của `v2_equivalence_gate.py`) | wrapper (dừng hàng đợi nếu sai) + người phân tích chạy lại `compare` trên laptop từ các tệp đã commit |
| K13 | Đĩa, trạng thái riêng, thời gian chờ | `RUN.json` ghi dung lượng trống trước và sau, đường dẫn trạng thái riêng; mục Adaptive chỉ bắt đầu khi còn ≥ 10 GB trống trên hệ tệp của trạng thái riêng (≥ 3 GB với mục khác); sau mục hợp lệ thư mục trạng thái riêng có đúng 6040 tệp `user_<u>.pt`; bước lưu trữ (mục 14.5 bước 8) có manifest sha256 được kiểm trước khi xóa bản gốc; mọi lần hủy do hết thời gian được ghi | wrapper + người phân tích |
| K14 | ItemPop tái lập | công cụ `analyse` tính ItemPop trên bundle: test NDCG@10 và HR@10 làm tròn 4 chữ số = 0.2397 và 0.4444; validation = 0.24960448 (8 chữ số) và HR@10 0.461093 | công cụ + người phân tích |
| K15 | Đủ, đúng thứ tự, không ghi đè | 15 mục có phân loại; thời điểm bắt đầu tăng theo thứ tự mục 4; mỗi thư mục `flower/<method>/<run_id>/` có đúng một `results.json`; mỗi tệp đã commit dưới `runs/` chỉ được thêm một lần (`git log --diff-filter=M` rỗng); `RUNS_SHA256.txt` khớp mọi tệp đã commit | người phân tích |
| K16 | Công cụ phân tích cố định trước khi chạy | `v2_final.py` và `gate_stats.py` được commit trước mục 1 (tổ tiên của `REG_RUN`); `ANALYSIS.json` ghi `tool_sha256` = sha256 của `git show REG_RUN:scripts/thesis/v2_final.py` và `gate_stats_sha256` = sha256 của `git show REG_RUN:scripts/thesis/gate_stats.py`; mọi thay đổi công cụ sau mục 1 là một dòng ở mục 15, và kết quả của bản công cụ gốc vẫn được báo cáo | người phân tích |

Mỗi lần chạy bị hủy hay chạy lại được ghi một dòng trong `RESULT.md` (ngày, mục, lần thử, lý do, xử lý), kể cả khi không có ô
nào được tạo ra. Kết quả của một lần chạy bị hủy không được dùng để sửa bất kỳ mục nào đã đăng ký.

## 9. Dự đoán đăng ký trước

**Quy tắc phán định chung** (như tinh chỉnh mục 9): mỗi dự đoán là một bất đẳng thức; **Đúng** nếu nó thỏa với biên 0.001;
**Sai** nếu chiều ngược lại thỏa với biên 0.001; **Không phân biệt** nếu đại lượng quyết định nằm trong ±0.001 quanh ngưỡng, hoặc
một cấu hình cần cho dự đoán không có đủ ba seed hợp lệ (trừ khi dự đoán nêu cách khác). Biên 0.001 là quy ước (mục 6). Mọi đại
lượng là trung bình qua ba seed trên mục test (trừ F4, F6). IP_T là giá trị tái lập ở K14.

**Liên hệ với tinh chỉnh.** F1 và F3 dựa trên lập luận "Baseline ≈ mức phổ biến" mà D1, D3, D7 của tinh chỉnh kiểm trên mục
validation. Tinh chỉnh mục 9 ghi rằng nếu D1, D3 hoặc D7 Sai thì lập luận đó "phải được viết lại trước khi đăng ký các lần chạy
cuối". Bản này được đăng ký **trước** bảng tinh chỉnh (theo yêu cầu): nếu D1, D3 hoặc D7 Sai, một dòng ở mục 15 ghi rằng tiền đề
của F1 và F3 đã bị bác bỏ trên mục validation; F1, F3 và mọi quy tắc **không đổi** (sai lệch Q9).

**Độ rủi ro.** F2 (với Personalized, PFedRec), F4 và F7 rủi ro thấp: E2, E3, E4 gần như đã cho biết câu trả lời. F1 và F3 phụ
thuộc lập luận về Baseline. F6 không có bằng chứng nhiều seed nào. F8–F10 là về luận điểm chính.

| # | Dự đoán | Lập luận | Quyết định bởi |
|---|---|---|---|
| F1 | **H2 rõ rệt:** d̄_toàn bộ(`personalized`, `baseline`) > 0.02 | hàng người dùng của Baseline gộp trung bình trên 604 client nên mỗi lượt chỉ đổi w_u ≈ 1/600 cập nhật cục bộ với người dùng có số mục trung bình (tinh chỉnh mục 2.3); Giai đoạn 0: bảng người dùng của Baseline đã trích dẫn vẫn ở thang khởi tạo (E5) → Baseline gần mức phổ biến. Vector riêng của Personalized nhận đủ cập nhật; B2 (Personalized ngoài lưới) đạt test 0.3111 so với ItemPop 0.2397. Ngưỡng 0.02 (thay vì khoảng 0.07 của B2) chừa chỗ cho rủi ro đã nêu ở D5/D7 của tinh chỉnh: ở lr và K lớn Baseline học được người dùng dense (48% số người dùng) | `COMPARISONS.csv`, dòng H2 toàn bộ, `mean_diff_ndcg` |
| F2 | **Trên mức phổ biến:** d̄_toàn bộ(m, ItemPop) > 0 với m ∈ {`personalized`, `pfedrec`, `adaptive_sum`}. Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 3/3 thỏa; Sai nếu ≥ 1 ngược; còn lại Không phân biệt | PFedRec tự bù pha loãng bằng tốc độ học bảng phim; run `ef41ab` (giao thức cũ, C = 0.1, cấu hình bài báo) đạt 0.3352 ở vòng 100 so với ItemPop cũ 0.2400 (E4). Personalized: B2 +0.071 trên ItemPop. `adaptive_sum` có đường CF của Personalized (pha với prototype) cộng mạng riêng, với lr, K đã tinh chỉnh. Rủi ro thật cho `adaptive_sum`: run Adaptive đã trích dẫn dưới ItemPop (0.2144 so với 0.2400), dù do lỗi tối ưu. Không dự đoán cho `baseline` (F3) và `adaptive_module` | `COMPARISONS.csv`, ba dòng sàn, `mean_diff_ndcg` |
| F3 | **Baseline ở gần mức phổ biến:** \|S̄_toàn bộ(`baseline`) − IP_T\| ≤ 0.03. Đúng nếu ≤ 0.029; Sai nếu > 0.031 | như F1; cùng lập luận với D7 của tinh chỉnh, nay trên mục test qua ba seed | `COMPARISONS.csv`, dòng sàn `baseline` |
| F4 | **Test thấp hơn validation:** V̄_toàn bộ(m) − S̄_toàn bộ(m) > 0 cho cả năm cấu hình (trung bình qua seed của cùng các lần chạy). Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 5/5 thỏa; Sai nếu ≥ 1 ngược | (i) tính chất của mục giữ lại: ItemPop 0.2496 trên validation, 0.2397 trên test (−0.0099); mục test là tương tác mới nhất, và khi thời điểm bằng nhau phim có chỉ số lớn nhất bị giữ lại (mới hơn, ít phổ biến hơn; thiết kế mục 6); (ii) B2: 0.3343 → 0.3111 và 0.2347 → 0.2209; (iii) siêu tham số được chọn trên chính các mục validation này (mục 7.9) | `MAIN_TABLE.csv`, `target` valid và test, nhóm toàn bộ, `ndcg10`, `mean_over_seeds` |
| F5 | **Sửa khởi tạo fusion không làm Adaptive kém đi:** S̄_toàn bộ(`adaptive_sum`) − S̄_toàn bộ(`adaptive_module`) > −0.003. Đúng nếu > −0.002; Sai nếu < −0.004 | như D4a của tinh chỉnh (cùng ngưỡng): khởi tạo `sum` bỏ được các client đẩy bảng phim ngược chiều (49.8% người dùng có trọng số CF âm ở seed 7 với `module`); lớp fusion vẫn học được; ở lr đã tinh chỉnh dấu có thể đổi sớm nên khác biệt có thể biến mất, vì vậy ngưỡng cho phép "không khác" | `COMPARISONS.csv`, dòng mô tả `adaptive_sum` − `adaptive_module`, toàn bộ |
| F6 | **Ổn định qua seed:** độ lệch chuẩn qua ba seed (ddof = 1) của NDCG@10 toàn bộ trên mục test < 0.01 cho cả năm cấu hình. Đúng nếu cả năm < 0.009; Sai nếu ít nhất một > 0.011; cấu hình có < 3 seed hợp lệ → Không phân biệt cho cả dự đoán trừ khi đã có một cấu hình > 0.011 | mỗi trung bình theo seed lấy trên 6040 người dùng với cùng danh sách; seed chỉ đổi khởi tạo, thứ tự client, dropout và mẫu âm. Bằng chứng duy nhất: B2 và B3 chỉ khác hạt giống dropout, chênh 0.00009 (tinh chỉnh mục 6). SE 0.004 của một trung bình là biến thiên giữa người dùng, một đại lượng khác. Rủi ro: cấu hình chọn ở biên lr có thể không ổn định giữa các seed | `MAIN_TABLE.csv`, test, toàn bộ, `ndcg10`, `sd_over_seeds` |
| F7 | **Sparse cao hơn dense:** S̄_sparse(m) − S̄_dense(m) > 0 cho cả năm cấu hình. Từng cấu hình: > +0.001 → thỏa; < −0.001 → ngược. Đúng nếu 5/5 thỏa; Sai nếu ≥ 1 ngược | mục giữ lại của người dùng sparse thường là phim phổ biến, mà mọi phương pháp chấm cao qua bias phim và bảng phim chung; của người dùng dense thường là phim ít người xem. ItemPop trên validation: sparse 0.3009, dense 0.2173; B3 (validation): 0.2763 / 0.2046; B2 trên test (E3): 0.2638 / 0.1943 và 0.3643 / 0.2664 | `MAIN_TABLE.csv`, test, sparse và dense, `ndcg10` |
| F8 | **H1 không được ủng hộ:** phán định H1 toàn thể (mục 7.2) ≠ "được ủng hộ". Đúng nếu là "bị bác bỏ", "không phân định" hoặc "không được ủng hộ — Adaptive phân kỳ"; Sai nếu "được ủng hộ" (không có Không phân biệt) | (1) với α học được tắt, α cố định trong [0.1, 0.95] theo luật, nên điểm CF của Adaptive dùng p_hiệu dụng = α·p_riêng + (1 − α)·p_chung: phần riêng của người dùng bị co về prototype quần thể (α trung vị 0.457) và Adaptive không thể tái tạo đúng điểm của Personalized; (2) ở lượt tham gia đầu tiên khi đã có prototype, vector riêng không đổi (α = 0) và vector chưa huấn luyện được gửi lên prototype với trọng số đầy đủ (thiết kế mục 8): khoảng một trong mười lượt của mỗi người dùng mất cho vector riêng; (3) mạng riêng 197 633 tham số chỉ học từ khoảng 164 mục của chính người dùng (18–28 với sparse) qua khoảng 10 × K lượt; (4) bằng chứng: các run đã trích dẫn có Adaptive dưới Personalized và PFedRec (0.2144 / 0.2275 / 0.3447, E4); từ đó đến nay chỉ khởi tạo fusion được sửa, không có gì cho thấy thứ tự sẽ đổi; PFedRec được tinh chỉnh với cùng ngân sách. **Ba kịch bản (ghi nhận, không phải phán định)** theo d̄_toàn bộ(`adaptive_sum`, `personalized`): A "ngang Personalized" \|d̄\| ≤ 0.005; B "thua Personalized" d̄ < −0.005; C "hơn Personalized" d̄ > 0.005. Kỳ vọng: A hoặc B. Đại lượng phân biệt: d̄ và khoảng 95% của nó | `RESULT.md` bảng 5 (phán định H1 toàn thể); `COMPARISONS.csv`, dòng H1 `personalized` toàn bộ (kịch bản) |
| F9 | **Adaptive hơn Baseline:** so sánh H1 `adaptive_sum` − `baseline` trên toàn bộ người dùng là "được ủng hộ". Đúng nếu "được ủng hộ"; Sai nếu "bị bác bỏ"; Không phân biệt nếu "không phân biệt" hoặc "không hợp lệ" | Baseline gần mức phổ biến (F3); `adaptive_sum` có vector và mạng riêng nhận đủ cập nhật cục bộ và một bảng phim chung học được; F2 kỳ vọng nó trên ItemPop | `COMPARISONS.csv`, dòng H1 `baseline` toàn bộ, `verdict` |
| F10 | **Cơ chế cho người dùng sparse (tương đối):** d̄_sparse(`adaptive_sum`, `personalized`) − d̄_dense(`adaptive_sum`, `personalized`) > 0. Đúng nếu > +0.001; Sai nếu < −0.001 | α theo nhóm (mục 2.1): sparse trung bình 0.230, dense 0.666, nên với người dùng sparse điểm CF dùng phần lớn (khoảng 77%) prototype quần thể — sở thích của quần thể, gần với độ phổ biến, vốn mạnh nhất ở người dùng sparse (ItemPop validation 0.3009 so với 0.2173); người dùng dense giữ phần lớn vector riêng. Vị trí tương đối của Adaptive vì vậy phải tốt hơn ở sparse so với dense, dù H1 có được ủng hộ hay không. Nếu F10 Sai, cơ chế mà luận văn dựa vào cho người dùng sparse không cho thấy cả một hiệu ứng tương đối, ngay ở nơi nó phải mạnh nhất. SE của đại lượng này khoảng 0.01 (một seed: sparse 0.0100, dense 0.0047; mục 6), nên "Đúng" không có nghĩa là có ý nghĩa thống kê; SE được ghi kèm | `COMPARISONS.csv`, dòng H1 `personalized` sparse và dòng mô tả `personalized` dense, `mean_diff_ndcg` |

## 10. Chẩn đoán ngoài các ô (mô tả; không bao giờ là đại lượng quyết định)

- **Đường học.** Với mỗi cấu hình và seed, ở vòng 5, 10, …, 100: NDCG@10 và HR@10 validation trung bình trên các client của vòng
  (`in_loop`), cạnh NDCG@10 và HR@10 validation của **ItemPop trên đúng các client đó** (điểm phổ biến của mẫu vòng, thiết kế Giai
  đoạn 5), và loss huấn luyện mỗi vòng. Với một seed, mẫu client của mọi cấu hình giống nhau, nên cột ItemPop giống nhau giữa các
  cấu hình. Cột test trong vòng lặp không được chép, không được vẽ.
- **Số validation của cùng các lần chạy:** bảng như bảng chính, cho F4 và mô tả (mục 7.9).
- **Theo seed:** mọi ô của bảng chính ở từng seed.
- **`adaptive_sum` − `adaptive_module`:** bốn nhóm, như mục 7.1 nhưng không có phán định.
- Không phân tích nào khác (ví dụ α theo người dùng, phân rã điểm CF / mạng riêng, trạng thái chung theo vòng) nếu không có
  một đăng ký riêng; mọi chẩn đoán thêm cần tác giả (và GVHD nếu vào luận văn) duyệt.

## 11. Đầu ra

Mọi đường dẫn dưới `results/federated_v2/final_runs/`.

| Tệp | Nội dung | Ở đâu |
|---|---|---|
| `README.md`, `RESULT.md` | bản này; mẫu kết quả | commit |
| `PLAN.json` | (P1) `selected_file`, `selected_sha256`, `selected_commit`, `tuning_registered_commit` (`5a91cac…`), `itempop_valid`, `runs`: 15 mục {`index`, `configuration`, `method`, `seed`, `item_aggregation`, `settings`, `hparams`, `flags` {`edge`, `axes`, `above_itempop`}, `flower_run_config`, `lean_command`, `results_dir`, `tuning_wall_clock_seconds`, `expected_minutes`, `timeout_seconds`}, `extension_sides`, `selection_on_edge` | commit |
| `GATE_WORKSTATION/{default,adaptive_sum,rowwise}/GATE.json` và `…/{lean,flower}/…/results.json` | ba cổng tương đương trên máy trạm (K4); các `results.json` cho biết máy và commit; `per_user.csv` của cổng chỉ ở máy trạm | commit |
| `runs/<c>/seed<S>/flower/<method>/<run_id>/results.json`, `per_user.csv`, `per_user.csv.meta.json` | lần chạy Flower: `results.json` schema 2 (như tinh chỉnh mục 11, thêm `environment.flwr_version`, `ray_version`, `transport`); `per_user.csv` 8 cột (mục K7), ≈ 0.26 MB; `results.json` ≈ 0.72 MB | commit |
| `runs/<c>/seed<S>/flower/<method>/<run_id>/global_state_round_XXX.pt`, `server_state_round_XXX.npz` | trạng thái chung mỗi vòng (mục 12) | máy trạm, rồi lưu trữ (git bỏ qua `*.pt`; wrapper không bao giờ thêm `*.npz`) |
| `runs/<c>/seed<S>/lean/results.json`, `per_user.csv.meta.json` | lần chạy lean đối chiếu; `per_user.csv` của lean chỉ commit khi **không** trùng (sha256 của nó luôn có trong `CROSSCHECK.json`) | commit |
| `runs/<c>/seed<S>/CROSSCHECK.json` | (P4) đầu ra của `compare` + sha256 của hai `per_user.csv` + đường dẫn hai thư mục | commit |
| `runs/<c>/seed<S>/RUN.json` | (P3) `configuration`, `seed`, `index`, `attempts` [{`start`, `end`, `exit_code`, `timed_out`, `results_status`, `run_dir`, `private_dir`, `free_gb_before`, `free_gb_after`}], `lean` {…}, `classification` (a–e), `crosscheck_identical`, `private_state` {`action`, `archive_path`, `manifest_sha256`, `files`, `bytes`}, `host` | commit |
| `runs/<c>/seed<S>/*.log` | nhật ký Flower, lean, wrapper (ghi nối tiếp) | máy trạm |
| `runs/RUNS_SHA256.txt` | sha256 của mọi tệp đã commit dưới `runs/` | commit |
| `analysis/MAIN_TABLE.csv` | (P5) cột `configuration, method, target, group, metric, n_users, valid_seeds, value_seed42, value_seed43, value_seed44, mean_over_seeds, sd_over_seeds, label`; `target` ∈ {test, valid}, `group` ∈ {all, sparse, medium, dense}, `metric` ∈ {ndcg10, hr10, mrr}; dòng ItemPop có `configuration = itempop` (ba giá trị bằng nhau, độ lệch chuẩn 0); `label` = "lean (thiết kế mục 9)" hoặc rỗng | commit |
| `analysis/COMPARISONS.csv` | (P5) cột `family, comparison, a, b, group, n, binding, mean_diff_ndcg, ci95_ndcg_low, ci95_ndcg_high, mean_diff_hr, ci95_hr_low, ci95_hr_high, mean_diff_mrr, ci95_mrr_low, ci95_mrr_high, n_nonzero, w_plus, w_minus, rank_biserial_r, p_greater, p_less, p_two_sided, p_pratt_greater, holm_family_size, holm_greater, holm_less, holm_two_sided, d_seed42, d_seed43, d_seed44, t_over_seeds, p_t_over_seeds, verdict`; `family` ∈ {H1, H2, H2_group, floor, floor_group, descriptive} | commit |
| `analysis/PER_USER_MEAN.csv.gz` | (P5) `user_idx, user_group`, ItemPop (`itempop_test_rank`, `itempop_test_ndcg10`, `itempop_test_hr10`, `itempop_valid_rank`, …) và với mỗi cấu hình s(m, u) cho NDCG@10, HR@10, MRR trên test và validation | commit |
| `analysis/LEARNING_CURVES.csv` | (P5) `configuration, seed, round, train_loss, n, valid_ndcg10, valid_hr10, itempop_valid_ndcg10, itempop_valid_hr10` (100 dòng mỗi lần chạy; cột trong vòng lặp trống ở vòng không chấm) | commit |
| `analysis/ANALYSIS.json` | (P5) `tool_sha256`, `tool_commit`, `gate_stats_sha256`, phiên bản scipy / numpy, sha256 của mọi tệp đầu vào, ItemPop (test và validation, toàn bộ và theo nhóm), phân loại 15 mục, phán định (H1 từng so sánh và toàn thể, H2, sàn), đại lượng của F1–F10 | commit |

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

Cộng ba cổng tương đương (ngắn: theo sổ ghi Flower, Personalized 3 vòng × 120 client mất 70 s kể cả khởi động trên laptop) và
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

Mỗi seed: trạng thái chung ≈ 591 MB, trạng thái riêng ≈ 9.63 GB; ba seed: ≈ 1.77 GB và ≈ 28.9 GB nếu giữ hết. Trong lúc chạy, trên
NVMe chỉ cần chỗ cho mục đang chạy (Adaptive ≈ 4.9 GB) nếu bước lưu trữ (mục 14.5 bước 8) được làm sau mỗi mục. Tệp commit: ≈
1.7 MB mỗi mục (Flower `results.json` + `per_user.csv` + lean `results.json` + JSON nhỏ), ≈ 25 MB cho 15 mục, cộng `analysis/`
(≈ 1 MB). Nhật ký của máy trạm và kích thước thật được ghi vào `RESULT.md`.

## 13. Quyết định của người thực hiện (minh bạch)

### 13.1. Khác với văn bản của thiết kế, bản giao việc, hay các tệp khác

| # | Văn bản | Ở đây | Hệ quả |
|---|---|---|---|
| Q1 | Thiết kế Giai đoạn 4: "Twelve runs: Baseline, Personalized, PFedRec, Adaptive … seeds 42, 43, 44" | 15 lần chạy (5 cấu hình × 3 seed), theo phương án (c) và tinh chỉnh mục 1 | H1 chỉ trên `adaptive_sum`; `adaptive_module` là dòng mô tả |
| Q2 | Thiết kế mục 12.3: "the cross-check run with the lean runner on the laptop"; thiết kế Giai đoạn 2 (điều kiện bàn giao): "a lean cross-check of every final run (byte-identical per-user table on the workstation)" | đối chiếu trên **máy trạm**, cùng máy với lần chạy Flower | trùng từng byte chỉ kiểm được trên cùng máy và cùng bộ thư viện; laptop không tạo ra số nào của các lần chạy cuối |
| Q3 | Thiết kế mục 9: cửa sổ GPU đến 29/12/2026, dự phòng lean cho seed 43, 44 khi không đủ giờ GPU; Giai đoạn 4 "Flower, workstation" | ứng dụng chỉ dùng CPU, cửa sổ GPU không ràng buộc; cả 15 lần chạy là Flower; dự phòng lean chỉ dùng cho hủy do hạ tầng lặp lại ở seed 43, 44 (mục 7.5) | câu hỏi mở 6 |
| Q4 | Thiết kế Giai đoạn 1.5: "in-loop validation and test metrics of the sampled clients" | máy chủ chấm cả hai danh sách trong vòng lặp (`targets="both"`), nhưng cột test trong vòng lặp không được báo cáo, không được dùng; W&B có hiển thị chúng (P2) | không có "vòng tốt nhất" nào có thể được đọc ra từ bảng của luận văn |
| Q5 | Thiết kế mục 10: "Sanity floor: every method is above ItemPop" | kiểm hai phía, Holm trên năm, ba kết quả (trên / dưới / không phân biệt) | một cấu hình ở dưới hoặc ngang ItemPop được báo cáo đúng như vậy |
| Q6 | Thiết kế mục 10: "the registration states the test and the threshold" | ba điều kiện (p sau Holm, khoảng bootstrap, dấu ở ba seed); **không** có ngưỡng hiệu tối thiểu | câu hỏi mở 1–3 |
| Q7 | Bản giao việc: "Launch wrapper for one final run" | **một** wrapper hàng đợi chạy 15 mục theo thứ tự, mỗi mục cùng một thủ tục; khởi động lại được | `scripts/remote/start_run.sh` không truyền tham số cho wrapper (`start_run.sh <wrapper.sh> [tmux-name]`), nên 15 wrapper riêng hoặc biến môi trường qua tmux đều kém tin cậy hơn; thứ tự và "một liên kết một lúc" do wrapper bảo đảm |
| Q8 | `federated-v2/claude.md`: "a selected configuration never diverges, so the final runs are not affected" | không giả định: chọn ở seed 7 không bảo đảm hội tụ ở seed 42–44; phân loại (b) dựa vào lần chạy lean (mục 3) | trên Flower một phân kỳ trông như một lần hủy; lean phân biệt hai trường hợp |
| Q9 | Tinh chỉnh mục 9: "Nếu D1, D3 hoặc D7 Sai: lập luận … phải được viết lại trước khi đăng ký các lần chạy cuối" | đăng ký **trước** bảng tinh chỉnh (theo bản giao việc); nếu D1, D3 hoặc D7 Sai, một dòng ở mục 15 ghi lại; F1, F3 và các quy tắc không đổi | F1, F3 có thể Sai vì chính lý do đó; điều này được biết trước |
| Q10 | Thiết kế Giai đoạn 1.5: "the global state of every round on the workstation" | `save-states="all"` cho Flower (≈ 1.77 GB cho 15 lần chạy); lean `none` | trạng thái chung theo vòng có sẵn cho phân tích sau (thiết kế mục 3), không dùng ở đây |
| Q11 | `CLAUDE.md`: "Log per-round metrics to CSV + console + W&B" | console và W&B trực tiếp; CSV theo vòng (`LEARNING_CURVES.csv`) dựng sau từ `results.json` | cùng nội dung; không cần sửa ứng dụng |
| Q12 | `CLAUDE.md`: "Also report `hit_rate@10`, `mrr`" (không định nghĩa MRR) | MRR = trung bình 1 / hạng trên 100 ứng viên, không ngưỡng cắt | không so được trực tiếp với một MRR có ngưỡng cắt |
| Q13 | Thiết kế Giai đoạn 4: "all four methods at seed 42 first" | trong một seed, thứ tự của `GRID.json`: baseline, personalized, pfedrec, adaptive_sum, adaptive_module | — |
| Q14 | Thiết kế mục 6: ItemPop test "to be re-produced with the results package before it is cited" | K14: tái lập bằng công cụ phân tích, phải khớp 0.2397 / 0.4444 | số theo nhóm của ItemPop trên test lần đầu được tính bởi công cụ, sau 15 lần chạy |
| Q15 | Bản giao việc: "number of never-sampled users per seed reported (they are scored with their initial private state)" | đã tính: 0 ở cả ba seed; K9 kiểm `never_sampled_users = []` | tính chất được khai báo nhưng không ảnh hưởng ba seed này |
| Q16 | Bản giao việc: H2 "same three conditions, a family of its own" | phán định ràng buộc là một so sánh (họ một phần tử, p thô); theo nhóm Holm trên ba, báo cáo | — |
| Q17 | Phần ghi W&B đang xây (cây làm việc, chưa commit): thông báo cuối và đường cong hiển thị số test | giữ; quy tắc 7.10 làm cho việc thấy số không đổi được gì | câu hỏi mở 8 |
| Q18 | `scripts/remote/finish_run.sh` chỉ biết bố cục `results/federated/<module>/<run_id>/` | bước commit và lưu trữ của v2 nằm trong wrapper (P3, P6) | — |
| Q19 | Wrapper tinh chỉnh (dòng 166): đẩy kết quả lên nhánh; nếu nhánh đã đi tiếp, lần đẩy thất bại | không đẩy commit đăng ký lên `feat/clean-retraining-campaign` trước khi kết quả tinh chỉnh được đẩy (hoặc đẩy lên nhánh riêng) | câu hỏi mở 9; K0 không phụ thuộc lựa chọn này |

### 13.2. Câu hỏi mở cho tác giả (trả lời trước lần chạy đầu tiên; câu trả lời ghi vào mục 15)

1. **Ngưỡng hiệu tối thiểu:** "hơn" có cần nhiều hơn một hiệu dương có ý nghĩa (ví dụ d̄ > 0.005), hay giữ như đăng ký (không
   ngưỡng)?
2. **Điều kiện (iii)** (dấu cùng chiều ở ba seed) có được giữ không? Bỏ nó làm phán định chỉ dựa vào biến thiên giữa người dùng.
3. **H1 trên người dùng sparse** có nên là một giả thuyết riêng (họ Holm riêng, phán định riêng) thay vì một phần của phép hội sáu
   so sánh?
4. **Mức và số phía:** giữ một phía 0.05 cho mỗi chiều (hai họ Holm), hay hai phía 0.05 (tương đương 0.025 mỗi chiều)?
5. **Đối thủ phân kỳ:** một đối thủ phân kỳ ở một seed có nên được tính là Adaptive thắng so sánh đó, thay vì "không hợp lệ"?
6. **Dự phòng lean cho seed 43, 44** (thiết kế mục 9) sau 3 lần Flower bị hủy do hạ tầng: giữ, hay bỏ (khi đó cấu hình thiếu seed)?
7. **Trạng thái riêng và trạng thái chung theo vòng** sau kiểm toán: lưu trữ sang HDD (mặc định đăng ký; ≈ 31 GB tổng, ổ HDD có đủ
   chỗ không?) hay xóa?
8. **Số test trên W&B và trong thông báo** trước khi đủ 15 lần chạy: giữ (mặc định) hay ẩn đến khi xong?
9. **Commit và đẩy bản đăng ký:** đẩy ngay lên một nhánh riêng (khuyến nghị: có dấu thời gian của remote, không chặn lần đẩy của
   wrapper tinh chỉnh), hay commit trên laptop và chỉ đẩy sau khi kết quả tinh chỉnh đã lên nhánh?
10. **GVHD:** có báo cô trước các lần chạy không? (Quyết định 30/11/2026 của cô vẫn có hiệu lực.)
11. **Head của PFedRec so với code chính thức** (tinh chỉnh mục 2.6, chưa kiểm trên laptop): kiểm trên máy trạm trước khi viết
    phần luận văn liên quan — không ảnh hưởng các lần chạy.
12. **Thời gian:** 12–70 giờ (ước lượng theo laptop) và thời gian chờ mỗi lần chạy max(24 giờ, 3 × dự kiến) có chấp nhận được trên
    máy trạm dùng chung không?

## 14. Kế hoạch chạy

### 14.1. Điều kiện tiên quyết (chưa có trừ khi ghi khác; README chạy được như đã viết khi tất cả xong)

| # | Điều kiện | Kiểm bằng (kiểm thử phải qua) | Trạng thái |
|---|---|---|---|
| P0 | README qua vòng phản biện (methodology-critic + numbers-auditor); phát hiện sửa tại chỗ, một dòng ở mục 15; README và `RESULT.md` được commit **trước** khi bảng tinh chỉnh về (K0), theo câu hỏi mở 9 | dòng nhật ký; K0 | chưa làm |
| P1 | `scripts/thesis/v2_final.py plan --selected results/federated_v2/tuning_seed7/runs/SELECTED.json --table results/federated_v2/tuning_seed7/runs/TUNING_TABLE.csv --out results/federated_v2/final_runs/PLAN.json` | kiểm thử trên `SELECTED.json` tổng hợp: 15 mục đúng thứ tự mục 4; `parse_overrides(hparams.split()) == settings` với mọi mục; `item_aggregation`, cờ, `wall_clock_seconds` chép đúng; chạy hai lần cho tệp trùng từng byte; từ chối một `SELECTED.json` thiếu cấu hình, có cấu hình lạ, hoặc chưa được commit trong HEAD; lệnh Flower và lean dựng ra khớp mục 3 (so chuỗi) | chưa có |
| P2 | Phần ghi W&B và thông báo cuối lần chạy của `federated-v2` (khóa `wandb-enabled`, `wandb-project` = `federated-cf-protocol-v2`, `wandb-entity`, `wandb-run-name`) | kiểm thử của ứng dụng: bảng theo người dùng giống hệt khi bật và tắt ghi; một lỗi W&B sau khi mở không làm mất lần chạy; cổng tương đương qua sau thay đổi | **đã xây trong cây làm việc, chưa commit** (sổ ghi Flower: 51 kiểm thử của `federated-v2` qua; `gate_after_wandb_195524` qua); phải được commit trước `REG_RUN` |
| P3 | Wrapper `.bug-investigation/run_v2_final_runs.sh` (mục 14.5) | chạy thử trên bundle tổng hợp (`unpinned=true`, 2 vòng, 2 mục): Flower + lean + đối chiếu + danh sách tệp commit; `flwr` giả trả mã 0 mà không có `results.json` → mục bị phân loại hủy, không phải thành công; lean `invalid_nonfinite` + Flower bị hủy → (b), không chạy lại; Flower bị hủy + lean `ok` → chạy lại với `run_id` mới, tối đa 3 lần; từ chối khởi động khi `PLAN.json` chưa commit, khi `CODE_PATHS` / `federated-v2` / wrapper / công cụ khác `REG_RUN` hoặc có thay đổi chưa commit, khi thiếu `GATE_WORKSTATION/*/GATE.json` của máy này; bỏ qua mục đã có `RUN.json` đã commit; chỉ commit các tệp nhỏ đã liệt kê (không `*.pt`, không `*.npz`); ghi dung lượng trống và thư mục trạng thái riêng vào `RUN.json`; từ chối một mục Adaptive khi còn < 10 GB | chưa có |
| P4 | `v2_final.py crosscheck --flower <dir> --lean <dir> --out <R>/CROSSCHECK.json` (dùng `v2_equivalence_gate.compare`) | hai thư mục giống nhau → `identical = true`; đổi một byte trong `per_user.csv` → false; `hparams` khác → false; ghi sha256 của hai `per_user.csv` | chưa có |
| P5 | `v2_final.py analyse --plan results/federated_v2/final_runs/PLAN.json --runs results/federated_v2/final_runs/runs --out results/federated_v2/final_runs/analysis` | trên bảng theo người dùng tổng hợp: từ chối bảng của bundle khác, của cấu hình khác PLAN, bảng thiếu người dùng hay trùng người dùng; seed thiếu hoặc phân kỳ → "không hợp lệ" theo mục 7.5, không tính; A = X + 0.05 mọi người dùng → "được ủng hộ"; A = X − 0.05 → "bị bác bỏ"; A = X → "không phân biệt"; một seed có dấu ngược → "không phân biệt" (điều kiện iii); kích thước họ Holm 6 / 1 / 3 / 5, `None` → 1.0; MRR = trung bình 1 / hạng; độ lệch chuẩn ddof = 1; các hàm thống kê được nhập từ `gate_stats.py` (kiểm bằng monkeypatch); ItemPop tái lập được so với 0.2397 / 0.4444 (K14); cột ItemPop của đường học = trung bình ItemPop trên đúng các client của vòng | chưa có |
| P6 | Bước lưu trữ trạng thái riêng và trạng thái chung (trong wrapper) | trên thư mục tổng hợp: chép sang đích, kiểm manifest sha256 từng tệp, chỉ sau đó thay bản gốc bằng liên kết; một tệp sai → không xóa gì, in `[CHECK]` | chưa có |
| P7 | Cổng tương đương trên máy trạm (mục 14.3) | ba `GATE.json` có `passed = true` | công cụ có sẵn; chưa chạy trên máy trạm |
| P8 | Tinh chỉnh xong (K1); `PLAN.json` được dựng (P1) và commit — commit này là `REG_RUN` | K1, K2 | chưa |

### 14.2. Tiền kiểm trên laptop tại `REG_RUN`

```bash
REPO=$(git rev-parse --show-toplevel)
for m in federated-baseline-cf federated-personalized-cf federated-pfedrec federated-adaptive-personalized-cf; do
  (cd "$REPO/$m" && FEDREC_SKIP_SLOW=1 PYTHONPATH="$REPO/scripts/foundation:$REPO/$m" \
     python -m pytest tests/test_v2_method.py -q -p no:cacheprovider) || echo "FAIL: $m"
done
(cd "$REPO/scripts/foundation" && python -m pytest tests/test_v2_server.py tests/test_v2_tuning.py -q -p no:cacheprovider) || echo "FAIL: runner"
(cd "$REPO/federated-v2" && PYTHONPATH="$REPO/scripts/foundation:$REPO/federated-v2" python -m pytest tests -q -p no:cacheprovider) || echo "FAIL: federated-v2"
# kiểm thử của v2_final.py (P1, P4, P5) — đường dẫn do người xây công cụ ghi vào mục 15
git diff --quiet 5a91cac REG_RUN -- scripts/foundation/fedrec_foundation federated-baseline-cf/federated_baseline_cf \
  federated-personalized-cf/federated_personalized_cf federated-pfedrec/federated_pfedrec \
  federated-adaptive-personalized-cf/federated_adaptive_personalized_cf data/derived_v2 && echo "K3 ok"
python scripts/thesis/v2_final.py plan --selected results/federated_v2/tuning_seed7/runs/SELECTED.json \
  --table results/federated_v2/tuning_seed7/runs/TUNING_TABLE.csv --out /tmp/PLAN.check.json \
  && cmp /tmp/PLAN.check.json results/federated_v2/final_runs/PLAN.json && echo "K2 ok"
```

Số kiểm thử qua được ghi vào `RESULT.md` (bảng 0).

### 14.3. Trên máy trạm, trước mục 1: cổng tương đương (K4)

Tại `REG_RUN`, cùng máy sẽ chạy 15 mục, không có liên kết nào khác đang chạy:

```bash
G=results/federated_v2/final_runs/GATE_WORKSTATION
python scripts/thesis/v2_equivalence_gate.py --out $G/default
python scripts/thesis/v2_equivalence_gate.py --out $G/adaptive_sum --methods adaptive --set fusion_init=sum
python scripts/thesis/v2_equivalence_gate.py --out $G/rowwise --item-aggregation rowwise --set local_epochs=2 --set lr=0.05
```

(mặc định: seed 38, 3 vòng, 2% client, `min_repeats` 5; chỉ validation. Lần thứ hai phủ biến thể chính, lần thứ ba dùng thiết lập
của cổng `rowwise` đã qua trên laptop (gộp theo hàng, K = 2, lr 0.05), nay ở seed mặc định 38. `GATE.json` và các `results.json`
của cổng được commit; wrapper từ chối khởi động nếu thiếu một tệp, nếu một tệp có `passed = false`, hoặc nếu `environment.hostname`
của các lần chạy cổng khác máy đang chạy.)

### 14.4. Khởi động

`scripts/remote/start_run.sh .bug-investigation/run_v2_final_runs.sh v2final` (quy trình `/train-remote`; `MIN_FREE_GB` mặc định
40 của `start_run.sh` giữ nguyên). Một wrapper chạy cả hàng đợi; khởi động lại cùng lệnh sẽ tiếp tục từ mục chưa xong.

### 14.5. Các bước của wrapper (yêu cầu cho P3; `F=results/federated_v2/final_runs`)

0. **Tiền kiểm (một lần):** có `PLAN.json`, `README.md`; `REG_RUN` = `git log -1 --format=%H -- $F/PLAN.json` (chưa commit →
   dừng). Dừng nếu `git diff REG_RUN HEAD` khác rỗng, hoặc có thay đổi chưa commit, trên `CODE_PATHS`, `federated-v2/`,
   `scripts/thesis/v2_final.py`, `scripts/thesis/v2_equivalence_gate.py`, `scripts/thesis/gate_stats.py`, wrapper hoặc `PLAN.json`.
   Dừng nếu `git diff --quiet 5a91cac REG_RUN -- CODE_PATHS` sai (K3). Bundle ghim nạp được; `flwr`, `ray`, `torch`, `numpy`,
   `pandas`, `wandb` nhập được và W&B đã đăng nhập; ba `GATE_WORKSTATION/*/GATE.json` đã commit, `passed = true`, và
   `environment.hostname` của các lần chạy cổng là máy này (K4). Khóa `flock` trên `$F/runs/.lock`. In HEAD, `REG_RUN`, máy, phiên bản thư viện, số lõi, bộ nhớ, dung lượng trống, thời gian
   dự kiến (tổng `expected_minutes` của các mục chưa xong).
1. Với mỗi mục theo thứ tự của `PLAN.json`: bỏ qua nếu `$R/RUN.json` đã commit.
2. Ghi dung lượng trống của hệ tệp chứa trạng thái riêng; dừng nếu dưới ngưỡng (K13).
3. Khởi động lần chạy lean ở nền (bỏ qua nếu `$R/lean/results.json` đã có).
4. Chạy Flower dưới `timeout <T>` (mục 3); tìm thư mục `run_id` mới duy nhất dưới `$R/flower/<m>/`; thành công **chỉ** khi
   `results.json` có `status == "ok"`.
5. Chờ lean; phân loại (a)–(e) (mục 3); chạy lại theo quy tắc (tối đa 3 lần thử mỗi đường); (d) hoặc hết số lần thử → in
   `[CHECK]`, ghi `RUN.json`, commit, dừng hàng đợi.
6. `v2_final.py crosscheck` → `$R/CROSSCHECK.json`.
7. Ghi `$R/RUN.json`; cập nhật `$F/runs/RUNS_SHA256.txt`; commit **chỉ** các tệp nhỏ của mục 11 với thông điệp `chore(results):
   protocol v2 final run <c> seed <S>`; đẩy lên nhánh (laptop không đẩy lên nhánh này trong suốt hàng đợi).
8. Lưu trữ (mặc định đăng ký, câu hỏi mở 7): chép thư mục trạng thái riêng và các `global_state_round_*.pt` /
   `server_state_round_*.npz` sang `$ARCHIVE_ROOT/federated_v2/final_runs/<c>/seed<S>/<run_id>/` (`ARCHIVE_ROOT` mặc định
   `/mnt/nfs-data/vinh_dataset/movie-rec`, như `finish_run.sh`), kiểm manifest sha256, rồi thay bản gốc bằng liên kết; ghi vào
   `RUN.json` (commit nhỏ thứ hai). Không bao giờ chép trạng thái của một lần chạy **đang** chạy sang HDD.
9. Sang mục tiếp theo. Một liên kết Flower tại một thời điểm.

### 14.6. Sau khi chạy

1. Laptop: `git pull`.
2. Kiểm K0–K16 (mục 8) từ các tệp đã commit; chạy lại `compare` cho 15 mục từ các tệp đã commit (K12).
3. `python scripts/thesis/v2_final.py analyse --plan $F/PLAN.json --runs $F/runs --out $F/analysis` tại `REG_RUN` (K16).
4. Điền `RESULT.md` (mọi bảng, phán định, F1–F10, câu báo cáo); README: dòng trạng thái thành `ĐÃ CHẠY` và một dòng ở mục 15.
   Rồi chuyển sang phản biện kết quả (methodology-critic + numbers-auditor) trước khi bất kỳ số nào vào báo cáo cho GVHD hay luận
   văn.

### 14.7. Gián đoạn và chạy lại

- Hàng đợi khởi động lại được: mục đã có `RUN.json` đã commit được bỏ qua; lần chạy Flower dở dang giữ thư mục của nó (nhãn
  `aborted` trong `RUN.json`) và trạng thái riêng dở dang được lưu trữ hoặc xóa theo câu hỏi mở 7 sau khi ghi; lần chạy lại có
  `run_id` mới. Lần chạy lean dở dang (không có `results.json`) được đổi tên `lean.aborted.<n>`.
- Mỗi lần khởi động lại được ghi một dòng trong `RESULT.md` (ngày, mục, dòng báo lỗi, lần thử). Nhật ký ghi nối tiếp; nhật ký
  chung của `start_run.sh` bị ghi đè khi khởi động lại, nên dòng báo lỗi được chép trước.
- Không có kết quả nào bị ghi đè: runner từ chối thư mục đã có `results.json`; wrapper từ chối mục đã có `RUN.json` đã commit.

## 15. Nhật ký thay đổi

| Ngày | Phiên bản | Thay đổi | Không đổi |
|---|---|---|---|
| 2026-12-15 | 1.0 | Đăng ký trước, viết khi tinh chỉnh đang chạy và **trước khi bảng tinh chỉnh được thấy**: câu hỏi, đầu vào (số tính lại từ tệp, chỉ đọc; không số test nào của mô hình đã huấn luyện), giao thức và phân loại kết quả một lần chạy, 15 ô, chấm điểm, thống kê, quy tắc H1/H2/sàn, kiểm tra tin cậy K0–K16, dự đoán F1–F10, chẩn đoán, đầu ra, chi phí, quyết định Q1–Q19, câu hỏi mở 1–12, kế hoạch chạy với điều kiện tiên quyết P0–P8; mẫu `RESULT.md`. Siêu tham số là chỗ trống mang tên trường của `SELECTED.json`. Chưa commit, chưa phản biện | — |
