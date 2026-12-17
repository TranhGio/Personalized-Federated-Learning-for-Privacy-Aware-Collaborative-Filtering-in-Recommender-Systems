# Tinh chỉnh siêu tham số trên mục validation — giao thức v2, seed 7 (Giai đoạn 3 của chiến dịch huấn luyện lại)

**Trạng thái: ĐÃ CHẠY.** Phiên bản 1.0 (sau phản biện), ngày 15/12/2026 (đăng ký trước khi chạy; xem mục 15, dòng 2026-12-17).
Commit đăng ký: `5a91cac` (`5a91cac64f4bc2a3af7cdf4bfba4ca2801709d1f`) = commit cuối cùng thay đổi `GRID.json` (wrapper dùng đúng định nghĩa này). README
này, `RESULT.md`, `GRID.json`, công cụ `scripts/thesis/v2_tuning.py` và kiểm thử của nó, wrapper, và các thay đổi chưa
commit của runner (`server.py`, `method.py`, `federated-pfedrec/…/v2_method.py`) được commit cùng nhau; mã commit được
ghi vào mục 15.

**GVHD.** GVHD chưa được báo về chiến dịch huấn luyện lại. Quyết định gần nhất của cô (30/11/2026, phương án (a): giữ bản
luận văn hiện tại, không chạy lại) vẫn có hiệu lực cho đến khi cô quyết định khác. Bảng phụ lục ở mục 7.6 chỉ vào luận văn
nếu cô đồng ý với chiến dịch; cho đến lúc đó mọi kết quả của thí nghiệm này là tài liệu nội bộ.

Nguồn yêu cầu: thiết kế `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`, mục 8, Giai đoạn 3
(nguyên văn: "Lean runner, tuning seed 7, selection by full-population validation NDCG@10 at round 100." — "Same number
of grid points for each of the four methods." — "A configuration that does not beat ItemPop on validation is reported as
such, not hidden."), và quyết định của tác giả ngày 15/12/2026, phương án (c) (thiết kế, mục 8: "both variants are
registered, the corrected initialisation as the primary Adaptive method and the as-cited one as a second row").

Mọi đầu vào, lưới, quy tắc chọn, quy tắc biên, kiểm tra tin cậy và dự đoán dưới đây được ghi **trước khi chạy bất kỳ
điểm lưới nào**. Kết quả chỉ được điền vào `RESULT.md` cùng thư mục (ô không có trong mẫu thì không báo cáo). Khi điểm
lưới đầu tiên bắt đầu chạy, các mục 1–14 bị đóng băng; mọi thay đổi sau đó là một dòng mới ở mục 15 kèm ngày và lý do.

## Tóm tắt (đọc 1 phút)

- **Câu hỏi:** với mỗi cấu hình trong 5 cấu hình (Baseline, Personalized, PFedRec, Adaptive khởi tạo đã sửa — biến thể
  chính, Adaptive như bản đã trích dẫn), điểm lưới nào có NDCG@10 **validation** cao nhất trên **toàn bộ 6040 người dùng
  ở vòng 100**, seed 7? (mục 1)
- **Lưới cố định:** 5 cấu hình × 24 điểm = 120 lần chạy, `GRID.json` sha256 `c7a04454…caf53602`. Ba phương pháp họ BPR:
  K ∈ {1, 4, 16} × lr ∈ {0.005, 0.02, 0.08, 0.32} × quy tắc gộp bảng phim ∈ {`mean`, `rowwise`}. PFedRec: K ∈ {1, 4, 16}
  × lr ∈ {0.025, 0.1, 0.4, 1.6} × lr_eta ∈ {80, 20}, gộp `mean`; chứa cấu hình của bài báo (`k1_lr0.1_eta80`). (mục 4)
- **Quy tắc chọn (ràng buộc):** trong từng cấu hình, điểm hợp lệ có NDCG@10 validation toàn bộ cao nhất ở vòng 100; hòa
  thì lấy điểm đứng trước trong `GRID.json`. Không chọn giữa các cấu hình. (mục 7.1)
- **Quy tắc biên (một lần, chỉ trục lr):** nếu điểm chọn của **bất kỳ** cấu hình nào nằm ở lr thấp nhất (cao nhất), **mọi**
  cấu hình được thêm một mức lr ÷ 4 (× 4) cho mọi điểm ở biên đó (6 điểm mỗi cấu hình mỗi phía, 30 lần chạy mỗi phía);
  chọn lại trên bảng mở rộng; không mở rộng lần hai. Vị trí trên trục K và lr_eta được báo cáo kèm câu cố định. (mục 7.2)
- **Không dùng để:** nói về hiệu năng trên mục test, kiểm định H1/H2, hay so sánh phương pháp như một kết quả.
- **Dự đoán:** D1–D8 (mục 9). **Kiểm tra tin cậy:** T0–T10, hỏng là dừng, không điền ô nào (mục 8).
- **Điểm phân kỳ:** kết thúc là `invalid_nonfinite`, được báo cáo, không bao giờ được chọn hay chạy lại; bước `table` chấp
  nhận nó kể cả khi nó dừng trước vòng 100 (R6, đã làm và có kiểm thử; mục 7.3, 14.1).
- **Chi phí:** khoảng 162 giờ CPU (K = 16 là ngoại suy, chưa đo), GPU = 0. Phương án A (máy trạm, khuyến nghị) hay B
  (laptop, hơn hai ngày) do tác giả chọn và ghi vào mục 15 trước điểm đầu tiên. (mục 12, 14)

---

## 1. Câu hỏi và mục đích

Ký hiệu: V(c, p) là NDCG@10 trên **mục validation** (tương tác mới thứ hai của mỗi người dùng), trung bình trên **toàn bộ
6040 người dùng**, chấm sau **vòng 100** với trạng thái riêng mà mỗi người dùng giữ lúc đó, seed 7, của điểm lưới p
thuộc cấu hình c. V*(c) là V của điểm được chọn.

**Câu hỏi:** với mỗi cấu hình c trong 5 cấu hình của `GRID.json`, điểm p nào cho V(c, p) lớn nhất theo quy tắc mục 7?

**Dùng cho:**
1. cố định siêu tham số (K, lr, quy tắc gộp bảng phim; với PFedRec: K, lr, lr_eta) của từng cấu hình cho các lần chạy
   cuối (Giai đoạn 4: Flower trên máy trạm, seed 42, 43, 44; đăng ký riêng; 5 cấu hình × 3 seed = 15 lần chạy);
2. một bảng phụ lục "tinh chỉnh trên mục validation" (nếu GVHD đồng ý với chiến dịch, xem đầu tệp).

**Không dùng cho:** bất kỳ phát biểu nào về hiệu năng trên mục test; H1 (Adaptive hơn từng phương pháp còn lại) hay H2
(Personalized hơn Baseline) của luận văn; bất kỳ so sánh nào giữa các phương pháp như một kết quả. Các so sánh giữa cấu
hình ở mục 9 chỉ là dự đoán về bảng tinh chỉnh. V*(c) là ước lượng **sau chọn lọc** (lớn nhất trong 24 điểm hoặc hơn, trên
cùng mục validation) nên lạc quan; nó không được trích như hiệu năng của phương pháp.

**Biến thể Adaptive chính (khóa trước khi chạy).** `adaptive_sum` là biến thể Adaptive chính; điều này đã cố định trước
khi chạy và **không đổi** theo bất kỳ kết quả nào của thí nghiệm này (kể cả D4a). Trong các lần chạy cuối, H1 chỉ được
phán định trên `adaptive_sum`; `adaptive_module` là một dòng mô tả (cái giá của khởi tạo như bản đã trích dẫn), không phải
lần kiểm định H1 thứ hai. Mỗi biến thể là một cấu hình riêng với ngân sách 24 điểm; không có lựa chọn "biến thể tốt hơn".

## 2. Đầu vào cố định

Mọi con số trong mục này được tính lại ngày 15/12/2026 bằng đoạn Python chạy ở gốc repo với
`PYTHONPATH=scripts/foundation:scripts`, ở HEAD `730c249` cộng các thay đổi chưa commit của runner nêu ở đầu tệp; nguồn ghi
bên cạnh từng số.

### 2.1. Dữ liệu và danh sách ứng viên

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Bundle | `data/derived_v2/` (5 tệp, đã commit, tổng 5 278 985 byte ≈ 5.3 MB); contract `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd` = `EXPECTED_CONTRACT_SHA256` ghim trong `scripts/foundation/fedrec_foundation/v2/bundle.py` (bundle khác bị từ chối); `split_hash f1c32be3…bd2a7f689` | `load_bundle_v2().index`; kích thước tệp |
| Kích thước | 6040 người dùng, 3706 phim, 988 129 dòng huấn luyện | `split.num_users`, `num_items`, `num_train` |
| Tách dữ liệu | test = tương tác mới nhất, validation = tương tác mới thứ hai, train = phần còn lại; thời điểm bằng nhau phá hòa theo chỉ số phim | thiết kế mục 6, "As built" |
| Danh sách ứng viên validation | mỗi người dùng một danh sách cố định: phim validation + 99 phim âm (`valid_candidates`, 6040 × 100), phim validation ở vị trí ngẫu nhiên có seed (`valid_pos_index`); seed danh sách 20261215; không phụ thuộc vòng, phương pháp hay seed huấn luyện. Danh sách test có trong bundle nhưng **không được chấm** ở thí nghiệm này | `index_v2.json` (`eval_list_seed`, `num_eval_negatives` = 99) |
| Số mục train mỗi người dùng | nhỏ nhất 18, trung vị 94, trung bình 163.6, lớn nhất 2312; 4864 người dùng (80.5%) có ≤ 256 mục, tức **một batch mỗi epoch**; trung bình 1.28 batch mỗi epoch; 127 người dùng có ≥ 769 mục (≥ 4 batch), 40 người dùng có ≥ 1000 mục | `np.diff(split.train_indptr)` |
| Nhóm người dùng (chỉ là nhãn báo cáo) | sparse 809 (13.4% số người dùng; 18–28 mục train, trung vị 22), medium 2322 (29–98, trung vị 53), dense 2909 (99–2312, trung vị 211). Định nghĩa của luận văn: số tương tác không kể mục test (= số mục train + 1), nửa mở [0, 30) / [30, 100) / [100, ∞) | `split.user_group` |
| Thống kê cho α của Adaptive | `n_interactions`, `genre_entropy`, `n_unique_items`, `rating_std` tính từ dòng train v2; 177 người dùng có `n_interactions` < 20 (chịu phạt sparse) | `split.train_user_stats` |

### 2.2. Giao thức chung (giống nhau cho mọi điểm lưới)

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| N, C, R | 6040 client (1 người dùng = 1 client); 604 client mỗi vòng (`int(6040 × 0.1)`), rút không hoàn lại bằng `random.Random(7)` (`server_rng(7)`, cùng cách rút với các run của luận văn cho cùng seed); 100 vòng | `GRID.json`, `server.py`, `rng.py` |
| Gộp | FedAvg: trung bình có trọng số, tích lũy float64 theo thứ tự người dùng tăng dần; không số hạng proximal (μ = 0); không L2 (`weight_decay = 0`) | `aggregate.py`, các `v2_method.py` |
| Đánh giá | sau vòng 100, mọi người dùng được chấm trên danh sách validation với trạng thái riêng đang giữ; không vòng tốt nhất, không khôi phục, không epoch hiệu chuẩn; danh sách test không được chấm (`--targets valid`) | `server.py`, `v2_tuning.py` |
| Đánh giá trong vòng lặp | mỗi 5 vòng, chỉ client của vòng đó, chỉ danh sách validation; **chỉ để chẩn đoán, không bao giờ dùng để chọn** | `GRID.json` (`eval_every` = 5) |
| Seed | 7 cho mọi điểm; chọn client, khởi tạo, thứ tự dữ liệu, mẫu âm huấn luyện, dropout đều suy ra từ (7, người dùng, vòng, mục đích) | `seeding.py`, `rng.py` |
| Lượt tham gia ở seed 7 | **0** người dùng không bao giờ được chọn; mỗi người dùng tham gia ít nhất 1, trung vị 10, trung bình 10.0, nhiều nhất 22 lần; 5.8% tham gia ≤ 5 lần; sau 4 vòng có 2071 người dùng khác nhau đã tham gia. Tổng số mục train của 604 client một vòng: trung bình 98 226 (88 947 – 110 873) | đoạn mã gọi `server_rng(7).sample(range(6040), 604)` 100 lần như `server.py`; khớp `never_sampled_users = []` của `_workspace/G-improvement-recon-20261214/lean_smoke/personalized_e1_lr0.005_mean_131944/results.json` |
| Số bước tối ưu mỗi người dùng trong cả run | (số lượt tham gia) × K × (số batch mỗi epoch): K = 1: trung bình 12.8 (trung vị 11, ít nhất 2, nhiều nhất 110); K = 4: trung bình 51.2 (trung vị 44); K = 16: trung bình 204.8 (trung vị 176). Số lượt đi qua dữ liệu của một người dùng: khoảng 10 × K | cùng đoạn mã, với số batch = ⌈n_u / 256⌉ |
| Khởi tạo (họ BPR) | vector người dùng đều trong [−0.0314, 0.0314] (cận Xavier của bảng 6040 × 64), bảng phim đều trong [−0.0399, 0.0399] (cận của 3706 × 64), bias chuẩn với độ lệch 0.01; cùng một lần rút cho cả ba phương pháp với cùng seed | `seeding.py`; cận `sqrt(6 / (hàng + 64))` |
| Mẫu âm huấn luyện | đều trên các phim **không** thuộc tập train của người dùng (phim validation và phim test có thể bị rút: không rò rỉ) | các `v2_method.py` (`exclude_items = train_items`) |
| Máy, luồng | CPU, 1 luồng torch mỗi lần chạy (`--threads 1`, `OMP_NUM_THREADS=1`), không GPU, không Flower, không W&B, không lưu trạng thái (`--save-states none`); mọi điểm trên **một** máy và **một** bộ thư viện | `v2_tuning.py`, wrapper |

### 2.3. Siêu tham số cố định (không tinh chỉnh)

Giá trị lấy bằng `build_method(name, load_bundle_v2(), overrides, "cpu")` rồi `effective_hparams(...)`
(`fedrec_foundation/v2/lean_run.py`). Các trục của lưới (mục 4) chỉ ghi đè `local_epochs`, `lr` và, theo cấu hình,
`lr_eta` hoặc `fusion_init`. `TUNING_TABLE.csv` ghi lại mọi siêu tham số của từng lần chạy (cột `hp_*`).

| Phương pháp | Cố định | Trọng số client | Bảng chịu quy tắc gộp của điểm |
|---|---|---|---|
| `baseline` | `embedding_dim` 64, `dropout` 0.1, `batch_size` 256, `num_negatives` 1, BPR, Adam (dựng lại ở mỗi lượt tham gia) | theo số mục train (`num_positives`) | `item_embeddings.weight`, `item_bias.weight`. Bảng người dùng **luôn** gộp trung bình trên mọi client của vòng (`aggregate_own_rows`): hàng của người dùng u đổi đúng w_u × (cập nhật cục bộ), w_u = n_u / Σ n của vòng (≈ 1/600 với người dùng có số mục trung bình, ≈ 1/1045 ở trung vị) |
| `personalized` | như baseline; vector và bias người dùng là riêng, không gửi lên | `num_positives` | `item_embeddings.weight`, `item_bias.weight` |
| `adaptive` (cả hai biến thể) | như baseline + mạng riêng 512-256-128 (197 633 tham số), fusion `concat`, α hierarchical-conditional với giá trị mặc định của module (`CITED_SETTINGS`), prototype momentum 0.9, α học được theo người dùng **tắt**, item perturbation **tắt**, contrastive = 0 | `num_positives` | `item_embeddings.weight`, `item_bias.weight` |
| `pfedrec` | `latent_dim` 32, `batch_size` 256, `num_negatives` 4 (rút một lần mỗi lượt), BCE, SGD hai lượt mỗi batch (head với lr, bảng phim với lr × 3706 × lr_eta); `affine_output.weight` riêng, `affine_output.bias` và `embedding_item.weight` chung | đều (`uniform`, như bài báo, module và run đã trích dẫn) | `embedding_item.weight` (chỉ `mean` trong lưới) |

Hai biến thể Adaptive chỉ khác `fusion_init` của lớp fusion riêng `nn.Linear(2, 1)` (đầu vào: điểm CF, điểm của mạng riêng):
- `sum` (khởi tạo đã sửa, **biến thể chính**): trọng số (1, 1), bias 0 — tổng hai điểm lúc đầu; lớp vẫn học được.
- `module` (như bản đã trích dẫn, mặc định của code): Xavier đều trong [−1.414, 1.414]; ở seed 7 có **3008/6040 người
  dùng (49.8%)** bắt đầu với trọng số **âm** trên điểm CF, 24.5% âm ở cả hai trọng số (đoạn mã duyệt `initial_private(7, u)`
  với u = 0…6039).

α theo luật hierarchical-conditional trên thống kê train v2: nhỏ nhất 0.100, trung vị 0.457, trung bình 0.481, lớn nhất
0.904 (`AdaptiveMethod.alpha_of(u)` cho mọi u). Trạng thái riêng của một người dùng Adaptive: 197 701 tham số (mạng riêng
197 633, vector người dùng 64, bias 1, fusion 3), 790 804 byte, tức 4.78 GB cho 6040 người dùng (`initial_private(7, 0)`).

**Khai báo về tính công bằng của ngân sách.** Ba trục được tinh chỉnh với số giá trị bằng nhau cho mọi cấu hình (3 × 4 × 2 =
24 điểm). Nhưng "bằng nhau về số điểm" không có nghĩa là bằng nhau về nội dung: các giá trị cố định khác nhau giữa các
phương pháp và có nguồn gốc khác nhau (PFedRec: bài báo và run đã trích dẫn; họ BPR: các module của luận văn); PFedRec có
hai tốc độ học (head và bảng phim) còn họ BPR có một tốc độ học Adam cho mọi tham số, kể cả mạng riêng 197 633 tham số của
Adaptive; mức lr thấp nhất của họ BPR là giá trị đã trích dẫn. So sánh ở các lần chạy cuối vì vậy là so sánh giữa kiến
trúc mặc định của từng phương pháp với ba trục đã tinh chỉnh, không phải một ablation thay đổi một yếu tố. Một kết quả H1
âm sẽ được phát biểu là "ở kiến trúc đã trích dẫn, K ≤ 16".

### 2.4. Mốc ItemPop trên validation

Tính bằng `thesis.v2_tuning.itempop_validation(load_grid(Path("results/federated_v2/tuning_seed7/GRID.json")))`. ItemPop chấm
mỗi phim bằng số người dùng có phim đó trong tập train; không tham số, không seed. Hàm này chỉ trả về số trên danh sách
validation (hạng test được tính bên trong `itempop_ranks` rồi bỏ đi). Số của ItemPop trên danh sách **test** đã được tính và
xem trước đó (mục 2.6, B7). Bước `table` của công cụ tính lại đúng giá trị validation này, ghi vào `SELECTED.json` (khóa
`itempop`) và ghi hạng của từng người dùng vào cột `itempop` của `VALID_RANKS.csv.gz`.

| ItemPop, validation | toàn bộ (6040) | sparse (809) | medium (2322) | dense (2909) |
|---|---|---|---|---|
| NDCG@10 | **0.2496** (0.24960448) | 0.3009 | 0.2722 | 0.2173 |
| HR@10 | 0.4611 | 0.5303 | 0.5000 | 0.4108 |

Độ lệch chuẩn NDCG@10 theo người dùng của ItemPop 0.3195, SE của trung bình 0.0041; 53.9% người dùng có NDCG = 0. Một mô
hình xếp hạng ngẫu nhiên có NDCG@10 kỳ vọng 0.0454 (HR@10 0.10). Ký hiệu **IP = 0.24960448**.

### 2.5. Mã nguồn, lưới, công cụ

| Hạng mục | Giá trị |
|---|---|
| HEAD lúc viết | `730c249` (nhánh `feat/clean-retraining-campaign`, đi trước `origin` 5 commit, chưa push) cộng thay đổi chưa commit của runner |
| Commit đăng ký | `5a91cac`; công cụ, wrapper, runner, bốn phương pháp, bundle và lưới được ràng buộc vào commit này bởi bước 0 của wrapper (mục 14.4) |
| `GRID.json` | `results/federated_v2/tuning_seed7/GRID.json`, sha256 `c7a04454dbc3782de418bb04898865b6444496fae27169ef799f2fe7caf53602` (`sha256sum`; wrapper dừng nếu khác) |
| Công cụ | `scripts/thesis/v2_tuning.py` (lệnh `run`, `table`, `extend`, `recheck`); kiểm thử `scripts/foundation/tests/test_v2_tuning.py` (31 hàm kiểm thử lúc viết, gồm một cấu hình phân kỳ thật — Personalized với lr = 1e30 trên bundle tổng hợp — đi qua `run`, `table`, `extend` và lần chạy thứ hai) |
| Bộ kiểm thử sau các sửa đổi sau phản biện | theo người điều phối (15/12/2026, laptop; tôi không chạy lại): đều qua — baseline 48, personalized 62, adaptive 123, pfedrec 53, foundation (gồm công cụ), federated-v2 38 |
| Wrapper (kế hoạch chạy) | `.bug-investigation/run_v2_tuning_seed7.sh` |
| Runner | `python -m fedrec_foundation.v2.lean_run` (`scripts/foundation/fedrec_foundation/v2/`); phương pháp: `federated-{baseline-cf,personalized-cf,pfedrec,adaptive-personalized-cf}/…/v2_method.py` |
| Đầu vào nặng | không có; bundle nằm trong git |

### 2.6. Những gì đã biết trước khi đăng ký (khai báo)

| # | Việc đã làm | Đã thấy gì | Hệ quả cho đăng ký này |
|---|---|---|---|
| B1 | Bộ mô phỏng tạm của phương pháp **Baseline** dưới giao thức cũ, trên **mục test**, laptop, trước chiến dịch (thiết kế mục 1). Năm tệp `_workspace/G-improvement-recon-20261214/wd_fed_{wd1e-5,wd0,rw_k1,rw_k5,rw_k5_lr05}.json`; client chọn theo đúng chuỗi của run `e81518`; mục test ở cột 0 của danh sách 100 ứng viên; ở các tệp `rw_*` gộp theo hàng áp cho **mọi bảng 2 chiều, kể cả bảng người dùng** (`wd_fed2.py`). `wd1e-5`, `wd0`: K = 1, lr 0.005, gộp trung bình (`wd_fed.py`); K và lr của ba tệp `rw_*` không ghi trong tệp, theo tên tệp: K = 1, K = 5 (lr 0.005) và K = 5, lr 0.05 | NDCG@10 toàn bộ người dùng (khóa `ndcg_full`, vòng cuối được ghi): weight decay 1e-5: 0.1544 (vòng 100); weight decay 0: 0.2331 (vòng 100); `rw_k1`: 0.2308 (vòng 100); `rw_k5`: 0.2463 (vòng 100); `rw_k5_lr05`: 0.2889 (vòng 40, còn tăng). ItemPop của giao thức cũ: 0.2400 (thiết kế mục 1) | định hướng ý tưởng "lr lớn hơn, nhiều epoch hơn, gộp theo hàng" của lưới. Mục test của giao thức cũ là **cùng phim test** với v2 (khác danh sách ứng viên). Xem sai lệch Q14 |
| B2 | Hai lần chạy thăm dò Personalized, seed 7, giao thức v2, laptop, trước bản sửa sau phản biện runner (`schema_version` 1, khóa `git_commit` ghi `921c722` dù runner chưa commit); **đã tính và đã xem cả validation lẫn test** | K = 1, lr 0.005, `mean`: validation 0.2347 (test 0.2209); K = 5, lr 0.05, `rowwise`: validation 0.3343 (test 0.3111) (`_workspace/G-improvement-recon-20261214/lean_smoke/*/results.json`, khóa `summary`) | lần đầu là điểm `personalized/k1_lr0.005_mean`; lần hai không thuộc lưới và không bao giờ được chọn. **Dải lưới được đặt bởi người đã thấy số test của B1 và B2; việc chọn bên trong lưới chỉ dùng mục validation.** D3 có dùng thông tin này |
| B3 | Lần chạy Flower đủ 100 vòng để đo thời gian: Personalized, seed 7, K = 1, lr 0.005, `mean`, chỉ validation, laptop, mã sau bản sửa của runner (`schema_version` 2, `git_dirty` = true); cùng điểm này một lần chạy lean của người phản biện (505 s, thiết kế mục 8) | V = 0.2347883 (HR@10 0.4333; sparse 0.2763 / medium 0.2582 / dense 0.2046), đã in trong log; `per_user.csv` sha256 `279ab72b3de784ceeff54a171e8f4065f8f87f7cb3a4cf797a69edac16a05a7e` (`_workspace/G-improvement-recon-20261214/flower_full_timing_144136/flower/personalized/20261215-074142-455433/`) | đây là điểm lưới `personalized/k1_lr0.005_mean`; dùng cho chẩn đoán Đ1 (mục 10) |
| B4 | Lần chạy đo thời gian: 4 vòng, K = 1 và 4, bốn phương pháp, seed 7, chỉ validation, commit `730c249`, laptop (log giữ ở `_workspace/A-v2-tuning/timing/`; `results.json` ở `/home/davie/.claude/jobs/1eb0aeb2/tmp/timing_155519/`, ngoài repo) | điểm validation có trong log; theo người chạy, không đọc | chỉ dùng cho mục 12 |
| B5 | Bốn lần kiểm tra luồng chạy: `smoke_tool_161019` (công cụ), `smoke_wrapper_162452`, `smoke_wrapper2_163648`, `smoke_wrapper3_170833` (wrapper; lần thứ tư làm sau phản biện), trong `/home/davie/.claude/jobs/1eb0aeb2/tmp/`; tất cả seed **3**, 2 vòng, 1% client (60 mỗi vòng), 3–4 cấu hình × 4 điểm (+ điểm mở rộng), bundle thật, chỉ validation | lệnh `table` in V của các điểm đó ra màn hình | 2 vòng × 60 client không mang thông tin về thứ hạng ở vòng 100; seed khác seed tinh chỉnh |
| B6 | Cổng tương đương Flower/lean (3 vòng, 2% client, seed 7 và 38, chỉ validation; `_workspace/G-improvement-recon-20261214/gate_*`), lần cuối chạy lại trên runner đã sửa sau phản biện: `gate_after_review_171753/GATE.json` (seed 38, 3 vòng, 2% client, gộp `mean`, chỉ validation; `passed` = true cho baseline, personalized, pfedrec, adaptive) | so sánh byte giữa hai đường chạy | kiểm tra mã, không phải kết quả |
| B7 | ItemPop trên danh sách **test** của bundle v2 (thiết kế mục 6, "As built"; sổ ghi bundle) | NDCG@10 0.2397, HR@10 0.4444 | mốc tham chiếu không tham số; không dùng ở đây |

Các tính chất của mã được giữ nguyên và khai báo:
- **Adaptive như đã chạy:** ở lượt tham gia đầu tiên khi đã có prototype (mọi vòng sau vòng 1), huấn luyện dùng α = 0;
  vector riêng không tham gia điểm và không đổi; prototype gửi lên là vector khởi tạo chưa huấn luyện, vào trung bình của
  server với trọng số đầy đủ (thiết kế mục 8).
- **Khác biệt còn lại giữa các hàm huấn luyện:** Personalized một mặt nạ dropout cho vector người dùng mỗi lần gọi forward,
  Baseline và Adaptive một mặt nạ mỗi ví dụ; với nhiều hơn một mẫu âm Baseline rút không trùng, hai module kia rút có hoàn
  lại (không áp dụng: 1 mẫu âm); cả ba dựng lại Adam ở mỗi lượt tham gia.
- **Head của PFedRec:** mỗi người dùng bắt đầu từ một head ngẫu nhiên riêng (khởi tạo mặc định của `nn.Linear` sau
  `seed_torch(7, u, −1)`, `PFedRecMethod.initial_private`). Code chính thức có bắt đầu mọi người dùng từ một bản sao chung
  hay không thì **chưa kiểm được** trên laptop (`IJCAI-23-PFedRec/` rỗng ở đây); phải kiểm trên máy trạm trước khi viết phần
  luận văn liên quan.

## 3. Giao thức của một điểm lưới

Mỗi điểm là đúng một lệnh của runner, do `point_command` của công cụ dựng (ví dụ `adaptive_sum/k1_lr0.005_mean`):

```
python -m fedrec_foundation.v2.lean_run --method adaptive --seed 7 --rounds 100 --fraction-train 0.1 --eval-every 5 \
  --item-aggregation mean --targets valid --save-states none --threads 1 \
  --out <repo>/results/federated_v2/tuning_seed7/runs/adaptive_sum/k1_lr0.005_mean \
  --set fusion_init=sum --set local_epochs=1 --set lr=0.005
```

(chạy trong `scripts/foundation`, `PYTHONPATH=scripts/foundation`, `OMP_NUM_THREADS=1`; nhật ký **ghi nối tiếp** vào
`runs/<cấu hình>/<điểm>.log`, mỗi lần khởi động một dòng `[tuning] started <thời điểm>`).

1. Nạp bundle đã ghim (contract khác → dừng). Dựng phương pháp với các giá trị cố định (mục 2.3) và phần ghi đè của điểm.
2. Trạng thái chung ban đầu từ seed 7; trạng thái server rỗng.
3. Với mỗi vòng r = 1…100: rút 604 client; mỗi client, theo thứ tự người dùng tăng dần, chạy **đúng hàm huấn luyện của
   module mình** (cùng đầu vào và cùng lần rút cho ra cùng tham số, xem T0):
   - `baseline`, `personalized`: `seed_torch(7, u, r)` cho dropout; batch xáo bằng `np_rng(7, u, r, "dataloader")`;
     `train_bpr_mf(…, local_epochs = K, lr, weight_decay = 0, num_negatives = 1, proximal_mu = 0)` với mẫu âm từ
     `np_rng(7, u, r, "train_neg")`;
   - `adaptive`: như trên với `train_dual_personalized(…, contrastive_lambda = 0, is_cold_round = lượt đầu tiên)`; α của
     người dùng theo luật hierarchical-conditional; prototype chung lấy từ trạng thái server nếu đã có;
   - `pfedrec`: `prepare_user_train_data(…, num_negatives = 4)` rồi `train_pfedrec_single_user(…, lr, lr_eta, local_epochs
     = K, l2_regularization = 0, proximal_mu = 0)`.
4. Gộp: trọng số client theo chính sách của phương pháp (mục 2.3), chuẩn hóa tổng bằng 1. Bảng người dùng của Baseline:
   trung bình trên mọi client của vòng (mỗi client chỉ đổi hàng của mình). Bảng phía phim (`item_side_keys`): `mean` =
   trung bình có trọng số trên mọi client; `rowwise` = mỗi hàng là trung bình có trọng số chỉ trên các client có bản sao
   hàng đó khác bản đã gửi xuống (trọng số chuẩn hóa lại trên các client đó); hàng không client nào đổi giữ nguyên từng bit.
   Các tensor chung khác (`global_bias`, `affine_output.bias` của PFedRec): trung bình. Adaptive: prototype mới = 0.9 × cũ +
   0.1 × trung bình có trọng số của prototype gửi lên (vòng 1: trung bình trực tiếp).
5. Mỗi 5 vòng: chấm các client của vòng trên danh sách validation (chẩn đoán).
6. **Phân kỳ.** Run dừng ngay ở vòng r và kết thúc với `status = "invalid_nonfinite"`, `failed_round = r`, `failure` = lý
   do, không chấm cuối, không `per_user.csv`, `summary = null`, mã thoát 3, nếu: (a) phương pháp báo `NonFiniteTraining`
   trong lúc huấn luyện (hiện chỉ PFedRec: khi `BCELoss` từ chối và dự đoán của mô hình trên các mục của người dùng không
   hữu hạn; mọi lỗi khác vẫn là lỗi, tức điểm "hỏng"); hoặc (b) trạng thái chung sau khi gộp chứa giá trị không hữu hạn.
   Nếu run đi hết 100 vòng nhưng có điểm số không hữu hạn ở bất kỳ lần chấm nào → cũng `invalid_nonfinite` (với
   `failed_round = null`). Ngược lại `status = "ok"`.
7. Ghi `results.json` (ghi vào tệp tạm rồi đổi tên: hoặc đủ, hoặc không có), `per_user.csv` và `per_user.csv.meta.json`
   (contract của bundle). Không ghi tệp trạng thái.

Cố định cho mọi điểm: bundle, danh sách ứng viên, seed, R, C, các siêu tham số ở mục 2.3. Mọi điểm dùng cùng lần rút client,
cùng khởi tạo và cùng danh sách ứng viên nên điểm số của chúng ghép cặp được theo người dùng.

## 4. Lưới (cố định; không thêm, không bớt sau khi chạy, ngoài đúng quy tắc biên ở mục 7.2)

| Cấu hình | Phương pháp | Cố định | Trục (24 điểm) |
|---|---|---|---|
| `baseline` | baseline | — | K ∈ {1, 4, 16} × lr ∈ {0.005, 0.02, 0.08, 0.32} × gộp ∈ {`mean`, `rowwise`} |
| `personalized` | personalized | — | như trên |
| `pfedrec` | pfedrec | gộp `mean` | K ∈ {1, 4, 16} × lr ∈ {0.025, 0.1, 0.4, 1.6} × lr_eta ∈ {80, 20} |
| `adaptive_sum` | adaptive | `fusion_init = sum` (biến thể **chính**) | như baseline |
| `adaptive_module` | adaptive | `fusion_init = module` (như bản đã trích dẫn) | như baseline |

Tổng 120 điểm (đếm bằng `load_grid`; công cụ từ chối lưới có số điểm khác nhau giữa các cấu hình). Mã điểm theo `id_format`:
`k{K}_lr{lr}_{gộp}` (PFedRec: `k{K}_lr{lr}_eta{lr_eta}`). **Thứ tự trong mỗi cấu hình** (quyết định khi hòa): K tăng dần
(1, 4, 16), rồi lr tăng dần, rồi `mean` trước `rowwise` (PFedRec: 80 trước 20); ví dụ `k1_lr0.005_mean`,
`k1_lr0.005_rowwise`, …, `k16_lr0.32_rowwise`.

Tốc độ học bảng phim của PFedRec = lr × 3706 × lr_eta (cấu hình bài báo: 0.1 × 3706 × 80 = 29 648):

| lr \ lr_eta | 80 | 20 |
|---|---|---|
| 0.025 | 7 412 | 1 853 |
| 0.1 | **29 648** (bài báo, điểm `k1_lr0.1_eta80`) | 7 412 |
| 0.4 | 118 592 | 29 648 |
| 1.6 | 474 368 | 118 592 |

Lý do của dải (lựa chọn của người thực hiện; tác giả có thể sửa trước khi chạy):
- **lr của họ BPR**, thang nhân 4 từ giá trị đã trích dẫn 0.005 trở lên. 0.005 là mức thấp nhất vì đã biết là học quá ít:
  ở bước Adam đầu tiên mỗi tọa độ có gradient khác 0 dịch khoảng lr; với K = 1 một người dùng chỉ có trung bình 12.8 bước
  trong cả run; vector người dùng khởi tạo ở thang 0.031. 0.32 gấp khoảng 10 lần thang khởi tạo và được kỳ vọng là quá
  lớn (D5).
- **K ∈ {1, 4, 16}:** 1 là giá trị đã trích dẫn. Sau phản biện, trục được mở thêm 16 (lựa chọn của người điều phối, Q15):
  với K ≤ 4 mạng riêng 197 633 tham số của Adaptive chỉ nhận trung bình 12.8–51.2 bước Adam mỗi người dùng trong cả run, và
  K là trục dễ kết thúc ở biên nhất; với K = 16 là 204.8 bước. Trục K **không** có quy tắc biên: điểm chọn ở K = 16 được
  báo cáo với cờ và câu cố định (mục 7.6).
- **Quy tắc gộp** được tinh chỉnh như thiết kế yêu cầu; `rowwise` chỉ áp cho bảng phía phim, không bao giờ cho bảng người
  dùng của Baseline (thiết kế mục 12, câu 1).
- **PFedRec:** lưới chứa cấu hình bài báo (K = 1, lr 0.1, lr_eta 80, `mean`). Vì sao lr_eta đi **xuống**: với trung bình
  đều trọng số, độ dịch kỳ vọng của một hàng phim mỗi vòng không phụ thuộc số client của vòng, nên bước bảng phim của bài
  báo vẫn hợp; cái C = 0.1 thay đổi là head (khoảng 10 lần cập nhật thay vì 100). lr_eta = 20 cho phép tăng tốc độ học của
  head mà không tăng tốc độ học bảng phim (ví dụ `lr0.4_eta20` giữ đúng 29 648). Dải lr vì vậy nghiêng lên trên; tốc độ học
  bảng phim trải từ 1/16 đến 16 lần giá trị bài báo. PFedRec không có `rowwise`: câu trả lời của chính nó cho sự pha loãng
  là tốc độ học bảng phim (thiết kế, Giai đoạn 2).
- **Không chạy thử (pilot)** dù thiết kế cho phép: pilot cũng là tinh chỉnh trên mục validation; quy tắc biên thay cho nó.
  Tuy vậy dải lưới không "mù" với mục test (B1, B2; Q14).

Ô kiểm tra tái lập: một điểm mỗi phương pháp được chạy lại sau toàn bộ lưới (T8); `personalized/k1_lr0.005_mean` còn được so
với số đã biết (Đ1, mục 10).

## 5. Chấm điểm

- Một hàm cho mọi phương pháp (`fedrec_foundation/v2/ranking.py`): hạng của phim validation = 1 + số ứng viên có điểm cao
  hơn + số ứng viên có điểm bằng nhưng đứng trước trong danh sách; điểm lấy **trước** mọi hàm nén (logit, không sigmoid).
  HR@10 = 1 nếu hạng ≤ 10; NDCG@10 = 1 / log2(hạng + 1) nếu hạng ≤ 10, ngược lại 0.
- V(c, p) = trung bình NDCG@10 trên 6040 người dùng (`summary.overall.valid_ndcg10` của `results.json`, cột `valid_ndcg10`
  của `TUNING_TABLE.csv`); tương tự HR@10 và ba nhóm (`valid_ndcg10_{sparse,medium,dense}`).
- SE của một điểm = độ lệch chuẩn mẫu (ddof = 1) của NDCG@10 theo người dùng / √n (cột `valid_ndcg10_se`; theo nhóm:
  `valid_ndcg10_{sparse,medium,dense}_se`).
- Mọi số trên tính lại được từ `VALID_RANKS.csv.gz` (hạng validation của mọi người dùng ở mọi điểm hợp lệ và dưới ItemPop).
- Việc chọn dùng NDCG@10 **toàn bộ** cho mọi phương pháp như nhau; người dùng sparse (809, 13.4% trọng số) không có lựa
  chọn riêng; phần "sparse" của H1 sẽ được kiểm định ở chính các điểm đã chọn này.

## 6. Thống kê

- **Không có kiểm định giả thuyết.** Một seed, chọn theo ước lượng điểm; không p-value, không hiệu chỉnh đa so sánh.
- **Báo cáo, mô tả, không dùng để chọn:** SE của từng điểm (toàn bộ và theo nhóm); cho mỗi điểm được chọn, hiệu ghép cặp
  theo người dùng với ItemPop (`difference_to_itempop`: trung bình, SE, n) và với điểm đứng thứ hai (`difference_to_runner_up`;
  hiệu này ≥ 0 theo cấu trúc). SE = độ lệch chuẩn mẫu của hiệu theo người dùng / √6040. SE ghép cặp cho mọi cặp nêu trong
  dự đoán tính được từ `VALID_RANKS.csv.gz`.
- **Phạm vi của SE:** SE chỉ đo biến thiên giữa người dùng của **một** mô hình đã huấn luyện; nó không gồm biến thiên do seed,
  khởi tạo hay lấy mẫu client. Biến thiên giữa các seed chưa biết ở giai đoạn này (một seed tinh chỉnh); ba seed của các
  lần chạy cuối đo nó. Một mẩu thông tin duy nhất: B3 và lần đầu của B2 cùng cấu hình, chỉ khác hạt giống dropout, chênh
  +0.00009 (SE ghép cặp 0.0003; 171 người dùng đổi điểm).
- **Định cỡ (số đo, nguồn `per_user.csv` của B2/B3, chỉ cột validation, và ItemPop):** SE của một trung bình ≈ 0.004
  (ItemPop 0.0041; hai lần B2: 0.0041, 0.0044). SE ghép cặp: B2 (K = 1) − ItemPop 0.0016 (hiệu −0.0149); B2 (K = 5) −
  ItemPop 0.0034 (hiệu +0.0847); giữa hai lần B2 0.0035 (theo nhóm 0.0047 / 0.0060 / 0.0100 cho dense / medium / sparse).
- **Phát biểu thẳng:** chênh lệch giữa hai điểm lưới nhỏ hơn khoảng hai SE ghép cặp của chúng không phân biệt được; điểm
  được chọn là một cấu hình tốt theo một quy tắc cố định, không phải tối ưu đã được chứng minh.
- **Biên của dự đoán:** 0.001 NDCG là một **quy ước cố định** của các đăng ký trước, không phải ngưỡng nhiễu (SE ghép cặp đo
  được 0.0016–0.0035 lớn hơn). Đại lượng quyết định nằm trong ±0.001 quanh ngưỡng → "Không phân biệt" (mục 9). Một dự
  đoán "Đúng" vì vậy không có nghĩa là có ý nghĩa thống kê; `RESULT.md` ghi kèm SE ghép cặp của cặp quyết định khi có.

## 7. Quy tắc chọn, quy tắc biên và quy tắc báo cáo (ràng buộc)

### 7.1. Chọn (đúng như `select` trong `v2_tuning.py`)

Trong từng cấu hình, chỉ xét các điểm có `status == "ok"`. Điểm được chọn là điểm có `valid_ndcg10` (float64 đọc từ
`results.json`, không làm tròn) lớn nhất. Nhiều điểm bằng nhau đúng từng bit → điểm đứng trước trong tệp lưới. Điểm đứng
thứ hai (`runner_up`) là điểm hợp lệ có `valid_ndcg10` lớn nhất trong các điểm còn lại (sắp xếp ổn định, hòa theo thứ tự
lưới). Không chọn giữa các cấu hình. Số trong vòng lặp không bao giờ được dùng. Tiêu chí là NDCG@10 toàn bộ (mục 5).

### 7.2. Quy tắc biên (đúng như `edge_flags` và `extend_grid`; áp dụng một lần; chỉ trục lr)

1. Với điểm chọn của mỗi cấu hình, cờ biên lr (`edge`) = `low` (thấp nhất) nếu lr của nó bằng lr nhỏ nhất của cấu hình,
   `high` (cao nhất) nếu bằng lr lớn nhất, ngược lại `interior` (bên trong).
2. Nếu ít nhất một cấu hình mang cờ `low` (`high`), **mọi** cấu hình được thêm, cho **mỗi** điểm của nó đang ở lr nhỏ nhất
   (lớn nhất), một điểm giống hệt nhưng lr ÷ 4 (× 4): 6 điểm mỗi cấu hình mỗi phía, ngân sách vẫn bằng nhau; 30 lần chạy
   thêm mỗi phía, 60 nếu cả hai phía. Mã điểm mới (tính sẵn bằng `extend_grid`): họ BPR `k{1,4,16}_lr0.00125_{mean,rowwise}` /
   `k{1,4,16}_lr1.28_{mean,rowwise}`; PFedRec `k{1,4,16}_lr0.00625_eta{80,20}` / `k{1,4,16}_lr6.4_eta{80,20}`.
3. Lưới mở rộng ghi vào `runs/GRID_EXT.json` (điểm đăng ký giữ nguyên và đứng trước; điểm mở rộng phía thấp rồi phía cao
   đứng sau, nên khi hòa điểm đăng ký thắng), được chạy, và **việc chọn cuối cùng làm trên bảng mở rộng** bằng quy tắc 7.1.
   `SELECTED.json` ghi `extension_sides` (phía đã mở rộng) và `selection_on_edge` (điểm chọn của **bảng này** có ở biên lr
   không; trên lưới đăng ký giá trị true kích hoạt quy tắc, trên lưới mở rộng nó chỉ báo điểm chọn nằm ở biên của dải mới).
4. Điểm chọn cuối cùng lại nằm ở biên → báo cáo kèm cờ; không thêm gì nữa (công cụ từ chối mở rộng lần hai). Không thay đổi
   nào khác của lưới sau lần chạy đầu tiên.
5. **Trục K và lr_eta** không có quy tắc biên. Vị trí của điểm chọn trên mọi trục được tinh chỉnh (`selected.<c>.axes`:
   giá trị, có phải thấp nhất, có phải cao nhất) được báo cáo; điểm chọn ở K = 16 hoặc ở lr_eta = 20 nhận câu cố định ở 7.6.

### 7.3. Điểm không hợp lệ, thiếu, hỏng

- `invalid_nonfinite` (phân kỳ trong huấn luyện, trạng thái chung không hữu hạn, hoặc điểm số không hữu hạn): được báo cáo
  (kèm `failed_round` nếu có), không bao giờ được chọn, không chạy lại; không có `per_user.csv` và không có cột trong
  `VALID_RANKS.csv.gz`. Một điểm phân kỳ dừng ở vòng `failed_round` phải có đúng `failed_round` vòng được ghi và danh sách
  chọn client của nó phải là đoạn đầu của danh sách chung; `final_train_loss` để trống nếu không có vòng nào được ghi loss.
  Bước `table` chấp nhận nó (R6); `provenance.diverged_points` đếm các điểm như vậy.
- Điểm thiếu hoặc hỏng (không có `results.json`; một `results.json` bị cắt dở được công cụ đổi tên thành
  `results.json.partial` và điểm chạy lại): bước `table` không chọn gì (mã thoát 1); wrapper dừng; khởi động lại sẽ chạy
  lại đúng các điểm đó. Một điểm hỏng lặp lại (lỗi tất định) là lỗi mã: dừng và báo tác giả.
- Cấu hình không có điểm hợp lệ nào → bước `table` báo lỗi, **không có lựa chọn nào**; dừng và báo tác giả.
- **Đã sửa trước khi đăng ký (R6).** Ở bản công cụ trước, một điểm `invalid_nonfinite` dừng trước vòng 100 làm bước `table`
  dừng với lỗi (đòi mọi dòng đúng 100 vòng và một danh sách chọn client; `IndexError` khi dừng ở vòng 1), tức không có lựa
  chọn nào cho mọi cấu hình. Bản hiện tại xử lý như điểm đầu của mục này; một điểm dừng sớm mà **không** có `failed_round`,
  hoặc có số vòng khác `failed_round`, vẫn bị từ chối.

### 7.4. So với ItemPop

Cột `above_itempop` = `valid_ndcg10 > IP` (so sánh chặt trung bình, không biên; NaN → false). Một cấu hình có điểm chọn với
`above_itempop = false` được báo cáo đúng như vậy ("không vượt ItemPop trên mục validation") và **vẫn** đi vào các lần chạy
cuối với điểm đã chọn; lưới không được nới thêm (thiết kế mục 9). "Không phân biệt được với ItemPop" được quyết định trên
**hiệu ghép cặp** của `SELECTED.json` (`difference_to_itempop`): |mean| < 2 × se; khi đó văn bản dùng câu đó dù cờ là true
hay false.

### 7.5. Cái gì đi vào các lần chạy cuối

Với mỗi cấu hình: `SELECTED.json` bản cuối → `selected.<cấu hình>.settings` và `selected.<cấu hình>.item_aggregation`. Đăng ký
của các lần chạy cuối chép đúng các giá trị này **cùng các cờ biên** (lr: `edge`; K và lr_eta: `axes`). Một phán định H1/H2
có liên quan tới một cấu hình mang cờ phải nêu cờ đó.

### 7.6. Báo cáo (phụ lục luận văn, nếu GVHD đồng ý)

Bảng phụ lục "Tinh chỉnh trên mục validation": một dòng mỗi cấu hình + một dòng ItemPop; cột: điểm chọn (K, lr, gộp hoặc
lr_eta), V* ± SE, HR@10, NDCG@10 ba nhóm ± SE, hiệu ghép cặp với ItemPop ± SE, vị trí trên các trục (thấp nhất / bên trong /
cao nhất). Toàn bộ 120 điểm (và điểm mở rộng) ở bảng phụ lục thứ hai. Chú thích cố định, đặt **trên** bảng: "Mô phỏng học
liên kết trong một tiến trình, cùng mã huấn luyện và gộp như bản Flower; một seed (7); chỉ mục validation; SE theo người
dùng (không gồm biến thiên do seed, khởi tạo hay lấy mẫu client); dùng để chọn siêu tham số, không phải kết quả so sánh
phương pháp." Câu viết theo kết quả (chọn trong `RESULT.md`, không viết lại):
- mọi cấu hình vượt ItemPop → không thêm câu;
- cấu hình X không vượt → "Ở điểm tốt nhất của lưới, X không vượt mốc ItemPop trên mục validation (V* = …, IP = 0.2496)";
- |hiệu ghép cặp với ItemPop| < 2 × SE → "X không phân biệt được với ItemPop trên mục validation";
- điểm chọn cuối nằm ở biên lr → "Điểm chọn của X nằm ở biên của dải tốc độ học đã mở rộng một lần; tối ưu có thể nằm
  ngoài dải đã thử";
- điểm chọn ở K = 16 → "Điểm chọn của X ở số epoch cục bộ lớn nhất của lưới (K = 16); K lớn hơn chưa được thử.";
- điểm chọn của PFedRec ở lr_eta = 20 → "Điểm chọn của PFedRec ở hệ số tốc độ học bảng phim nhỏ nhất của lưới (lr_eta =
  20); lr_eta nhỏ hơn chưa được thử.";
- V*(`personalized`) < 0.3343 → "Điểm tốt nhất của lưới Personalized (V* = …) thấp hơn lần chạy thăm dò B2 ngoài lưới (K = 5,
  lr 0.05, gộp theo hàng: 0.3343); lần chạy đó không thuộc lưới và không được chọn.";
- một kiểm tra tin cậy hỏng → không báo cáo bảng (mục 8).

## 8. Kiểm tra tin cậy (bắt buộc; một kiểm tra hỏng là dừng, không điền ô kết quả nào)

| # | Kiểm tra | Điều kiện đạt | Ai kiểm |
|---|---|---|---|
| T0 | Đường chạy mới so với hàm huấn luyện cũ (thiết kế mục 8: "Trust check of the new path against the old one, registered with the tuning") và các công cụ | tại commit đăng ký, trên laptop: `tests/test_v2_method.py` của cả bốn module (gồm `test_fit_is_the_modules_own_training_on_the_same_draws`, và với Adaptive `test_cited_settings_are_the_modules_configuration`, `test_alpha_is_the_legacy_clients_alpha`), `scripts/foundation/tests/test_v2_server.py` và `scripts/foundation/tests/test_v2_tuning.py` đều qua (lệnh ở 14.2) | người chạy, trước khi chạy |
| T1 | Đủ điểm | mọi điểm (120, cộng điểm mở rộng) có `results.json` với `status` ∈ {`ok`, `invalid_nonfinite`}; không điểm nào thiếu hay hỏng; một điểm phân kỳ (có `failed_round`) được tính là có mặt | công cụ (`table` không chọn nếu thiếu/hỏng); người phân tích đọc cột `status`, `failed_round` và `provenance.diverged_points` |
| T2 | Chỉ mục validation | `config.targets == "valid"` ở mọi điểm, không cột `test_*` trong bất kỳ `per_user.csv` nào | công cụ (báo lỗi nếu sai) |
| T3 | Đúng lưới | `run_seed`, `num_rounds`, `fraction_train`, `method`, `item_aggregation` và mọi siêu tham số của điểm bằng giá trị của lưới (công cụ báo lỗi nếu sai); mọi cột `hp_*` cố định bằng mục 2.3, `eval_every` = 5, `device` = cpu, `weight_policy` như mục 2.3 | công cụ + người phân tích (từ `TUNING_TABLE.csv`) |
| T4 | Đúng bundle | một giá trị `bundle_contract` (công cụ báo lỗi nếu nhiều), và `provenance.bundle_contract` = [`84c2ce45…8c64dd`] | công cụ + người phân tích |
| T5 | Một máy, một luồng, một bộ thư viện | một `hostname`, `torch_threads` = 1 ở mọi dòng, một giá trị cho mỗi cột `torch_version`, `numpy_version`, `python_version` | công cụ (báo lỗi nếu sai); người phân tích chép giá trị từ `provenance` |
| T6 | Đúng mã | một `source_sha256` cho mỗi phương pháp (công cụ báo lỗi nếu nhiều); mọi `git_commit` trong bảng là commit đăng ký hoặc khác nó ở **không** đường dẫn nào wrapper kiểm (runner, bốn phương pháp, công cụ, wrapper, bundle, lưới) — wrapper bảo đảm điều này ở mỗi lần khởi động; `git_dirty` = false ở mọi dòng (cả hai phương án; ở phương án B không sửa các đường dẫn đó trong suốt thời gian chạy); `provenance.tool_sha256` = sha256 của `git show 5a91cac:scripts/thesis/v2_tuning.py`; `provenance.head_at_table` là commit đăng ký hoặc con cháu của nó | công cụ + wrapper + người phân tích |
| T7 | Lấy mẫu client | công cụ báo lỗi nếu một điểm chạy đủ không có đúng 100 vòng, một điểm phân kỳ không có đúng `failed_round` vòng, số client mỗi vòng khác số đăng ký, hoặc danh sách chọn client của một điểm không là đoạn đầu của danh sách chung (`selection_is_prefix`); người phân tích đọc `provenance.clients_per_round` = [604], `provenance.rounds_recorded` = [100] cộng các `failed_round` của điểm phân kỳ, `provenance.selection_sha256` có đúng một giá trị và `provenance.never_sampled_max` = 0 (hai khóa này chỉ tính trên các điểm chạy đủ 100 vòng) | công cụ + người phân tích |
| T8 | Tất định | chạy lại một điểm mỗi phương pháp sau toàn bộ lưới (`personalized/k1_lr0.005_mean`, `baseline/k1_lr0.005_mean`, `pfedrec/k1_lr0.1_eta80`, `adaptive_sum/k1_lr0.005_mean`): mỗi `RECHECK_<cấu hình>__<điểm>.json` có `per_user_csv_identical`, `final_global_sha256_equal` và `final_server_state_sha256_equal` đều true | công cụ (`recheck`); wrapper vẫn commit khi hỏng nhưng in `[CHECK]` — khi đó bảng **không được trích** |
| T9 | Đúng tệp lưới | `GRID.json` có sha256 `c7a04454…caf53602` (wrapper dừng nếu khác); `grid_sha256` của `SELECTED.json` (không mở rộng) hoặc của `SELECTED_stage1.json` (có mở rộng) bằng giá trị đó; nếu có mở rộng, `GRID_EXT.json` trùng từng byte với tệp mà `dump_grid(extend_grid(load_grid(GRID.json), select(TUNING_TABLE_stage1.csv)))` dựng lại | wrapper + người phân tích |
| T10 | Số điểm hợp lệ | `valid_points` / `invalid_points` mỗi cấu hình trong `SELECTED.json` được báo cáo; cấu hình có 0 điểm hợp lệ → dừng (mục 7.3) | công cụ + người phân tích |

Mỗi lần chạy bị hủy hay chạy lại được ghi một dòng trong `RESULT.md` (ngày, bước, lý do, điểm bị ảnh hưởng), kể cả khi
không có ô nào được tạo ra; nhật ký của từng điểm (ghi nối tiếp) cho biết điểm nào đã khởi động mấy lần. Kết quả của một lần
chạy bị hủy không được dùng để sửa bất kỳ mục nào đã đăng ký.

## 9. Dự đoán đăng ký trước

Ký hiệu: V(c, p) đọc từ cột `valid_ndcg10` của `TUNING_TABLE.csv` (bảng cuối, hoặc `TUNING_TABLE_stage1.csv` khi ghi rõ);
V*(c) = `selected.<c>.valid_ndcg10` của `SELECTED.json` bản cuối; IP = 0.24960448. **Quy tắc phán định chung:** mỗi dự đoán
là một bất đẳng thức; **Đúng** nếu nó thỏa với biên 0.001, **Sai** nếu chiều ngược lại thỏa với biên 0.001, **Không phân
biệt** nếu đại lượng quyết định nằm trong ±0.001 quanh ngưỡng hoặc một điểm quyết định là `invalid_nonfinite` (trừ khi dự
đoán nêu cách xử lý khác). Biên 0.001 là quy ước (mục 6). Không dự đoán nào cần mục test. Không có dự đoán về thứ tự giữa
Adaptive và Personalized hay PFedRec: đó là H1, đăng ký cùng các lần chạy cuối và phán định trên mục test qua ba seed.

**Lập luận cấu trúc chung.** Adam được dựng lại ở mỗi lượt tham gia; ở bước đầu tiên m̂/√v̂ = ±1 nên mỗi tọa độ có gradient
khác 0 dịch khoảng lr, và lr × số bước là cận trên của độ dịch một tọa độ. Số bước mỗi người dùng trong cả run: trung bình
12.8 / 51.2 / 204.8 ở K = 1 / 4 / 16 (mục 2.2); vector người dùng khởi tạo ở thang 0.031. Dưới `mean`, một hàng phim chỉ dịch
khoảng lr × (phần trọng số của vòng thuộc các client đã chạm hàng đó); dưới `rowwise` nó dịch cỡ lr. Hàng người dùng của
Baseline dịch w_u = n_u / Σ n lần cập nhật cục bộ: ≈ 1/600 với người dùng có số mục trung bình, nhưng ≈ 0.0102 với người
dùng dense có 1000 mục (4 batch mỗi epoch).

**Độ rủi ro.** D1, D3 và D6a là các dự đoán rủi ro thấp: B2 (Personalized ở cấu hình đã trích dẫn dưới ItemPop 0.0149;
Personalized ở K = 5, lr 0.05, `rowwise` trên ItemPop 0.0847) và run PFedRec đã trích dẫn `ef41ab` đã gần như cho biết câu
trả lời. D4b không độc lập với D1: cả hai dựa trên việc bias phim của `adaptive_module` triệt tiêu ở lr 0.005.

| # | Dự đoán | Lập luận | Quyết định bởi |
|---|---|---|---|
| D1 | **Cấu hình đã trích dẫn học quá ít:** V(c, `k1_lr0.005_mean`) < IP cho c ∈ {`baseline`, `adaptive_sum`, `adaptive_module`}. Đúng nếu cả ba Đúng; Sai nếu ít nhất một Sai; còn lại Không phân biệt. (Với `personalized` đã biết: 0.2347 và 0.2348, B2/B3 — khai báo, không phải dự đoán) | ở lr 0.005, K = 1 một tọa độ người dùng dịch tối đa khoảng 0.005 × 12.8 ≈ 0.064 trong cả run (≈ 2 lần thang khởi tạo, thường ít hơn vì triệt tiêu) và bảng phim dưới `mean` bị pha loãng: chỉ bias phim tích lũy được tín hiệu phổ biến → "phổ biến + nhiễu" < ItemPop. Baseline còn nhân cập nhật người dùng với ≈ 1/600. `adaptive_module`: khoảng nửa số client có trọng số CF âm nên cập nhật bias phim của họ ngược dấu (Adam: cùng độ lớn), tín hiệu phổ biến phần lớn triệt tiêu | 3 dòng `k1_lr0.005_mean` của `TUNING_TABLE.csv` |
| D2 | **`rowwise` giúp khi bước nhỏ:** d(c, lr) = V(c, `k1_lr{lr}_rowwise`) − V(c, `k1_lr{lr}_mean`) > +0.001 với lr ∈ {0.005, 0.02} và c ∈ {`baseline`, `personalized`, `adaptive_sum`, `adaptive_module`} (8 so sánh, chỉ K = 1). Một so sánh có điểm không hợp lệ không tính là thỏa hay ngược. Đúng nếu ≥ 7/8 thỏa và không so sánh nào có d < −0.001; Sai nếu ≥ 2 so sánh có d < −0.001; còn lại Không phân biệt | `rowwise` chia cho phần trọng số của các client đã chạm hàng thay vì cả vòng: một hàng được các client giữ 10% trọng số chạm sẽ dịch gấp 10 lần dưới `mean`. Ở bước nhỏ, đó là khác biệt giữa bảng phim gần như đứng yên và bảng phim học được. Ở lr ≥ 0.08 khuếch đại có thể vượt quá nên không dự đoán | 8 cặp dòng K = 1, lr ∈ {0.005, 0.02} |
| D3 | **Personalized so với Baseline trên bảng tinh chỉnh (không phải kiểm định H2):** V*(`personalized`) − V*(`baseline`) > 0.02 | hàng người dùng của Baseline dịch ≈ 1/600 cập nhật cục bộ mỗi lượt với người dùng điển hình nên gần như giữ khởi tạo (Phase 0: bảng người dùng của Baseline đã trích dẫn vẫn ở thang khởi tạo) → Baseline gần mức phổ biến; vector riêng của Personalized dịch đủ cập nhật. B2 (K = 5, lr 0.05, `rowwise`: 0.3343) cho thấy Personalized học được xa trên IP | `SELECTED.json` |
| D4a | **Sửa khởi tạo fusion không làm Adaptive kém đi:** V*(`adaptive_sum`) − V*(`adaptive_module`) ≥ −0.003 | khởi tạo `sum` bỏ được các client đẩy bảng phim ngược chiều; lớp fusion vẫn học được. Kết quả của D4a không đổi việc `adaptive_sum` là biến thể chính (mục 1) | `SELECTED.json` |
| D4b | **Khác biệt do khởi tạo thấy rõ ở bước nhỏ:** Δ̄_thấp > +0.003, với Δ(p) = V(`adaptive_sum`, p) − V(`adaptive_module`, p) và Δ̄_thấp = trung bình Δ trên 6 điểm lr = 0.005 (K ∈ {1, 4, 16} × `mean`/`rowwise`), tính trên các cặp hợp lệ; ít hơn 4 cặp hợp lệ → Không phân biệt | một trọng số fusion âm trung bình cỡ −0.7 cần khoảng 0.7 / 0.005 = 140 bước Adam nhất quán để đổi dấu; ở K ≤ 4 (12.8–51.2 bước trong cả run) không kịp, ở K = 16 (204.8 bước) chỉ có thể đổi ở nửa sau của run; thiết kế mục 8: sau 6 vòng ở lr 0.005 chỉ 5/2809 người dùng đã đổi dấu. Bias phim của `module` triệt tiêu (D1) còn của `sum` thì không | 24 cặp dòng `adaptive_sum` / `adaptive_module` |
| D4 (kịch bản, ghi nhận) | Ba kịch bản cho các điểm được chọn: **"artefact mạnh"** V*(`adaptive_sum`) − V*(`adaptive_module`) > 0.003; **"artefact yếu"** \|hiệu\| ≤ 0.003; **"ngược"** hiệu < −0.003 (khi đó D4a Sai). Cơ chế, chỉ đọc khi Δ̄_thấp > 0.003: Δ̄_cao = trung bình Δ trên 12 điểm lr ∈ {0.08, 0.32}; Δ̄_cao < Δ̄_thấp / 2 → artefact co lại khi bước lớn (cơ chế đổi dấu); ngược lại → xung đột kéo dài trên bảng phim chung. Khi Δ̄_thấp ≤ 0.003 cơ chế ghi "không xác định". Không đặt kỳ vọng cho kịch bản; kết quả được ghi, không chọn lại | ở lr 0.08 một trọng số −0.7 đổi dấu sau khoảng 9 bước, ở lr 0.32 sau khoảng 2–3 bước, nếu gradient của nó nhất quán; nếu bảng phim của `module` không học được tín hiệu thì gradient đó chỉ là nhiễu và artefact kéo dài | `SELECTED.json` và 24 cặp dòng |
| D5 | **Đầu trên của dải lr đủ cao:** ở bảng **giai đoạn 1** (120 điểm đăng ký), không cấu hình họ BPR nào có điểm chọn ở lr = 0.32 mà hơn điểm hợp lệ tốt nhất có lr ≤ 0.08 của cùng cấu hình quá 0.001. Từng cấu hình: lr chọn ≠ 0.32 → thỏa; lr chọn = 0.32 và hơn quá 0.001 → ngược; lr chọn = 0.32 và hơn ≤ 0.001 → trong biên (một điểm không hợp lệ không bao giờ được chọn). Đúng nếu 4/4 thỏa; Sai nếu ≥ 1 ngược; còn lại Không phân biệt | ở lr 0.32 một bước Adam dịch mỗi tọa độ người dùng 0.32 (gấp 10 thang khởi tạo) và mỗi hàng phim được chạm 0.32 mỗi tọa độ trước khi gộp; dưới `rowwise` hàng chỉ một client chạm nhận nguyên bước đó → vượt quá. Rủi ro lớn nhất cho D5 là Baseline: bảng người dùng của nó bị pha loãng, nên nó có thể ưa bước lớn nhất; ở K = 16 một người dùng dense (1000 mục, w_u ≈ 0.0102, 64 bước mỗi lượt) có hàng dịch tới 0.32 × 64 × 0.0102 ≈ 0.21 mỗi lượt, tức Baseline thực sự học được người dùng dense ở lr lớn. Nếu D5 Sai thì nhiều khả năng do Baseline (khi đó quy tắc biên thêm lr = 1.28 cho mọi cấu hình) | `SELECTED_stage1.json` (hoặc `SELECTED.json` nếu không mở rộng) và `TUNING_TABLE_stage1.csv` |
| D6a | **PFedRec theo cấu hình bài báo trên mức phổ biến:** V(`pfedrec`, `k1_lr0.1_eta80`) > IP + 0.03 = 0.2796 | PFedRec tự bù pha loãng bằng tốc độ học bảng phim. Run cross-device đã trích dẫn `20260608-071106-ef41ab` (C = 0.1, K = 1, lr 0.1, lr_eta 80, seed 42) đạt NDCG@10 toàn bộ 0.3352 trên mục test; vòng tốt nhất của nó **là** vòng 100 (`final_metrics.best_round` = 100), nên đó đã là số của vòng cuối với head cũ của người dùng tham gia lần cuối từ lâu. Nó khác v2 ở mục được chấm (test so với validation), mẫu âm huấn luyện rò rỉ (loại mục test), danh sách ứng viên rút lại mỗi vòng và seed | dòng `k1_lr0.1_eta80` của `TUNING_TABLE.csv` |
| D6b | **Tinh chỉnh giúp PFedRec:** V*(`pfedrec`) − V(`pfedrec`, `k1_lr0.1_eta80`) > 0.005 (nếu chính điểm bài báo được chọn, hiệu = 0 → Sai) | bước của bài báo được chỉnh cho khoảng 100 lần cập nhật head mỗi client; ở đây chỉ khoảng 10, nên head lr lớn hơn (lr_eta 20 giữ bước bảng phim) hoặc K lớn hơn có lợi | `SELECTED.json` + `TUNING_TABLE.csv` |
| D7 | **Baseline ở gần mức phổ biến:** \|V*(`baseline`) − IP\| ≤ 0.03 | bảng người dùng gộp trung bình trên 604 client nên với người dùng điển hình Baseline gần như không cá nhân hóa; thứ hạng do bias phim (độ phổ biến) chi phối. Nhưng người dùng dense học được ở lr lớn và K lớn: hàng của người dùng 1000 mục (4 batch mỗi epoch) dịch tới 0.32 × 16 × 0.0102 ≈ 0.05 mỗi lượt ở K = 4 và ≈ 0.21 ở K = 16 (cận trên, so với thang khởi tạo 0.031); 2909 người dùng dense là 48% số người dùng, tức 48% trọng số của V (V là trung bình theo người dùng). D7 (và D5) có thể Sai vì chính lý do này | `SELECTED.json` |
| D8 | **Nhiều epoch cục bộ hơn có lợi:** điểm chọn của cả bốn cấu hình họ BPR có K ≥ 4. Từng cấu hình: K chọn ≥ 4 → thỏa; K chọn = 1 và V* hơn điểm hợp lệ tốt nhất có K ≥ 4 của cùng cấu hình quá 0.001 → ngược; K chọn = 1 và hơn ≤ 0.001 → trong biên. Đúng nếu 4/4 thỏa; Sai nếu ≥ 1 ngược; còn lại Không phân biệt | mỗi người dùng chỉ tham gia khoảng 10 lần, nên cả run chỉ có khoảng 10 × K lượt đi qua dữ liệu của người dùng: 10 lượt (12.8 bước Adam) ở K = 1 là quá ít cho vector 64 chiều và, với Adaptive, mạng riêng 197 633 tham số; B2 (K = 5) học được xa trên IP | `SELECTED.json` + `TUNING_TABLE.csv` |

Nếu D1, D3 hoặc D7 Sai: lập luận "Baseline ≈ phổ biến, cấu hình đã trích dẫn học quá ít" sai và phải được viết lại trước khi
đăng ký các lần chạy cuối; lựa chọn của mục 7 vẫn giữ nguyên trong mọi trường hợp.

## 10. Chẩn đoán ngoài lưới

- **Đ1 (tái lập số đã biết, mô tả).** V(`personalized`, `k1_lr0.005_mean`) của lưới được đặt cạnh hai số đã biết (mục 2.6):
  0.2347009 (B2, mã **trước** bản sửa của runner: hạt giống torch của dropout từ 31 bit chuyển sang 63 bit trong bản sửa
  M6, xem `.superpowers/sdd/2026-12-15-protocol-v2-runner/progress.md`; vì vậy **không** kỳ vọng trùng khớp) và 0.23478831
  (B3, mã sau bản sửa; `per_user.csv` sha256 `279ab72b…16a05a7e`). Kỳ vọng ở phương án B (laptop): trùng từng byte với B3
  (các thay đổi của runner sau B3 — xử lý phân kỳ, ghi tệp nguyên khối — không đổi số). Ở phương án A (máy khác, thư viện
  khác) có thể lệch ở các chữ số cuối. Một lệch ở phương án B được ghi vào mục sai lệch của `RESULT.md` kèm nguyên nhân
  trước khi trích bất kỳ ô nào; Đ1 tự nó không phải kiểm tra tin cậy (T8 là kiểm tra tất định).
- **Đ2 (chi phí).** Thời gian tường của mỗi điểm (`wall_clock_seconds`) được ghi trong bảng đầy đủ; tổng theo phương pháp và
  K được đặt cạnh ước lượng mục 12 (K = 16 là ngoại suy) để lập kế hoạch cho các lần chạy cuối.
- Không phân tích đường học trong vòng lặp hay chỉ số nào khác. Mọi chẩn đoán thêm cần tác giả (và GVHD nếu đưa vào luận
  văn) duyệt, và không bao giờ là đại lượng quyết định.

## 11. Đầu ra

Mọi đường dẫn dưới `results/federated_v2/tuning_seed7/`.

| Tệp | Nội dung | Ở đâu |
|---|---|---|
| `runs/<cấu hình>/<điểm>/results.json` | `schema_version` 2; `status`, `failed_round`, `failure`, `method`, `config` (method, run_seed, num_rounds, fraction_train, eval_every, weight_policy, item_aggregation, targets, save_states, device, transport, run_id, run_label, hparams), `bundle_contract`, `environment` (git_commit, git_dirty, source_sha256, torch_threads, torch/numpy/python version, hostname), `transport`, `final_global_sha256`, `final_server_state_sha256`, `num_users`, `clients_per_round`, `selected_clients_per_round`, `train_loss_per_round`, `in_loop`, `never_sampled_users`, `nonfinite_users`, `warnings`, `summary`, `wall_clock_seconds` (≈ 0.72 MB) | chỉ trên máy chạy (git-ignore) |
| `runs/<cấu hình>/<điểm>/per_user.csv` (+ `.meta.json`) | 6040 dòng, 5 cột `user_idx, user_group, valid_rank, valid_hr10, valid_ndcg10`; tệp phụ ghi contract của bundle, phương pháp, seed, cấu hình, `source_sha256` (≈ 0.16 MB; ≈ 0.88 MB mỗi lần chạy tính cả `results.json`) | chỉ trên máy chạy |
| `runs/<cấu hình>/<điểm>.log` | nhật ký của runner, ghi nối tiếp | chỉ trên máy chạy |
| `runs/TUNING_TABLE.csv` | một dòng mỗi điểm, theo thứ tự lưới. Cột: định danh (`configuration, method, point, extension, item_aggregation`); **mọi** siêu tham số `hp_*` (tinh chỉnh và cố định); `status, failed_round, eval_every, device, weight_policy, bundle_contract, source_sha256, git_commit, git_dirty, hostname, torch_threads, torch_version, numpy_version, python_version, wall_clock_seconds, final_train_loss` (`final_train_loss` trống khi không có vòng nào được ghi loss); lấy mẫu client `clients_per_round, rounds_recorded, min_clients, max_clients, never_sampled, selection_sha256` (sha256 của chuỗi nối các hash từng vòng), `selection_is_prefix` (danh sách chọn của điểm bằng đoạn đầu của danh sách dài nhất được ghi); kết quả `valid_ndcg10, valid_hr10, valid_ndcg10_{sparse,medium,dense}, valid_ndcg10_se, valid_ndcg10_{sparse,medium,dense}_se, above_itempop` | commit |
| `runs/SELECTED.json` | `grid`, `grid_file`, `grid_sha256`, `seed`, `rule`, `grid_already_extended`, `provenance` (hostname, git_commit, git_dirty, torch_threads, bundle_contract, torch/numpy/python version — mỗi khóa là danh sách giá trị khác nhau; `tool_sha256`, `head_at_table`, `source_sha256` theo phương pháp, `clients_per_round`, `rounds_recorded`, `never_sampled_max` và `selection_sha256` — hai khóa này chỉ trên các điểm chạy đủ vòng —, `diverged_points`), `itempop` (toàn bộ + 3 nhóm, validation), `selected.<cấu hình>` = {`point`, `settings`, `item_aggregation`, `valid_ndcg10`, `valid_ndcg10_se`, `valid_hr10`, `by_group`, `above_itempop`, `difference_to_itempop` {mean, se, n}, `edge`, `axes` {trục: value, lowest, highest}, `valid_points`, `invalid_points`, `runner_up`, `difference_to_runner_up` {mean, se, n}}, `selection_on_edge` {low, high}, `extension_sides` | commit |
| `runs/VALID_RANKS.csv.gz` | cột `user_idx`, `itempop` và một cột `<cấu hình>/<điểm>` cho mỗi điểm hợp lệ (điểm `invalid_nonfinite` không có cột): hạng validation của mọi người dùng; nén gzip tất định; ≈ 1 MB cho 120–180 điểm (157 338 byte đo được cho 24 điểm ở lần kiểm tra luồng `smoke_wrapper3_170833`) | commit |
| `runs/RUNS_SHA256.txt` | `<sha256>  <cấu hình>/<điểm>/results.json` và `…/per_user.csv` cho mọi điểm của lưới cuối | commit |
| `runs/RECHECK_<cấu hình>__<điểm>.json` (4 tệp) | `configuration`, `point`, `second_run`, `per_user_csv_identical`, `final_global_sha256_equal`, `final_server_state_sha256_equal`, `environment` của hai lần chạy (hostname, git_commit, torch_threads, phiên bản thư viện), `wall_clock_seconds` [lần 1, lần 2]; lần chạy lại nằm ở `runs/recheck/<cấu hình>/<điểm>/` (chỉ trên máy chạy) | commit |
| `runs/GRID_EXT.json`, `runs/TUNING_TABLE_stage1.csv`, `runs/SELECTED_stage1.json` | chỉ khi quy tắc biên kích hoạt: lưới mở rộng; bảng và lựa chọn của giai đoạn 1 (120 điểm) | commit |
| `runs/.lock` | khóa của wrapper | chỉ trên máy chạy |
| `RESULT.md` | điền sau khi chạy, theo mẫu | commit |

## 12. Chi phí

Đo trên laptop (12 lõi, 30 GB RAM), mỗi lần chạy một mình, một luồng. T₁₀₀(K = 1): Personalized đo trực tiếp (505 s, lần chạy
lean của người phản biện, thiết kế mục 8); ba phương pháp kia là số của sổ ghi runner (2 vòng × 50: 18 / 15 / 50 phút;
`.superpowers/sdd/2026-12-15-protocol-v2-runner/progress.md`). K > 1: T₁₀₀(K) = T₁₀₀(K = 1) + (K − 1) × 100 × e, với
e = (W₄(K = 4) − W₄(K = 1)) / 12 giây cho mỗi epoch thêm mỗi vòng, W₄ = thời gian của các lần chạy 4 vòng (B4; dòng
"status ok, … s" trong `_workspace/A-v2-tuning/timing/*.log`): Personalized 18.2 / 40.3 s, Baseline 40.6 / 101.8 s,
PFedRec 28.5 / 73.8 s, Adaptive 92.5 / 185.6 s. **K = 16 chưa bao giờ được đo; đó là ngoại suy tuyến tính.**

| Phương pháp | phút mỗi lần chạy, K = 1 / 4 / 16 | số lần chạy | giờ CPU |
|---|---|---|---|
| personalized | 8.4 / 17.6 / 54.5 | 24 | 10.7 |
| baseline | 18 / 43.5 / 145.5 | 24 | 27.6 |
| pfedrec | 15 / 33.9 / 109.4 | 24 | 21.1 |
| adaptive (mỗi biến thể) | 50 / 88.8 / 244.0 | 24 + 24 | 51.0 + 51.0 |
| **Tổng 120 điểm** | | 120 | **≈ 161.5** (102 cho hai cấu hình Adaptive) |
| Chạy lại T8 (4 điểm, K = 1) | 8.4 + 18 + 15 nối tiếp, song song với 50 (Adaptive) | 4 | ≈ 1.5 (≈ 50 phút thời gian tường) |
| Quy tắc biên, mỗi phía (6 điểm mỗi cấu hình: 2 ở mỗi K) | | 30 | ≈ 40.4 |
| Để so sánh: lưới cũ K ∈ {1, 4} | | 80 | ≈ 55.2 |

- **Bộ nhớ** (bộ nhớ thường trú lớn nhất, `/usr/bin/time -v`, lần chạy 4 vòng, B4): Personalized 2.45 / 2.53 GiB, Baseline
  2.06 / 2.44 GiB, PFedRec 1.69 / 1.71 GiB, Adaptive 3.78 / 3.89 GiB (K = 1 / K = 4). Adaptive giữ trạng thái riêng của mọi
  người dùng đã tham gia: sau 4 vòng 2071 người dùng, ở vòng 100 cả 6040, thêm (6040 − 2071) × 790 804 byte = 2.92 GiB →
  khoảng **6.8 GiB** mỗi lần chạy Adaptive ở vòng 100 (K không đổi kích thước trạng thái). Wrapper tính 8 GiB cho mỗi worker
  Adaptive và 3 GiB cho mỗi worker khác.
- **Đĩa:** ≈ 0.88 MB mỗi lần chạy; 120 điểm ≈ 106 MB, tối đa ≈ 158 MB với cả hai phía mở rộng; tệp commit ≈ 1–2 MB (chủ yếu
  `VALID_RANKS.csv.gz`).
- **GPU:** 0.
- **Thời gian tường:** 102 giờ CPU chia cho A (nhóm Adaptive) và 59.4 giờ CPU chia cho O (nhóm khác), chạy song song
  (A, O = số worker); wrapper in ở bước 0 con số làm tròn lên, 102 / A + 1 và 60 / O + 1 giờ (phép chia nguyên). Phương án
  A, ví dụ 6 + 4 worker: 17.0 giờ và 14.9 giờ (wrapper in 18 và 16). Phương án B (laptop, 2 + 1 worker): 51.0 giờ và
  59.4 giờ (wrapper in 52 và 61), tức **hơn hai ngày**, chưa tính tranh băng thông bộ nhớ; mỗi phía mở rộng thêm ≈ 40 giờ
  CPU chia cho số worker.

## 13. Quyết định của người thực hiện (minh bạch)

### 13.1. Khác với văn bản của thiết kế, bản giao việc hoặc danh sách sửa

| # | Văn bản | Ở đây | Hệ quả |
|---|---|---|---|
| Q1 | Thiết kế mục 12.3: tinh chỉnh chạy trên laptop; `CLAUDE.md` thêm ngoại lệ "số laptop không bao giờ được trích" cho số validation | khuyến nghị phương án A (máy trạm, CPU); tác giả chọn A hoặc B; tên máy ghi ở mục 15 trước điểm đầu tiên | phương án A không cần ngoại lệ; phương án B cần câu ngoại lệ trong `CLAUDE.md` (R4) và nay mất hơn hai ngày. Số của hai máy không bao giờ trộn (công cụ từ chối) |
| Q2 | Thiết kế Giai đoạn 3: "A short pilot … may set the grid ranges" | không chạy pilot | dải lưới đặt từ lập luận mục 4 và các số đã khai báo (B1–B3); quy tắc biên thay cho pilot |
| Q3 | Thiết kế Giai đoạn 3: "Same number of grid points for each of the four methods" | 5 cấu hình × 24 điểm (Adaptive hai biến thể, phương án (c)) | mỗi cấu hình cùng ngân sách về số điểm (không cùng về nội dung, mục 2.3); hai biến thể không gộp thành "tốt nhất trong 48"; 15 lần chạy cuối thay vì 12 |
| Q4 | Thiết kế Giai đoạn 3: PFedRec "around the paper's values, which must contain the paper configuration" | lr {0.025, 0.1, 0.4, 1.6} × lr_eta {80, 20} × K {1, 4, 16}, chỉ `mean` | chứa `k1_lr0.1_eta80`; tốc độ học bảng phim 29 648 của bài báo xuất hiện ở hai điểm mỗi K (`lr0.1_eta80`, `lr0.4_eta20`) |
| Q5 | Thiết kế mục 9: "the grid is not widened after the fact" | quy tắc biên đăng ký ở đây, một lần, cho mọi cấu hình như nhau | không phải nới sau khi xem số: quy tắc, hệ số 4 và số điểm thêm cố định trước khi chạy |
| Q6 | Bản giao việc: "on the laptop it must reproduce 0.2347 exactly" | không kỳ vọng trùng 0.2347 (mã trước bản sửa M6, hạt giống dropout khác); số tham chiếu là 0.23478831 của B3 | Đ1 so với B3; trùng từng byte chỉ kỳ vọng ở phương án B |
| Q7 | Danh sách sửa (A.4): "`git_dirty` false under plan A" | `git_dirty` = false ở mọi dòng ở **cả hai** phương án | ở phương án B không sửa runner, phương pháp, công cụ, wrapper, bundle hay lưới trên laptop trong suốt thời gian chạy |
| Q8 | Danh sách sửa (A.2): "the server then ends the run with status `invalid_nonfinite` … no scoring" — tức điểm phân kỳ được báo cáo, không được chọn | đúng ở runner; bản công cụ trước phản biện lại **từ chối** một điểm dừng trước vòng 100 ở bước `table` (phát hiện khi viết lại README) | đã sửa trước khi đăng ký (R6, mục 7.3); không còn là sai lệch, ghi lại để minh bạch |
| Q9 | Thiết kế mục 8: 50.7% người dùng có trọng số CF âm ở seed 7 (đo của người phản biện) | đo lại: 49.8% (3008/6040) | dùng số đo lại; nguyên nhân chênh lệch chưa kiểm |
| Q10 | Danh sách sửa (A.4): wrapper "refuses only when `SELECTED.json` is committed in HEAD" | đúng như vậy: một `SELECTED.json` chưa commit được dựng lại khi khởi động lại | một lựa chọn chưa commit có thể bị ghi đè bằng nội dung giống hệt (bảng tất định); không phải bậc tự do |
| Q11 | — | chạy lại kiểm tra tất định cho một điểm mỗi phương pháp, ở K = 1 | tính tất định ở K = 4, 16 và ở lr lớn không được kiểm riêng; chỉ dựa trên tính tất định của mã ở một luồng |
| Q12 | — | cờ `above_itempop` so sánh chặt trung bình, không biên; câu "không phân biệt" quyết định trên hiệu ghép cặp | mục 7.4 |
| Q13 | — | trục K và lr_eta không có quy tắc biên | điểm chọn ở K = 16 hoặc lr_eta = 20 chỉ được báo cáo, với câu cố định và cờ chép sang các lần chạy cuối |
| Q14 | Thiết kế mục 4 và mục 8 ("Grid ranges are to be set from validation values only") | dải lưới được đặt bởi người đã thấy số **test** của B1 (Baseline, giao thức cũ) và B2 (Personalized, v2), và số test của ItemPop (B7) | các số test của các lần chạy cuối là có điều kiện trên một vùng lưới được xác định khi đã biết chính các phim test đó (với seed khác); điều này áp cho mọi phương pháp họ BPR như nhau qua lưới chung, và cho PFedRec qua cấu hình bài báo và run đã trích dẫn. Việc chọn bên trong lưới vẫn chỉ dùng mục validation |
| Q15 | Bản đăng ký 1.0 trước phản biện: K ∈ {1, 4} | K ∈ {1, 4, 16} (lựa chọn của người điều phối sau phản biện, trước khi chạy) | 120 điểm thay vì 80; ≈ 161.5 giờ CPU thay vì ≈ 55.2; K = 16 chỉ là ngoại suy về thời gian |

### 13.2. Câu hỏi mở cho tác giả (trả lời trước khi chạy; câu trả lời ghi vào mục 15)

1. Phương án máy A hay B? (B nay mất hơn hai ngày.)
2. D5: giữ nguyên cho cả Baseline (rủi ro đã nêu ở mục 9), trừ khi tác giả phản đối?
3. Ở phương án A, có chạy các kiểm thử của T0 cả trên máy trạm trước khi khởi động không (hiện chỉ đăng ký trên laptop)?
4. Tác giả đồng ý với K ∈ {1, 4, 16} (≈ 162 giờ CPU), hay muốn trở lại K ∈ {1, 4} (≈ 55 giờ CPU)? Trở lại nghĩa là `GRID.json`
   mới, sha256 mới và một dòng ở mục 15, trước khi chạy.

## 14. Kế hoạch chạy

### 14.1. Điều kiện tiên quyết

| # | Điều kiện | Kiểm bằng | Trạng thái |
|---|---|---|---|
| R0 | README đã qua vòng phản biện (hai methodology-critic + numbers-auditor); phát hiện được sửa tại chỗ, một dòng ở mục 15 | dòng nhật ký | xong (phiên bản này) |
| R1 | Cột lấy mẫu client cho T7 trong `TUNING_TABLE.csv` | `test_the_table_records_the_client_sampling_and_the_provenance`, `test_a_run_with_another_client_sampling_or_thread_count_is_refused` | xong |
| R6 | `v2_tuning.py` báo cáo một điểm `invalid_nonfinite` dừng sớm thay vì chặn bảng: `collect` để trống `final_train_loss` khi không có loss, băm danh sách chọn client từng vòng và ghi `selection_is_prefix`; `_checked_table` đòi điểm phân kỳ có đúng `failed_round` vòng, mọi điểm khác đúng 100 vòng, và mọi danh sách chọn là đoạn đầu của danh sách chung; `provenance` tính `never_sampled_max`, `selection_sha256` trên các điểm chạy đủ và thêm `diverged_points`. Nằm trong commit đăng ký (wrapper ràng buộc công cụ vào commit cuối cùng đổi `GRID.json`) | `test_a_run_that_diverged_early_is_tabulated_as_invalid_and_never_selected`, `test_a_diverged_run_must_still_follow_the_common_client_selection`, `test_a_run_that_stopped_early_without_a_failure_is_refused`, `test_a_really_diverging_configuration_goes_through_the_whole_tool` (Personalized với lr = 1e30 trên bundle tổng hợp qua `run`, `table`, `extend` và lần chạy thứ hai); 31 kiểm thử của công cụ qua (theo người điều phối) | xong |
| R2 | README, `RESULT.md`, `GRID.json`, `v2_tuning.py` (sau R6), `test_v2_tuning.py`, wrapper và các thay đổi của runner được commit cùng nhau (commit đăng ký); nhánh `feat/clean-retraining-campaign` được push | `git log -1 -- results/federated_v2/tuning_seed7/GRID.json`, `git status -sb` | chưa làm |
| R3 | Tác giả chọn máy; dòng ở mục 15 ghi phương án và tên máy, trước điểm đầu tiên (chỉ README đổi: wrapper không kiểm README) | dòng nhật ký | chưa làm |
| R4 | (chỉ phương án B) câu ngoại lệ của thiết kế mục 12.3 được thêm vào `CLAUDE.md` | `CLAUDE.md` | chưa làm |
| R5 | (chỉ phương án A) bản checkout trên máy trạm ở nhánh `feat/clean-retraining-campaign`; `start_run.sh` mặc định đòi 40 GB trống, công việc này ghi ≈ 0.2 GB → được phép đặt `MIN_FREE_GB=5` | đầu ra của `start_run.sh` | chưa làm |

### 14.2. Tiền kiểm trên laptop tại commit đăng ký (T0)

```bash
REPO=$(git rev-parse --show-toplevel)
for m in federated-baseline-cf federated-personalized-cf federated-pfedrec federated-adaptive-personalized-cf; do
  (cd "$REPO/$m" && FEDREC_SKIP_SLOW=1 PYTHONPATH="$REPO/scripts/foundation:$REPO/$m" \
     python -m pytest tests/test_v2_method.py -q -p no:cacheprovider) || echo "T0 FAIL: $m"
done
(cd "$REPO/scripts/foundation" && python -m pytest tests/test_v2_server.py tests/test_v2_tuning.py -q -p no:cacheprovider) \
  || echo "T0 FAIL: runner or tool"
sha256sum results/federated_v2/tuning_seed7/GRID.json   # phải = c7a04454…caf53602
```

Số kiểm thử qua được ghi vào `RESULT.md` (dòng T0).

### 14.3. Khởi động

- **Phương án A (khuyến nghị), máy trạm, chỉ CPU:**
  `scripts/remote/start_run.sh .bug-investigation/run_v2_tuning_seed7.sh v2tune`
  (thêm `MIN_FREE_GB=5` ở đầu nếu ổ NVMe còn dưới 40 GB; quy trình `/train-remote`).
- **Phương án B (dự phòng), laptop:**
  `TUNE_ADAPTIVE_WORKERS=2 TUNE_OTHER_WORKERS=1 TUNE_NO_COMMIT=1 bash .bug-investigation/run_v2_tuning_seed7.sh`
  (wrapper đòi bộ nhớ khả dụng ≥ 8 × 2 + 3 × 1 = 19 GiB; tệp nhỏ được commit bằng tay sau đó).

### 14.4. Các bước của wrapper (đúng như `.bug-investigation/run_v2_tuning_seed7.sh`)

`G=results/federated_v2/tuning_seed7/GRID.json`, `O=results/federated_v2/tuning_seed7/runs`, `T=scripts/thesis/v2_tuning.py`.

0. **Tiền kiểm:** có `T`, `G`, `README.md`; sha256 của `G` = `c7a04454…caf53602`. Commit đăng ký `REGISTERED` = commit cuối
   cùng đổi `G` (`git log -1 -- G`; chưa commit → dừng). Dừng nếu `git diff REGISTERED HEAD` khác rỗng trên runner
   (`scripts/foundation/fedrec_foundation`), bốn gói phương pháp, `data/derived_v2`, `T`, wrapper hoặc `G`, hoặc nếu các
   đường dẫn đó có thay đổi chưa commit. `torch`, `numpy`, `pandas` nhập được; bundle ghim nạp được; **chạy thử** (`python T probe --out <thư mục tạm>`: trọn luồng run → table → extend → run → table → recheck cho bốn phương pháp trên một bundle tổng hợp 16 người dùng, khoảng nửa phút, không đọc dữ liệu thật, không số nào có nghĩa; hỏng → dừng trước khi chạy điểm đăng ký nào); dừng nếu
   `O/SELECTED.json` **đã được commit** trong HEAD. Khóa `O/.lock` (`flock`): không chạy hai bản cùng lúc. Số worker: O =
   min(8, max(1, (lõi / 2) × 3 / 8)); A = min(lõi / 2 − O, (70% bộ nhớ khả dụng − 3 × O) / 8, 12); ghi đè bằng
   `TUNE_ADAPTIVE_WORKERS` / `TUNE_OTHER_WORKERS`; dừng nếu 8 × A + 3 × O GiB vượt bộ nhớ khả dụng. In HEAD, commit đăng ký,
   máy, phiên bản python / torch / numpy / pandas, số lõi, bộ nhớ, số worker, thời gian dự kiến.
1. 120 điểm, hai nhóm song song:
   `python T run --grid G --out O --parallel $A --only adaptive_sum adaptive_module` và
   `python T run --grid G --out O --parallel $O --only baseline personalized pfedrec`;
   một điểm hỏng (mã thoát khác 0, hoặc 3 mà không có `results.json`) → dừng sau khi nhóm chạy xong.
2. Nếu chưa có `O/GRID_EXT.json`: `python T table --grid G --out O` → `TUNING_TABLE.csv`, `SELECTED.json`,
   `VALID_RANKS.csv.gz`, `RUNS_SHA256.txt`.
3. Nếu chưa có `O/GRID_EXT.json`: `python T extend --grid G --out O`. Nếu có `O/GRID_EXT.json`: giữ bảng giai đoạn 1
   (chép `TUNING_TABLE.csv` → `TUNING_TABLE_stage1.csv`, `SELECTED.json` → `SELECTED_stage1.json`, chỉ một lần); chạy bước 1
   với `--grid O/GRID_EXT.json` (điểm đã có `results.json` được bỏ qua); `python T table --grid O/GRID_EXT.json --out O`.
4. `python T recheck --grid G --out O --configuration adaptive_sum --point k1_lr0.005_mean` (nền), song song với ba lệnh
   nối tiếp cho `personalized k1_lr0.005_mean`, `baseline k1_lr0.005_mean`, `pfedrec k1_lr0.1_eta80`; một lần chạy lại khác
   lần đầu → in `[CHECK]`, vẫn tiếp tục.
5. Commit và push `TUNING_TABLE.csv`, `SELECTED.json`, `VALID_RANKS.csv.gz`, `RUNS_SHA256.txt`, `RECHECK_*.json` (và
   `GRID_EXT.json`, `TUNING_TABLE_stage1.csv`, `SELECTED_stage1.json` nếu có) với thông điệp `chore(results): protocol v2
   tuning, seed 7 — table and selection (validation item only)`; với `TUNE_NO_COMMIT=1` chỉ in danh sách tệp.

### 14.5. Sau khi chạy

1. Laptop: `git pull` (phương án A) hoặc commit bằng tay các tệp của bước 5 (phương án B).
2. Kiểm T1–T10 (mục 8) từ các tệp đã commit: `TUNING_TABLE.csv` (cột trạng thái, `hp_*`, phiên bản, lấy mẫu client),
   `SELECTED.json` (`provenance`, `grid_sha256`, `valid_points`), `RECHECK_*.json`, `git show 5a91cac:…`.
3. Điền `RESULT.md` (mọi bảng, đối chiếu D1–D8, Đ1, câu báo cáo); README: dòng trạng thái thành `ĐÃ CHẠY` và một dòng ở
   mục 15. Rồi chuyển sang phản biện kết quả.

### 14.6. Gián đoạn và chạy lại

- Mọi bước chạy lại được: điểm đã có `results.json` đọc được thì bỏ qua; `results.json` bị cắt dở được đổi tên thành
  `results.json.partial` và điểm chạy lại (runner ghi `results.json` nguyên khối nên trường hợp này chỉ là phòng hờ); điểm
  hỏng (không có `results.json`) chạy lại ở lần khởi động sau; điểm `invalid_nonfinite` không bao giờ chạy lại; bảng được
  dựng lại từ các tệp; bảng giai đoạn 1 được giữ trước khi dựng bảng mở rộng. Vì mỗi lần chạy là tất định (T8), chạy lại
  một điểm hỏng không tạo bậc tự do chọn lựa.
- Mỗi lần khởi động lại được ghi một dòng trong `RESULT.md` (ngày, bước, dòng báo lỗi, điểm chạy lại). Nhật ký của từng
  điểm được ghi nối tiếp (mỗi lần khởi động một dòng `[tuning] started`); nhật ký chung của `start_run.sh` (`tee`) vẫn bị
  ghi đè khi khởi động lại, nên dòng báo lỗi của wrapper được chép trước.
- Wrapper từ chối chạy lại khi `SELECTED.json` đã được commit trong HEAD: thí nghiệm đã xong, kết quả không bao giờ bị ghi đè.

## 15. Nhật ký thay đổi

| Ngày | Phiên bản | Thay đổi | Không đổi |
|---|---|---|---|
| 2026-12-15 | 1.0 | Đăng ký trước: câu hỏi, đầu vào (số tính lại từ tệp), giao thức, lưới 5 × 16 (`GRID.json` sha256 `6956ff91…ef45e789`), quy tắc chọn, quy tắc biên, kiểm tra tin cậy T0–T10, dự đoán D1–D7, chi phí, quyết định, câu hỏi mở, kế hoạch chạy; mẫu `RESULT.md`. Chưa commit | — |
| 2026-12-15 | 1.0 (sau phản biện) | Theo `_workspace/A-v2-tuning/02_review_findings.md` và `03_fix_list.md`, trước khi commit và trước bất kỳ lần chạy nào. **Lưới:** K ∈ {1, 4, 16}, 5 × 24 = 120 điểm, sha256 `c7a04454…caf53602`; quy tắc biên 6 điểm mỗi cấu hình mỗi phía (Q15). **Mã đã đổi, mô tả lại:** runner kết thúc run phân kỳ thành `invalid_nonfinite` với `failed_round` (F1), ghi `results.json` nguyên khối (F6); công cụ ghi mọi siêu tham số, phiên bản thư viện, cột lấy mẫu client, SE theo nhóm, `provenance`, `difference_to_itempop`, `axes`, `selection_on_edge` / `extension_sides` (F2, F3, F8, M1, M2, M5), `VALID_RANKS.csv.gz` (F10), ghi nối tiếp nhật ký (F7), chạy lại một điểm mỗi phương pháp và so cả trạng thái server (F9); wrapper ràng buộc mã vào commit đăng ký, khóa, phiên bản (F2). **Văn bản:** khai báo B1 (năm tệp, năm số), B2 (hệ quả), B5 (bốn thư mục), B7, sai lệch Q14 (F4, F5); biên 0.001 là quy ước, câu "không phân biệt" theo hiệu ghép cặp, phạm vi của SE (M1); vị trí trên trục K và lr_eta, câu cố định, cờ chép sang lần chạy cuối, câu về B2 (M2); khóa biến thể chính, H1 chỉ trên `adaptive_sum` (M3); đoạn khai báo về công bằng ngân sách, 197 633 tham số (M4); chọn theo NDCG toàn bộ, sparse 13.4% (M5); câu về GVHD (M6); chú thích bảng, tên D3, cờ tiếng Việt (m1); độ rủi ro D1/D3/D6a, D4b phụ thuộc D1, tham chiếu `ef41ab` (vòng tốt nhất = 100) (m2); quy tắc phán định D2, D4, D5 (m3); số bước theo K và người dùng dense cho D5, D7 (m4); lý do lr_eta đi xuống (m5); head của PFedRec chưa kiểm với code chính thức (m6); kích thước tệp 0.16 / 0.88 / 5.3 MB (auditor M1–M3); thêm D8; chi phí tính lại cho K ∈ {1, 4, 16} (≈ 161.5 giờ CPU, K = 16 ngoại suy). **Phát hiện mới khi viết lại:** bước `table` từ chối điểm dừng sớm → điều kiện tiên quyết R6, sai lệch Q8; **R6 đã làm** trước khi đăng ký (`selection_is_prefix`, `provenance.diverged_points`, `never_sampled_max` / `selection_sha256` trên các điểm chạy đủ; bốn kiểm thử mới, trong đó một cấu hình phân kỳ thật; 31 kiểm thử của công cụ) và §7.3, T1, T7, §11, §14.1 được sửa theo; bộ kiểm thử đều qua sau các sửa đổi (theo người điều phối); cổng tương đương Flower/lean chạy lại trên runner đã sửa và qua cho bốn phương pháp (B6). **Câu hỏi mở đã giải quyết:** cột cho T7 (R1 xong); chạy lại một điểm mỗi phương pháp; lưu thư mục `runs/` không còn cần để dựng lại bảng (`VALID_RANKS.csv.gz` được commit); nhật ký từng điểm ghi nối tiếp; GVHD: câu ở đầu tệp. Commit đăng ký: `5a91cac`. Máy chạy: chưa chọn | câu hỏi; quy tắc chọn; quy tắc biên (chỉ trục lr, hệ số 4, một lần); dải lr, lr_eta, quy tắc gộp; dự đoán D1–D7 (chỉ làm rõ quy tắc phán định, không nới) |
| 2026-12-15 | 1.0 | Đã commit, chưa chạy điểm nào. Commit đăng ký: `5a91cac` (`5a91cac64f4bc2a3af7cdf4bfba4ca2801709d1f`) — lưới, công cụ và kiểm thử (31), wrapper, README, `RESULT.md`; thay đổi của runner ở commit ngay trước (`24c2e1d`). Thêm sau lượt phản biện, trước commit: bước **chạy thử** ở đầu wrapper (`v2_tuning.py probe`, mục 14.4 bước 0), để một máy không chạy hoặc không lập bảng được dừng ngay từ phút đầu | mục 1–13 |
| 2026-12-15 | 1.0 | **Trả lời của tác giả cho các câu hỏi mở (mục 13.2), trước khi chạy:** (1) máy chạy = **phương án A, máy trạm** (R3; tên máy do wrapper in và được ghi vào `RESULT.md`; số của máy khác không được trộn vào); (4) **giữ lưới K ∈ {1, 4, 16}**, 120 điểm. Người thực hiện quyết, tác giả không phản đối: (2) D5 giữ nguyên cho cả Baseline; (3) các kiểm thử T0 chỉ chạy trên laptop tại commit đăng ký — trên máy trạm bước chạy thử của wrapper kiểm cùng đường chạy với thư viện của máy đó. R4 không áp dụng (không dùng phương án B) | mục 1–14, lưới, công cụ, wrapper |
| 2026-12-17 | 1.0 | Đã chạy trên máy trạm `bes-aimachine-02` (phương án A), từ 2026-12-15 20:37 đến 2026-12-17 04:18 (+07), một lần khởi động lại (đổi số worker từ 1 + 6 sang 3 + 2); quy tắc biên kích hoạt ở phía cao; commit kết quả `8796f52`; `RESULT.md` đã điền. Mục 1–14 không đổi | mục 1–14 |
