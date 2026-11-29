# Federated Recommendation via Stochastic Aggregation and Consistency Inference (FedSC)

- **Authors**: Xiaoqiang Gui, Bowen Chen, Qiaoyu Tan, Jun Wang, Yongqing Zheng, Qingzhong Li, Lizhen Cui, Guoxian Yu (Shandong University; Tan at NYU Shanghai)
- **Venue**: ACM Transactions on Information Systems (TOIS), Vol. 44, No. 3, Article 74, March 2026, 40 pp. DOI 10.1145/3795526. Received 13 Jun 2025, revised 25 Dec 2025, accepted 24 Jan 2026. No arXiv version found. Open access (CC BY 4.0). Code link in App. F: https://www.sdu-idea.cn/codes.php?name=FedSC (not accessed)
- **Paper ID**: gui_2026_fedsc
- **Tags**: #method, #federated-learning, #recommender-system, #collaborative-filtering, #implicit-feedback, #personalization, #model-splitting, #aggregation, #benchmark
- **Raw PDF**: `Papers/raw/StochasticAggregationConsistencyInference-XiaoQuiang-2026.pdf`
- **Page convention**: "p.N" = journal page 74:N (PDF page N).

---

## 1. Core Idea
FedSC keeps PFedRec's model (local linear score function + item table) but changes the FL pipeline in two ways. (1) **Stochastic aggregation**: *every* user trains locally *every* round, but only a random fraction γ of users uploads for aggregation. (2) **Consistency inference**: at test time each user scores with its *own most recent locally trained* item table V^{t,(i)} and head, not the server's latest aggregated table V^{t+1}. The paper also claims (§5.2 (v), p.21) that the released code of PFedRec, FedRAP and GPFedRec leaks the test negatives through per-round negative resampling, so their published numbers are inflated; it re-evaluates them on a fixed-negative protocol, where PFedRec on ML-1M reaches only about 55 HR@10 / 32 NDCG@10.

## 2. Problem & Motivation
The paper names two "overlooked" problems of the standard FL pipeline in FedRec (Fig. 1, p.3; §4.1, p.7):
- **Tradeoff training.** If the server samples a subset each round (A1), unsampled users' local parameters Θ_i are not updated in time (stale). If all users are sampled and aggregated (A2), the global table loses diversity.
- **Distribution discrepancy.** Local models are trained against V^{t,(i)}, but inference uses the server's V^{t+1}, whose distribution differs, especially under non-IID data.

Related work (p.4-5): it describes FedRecon as "retrains the user embedding in each round", PFedRec as "first fixes item embeddings to train the scoring function and then fine-tunes the item embeddings", FedRAP as adding local item embeddings (overfitting risk), and GPFedRec as building a user-relation graph (negative-item updates make the graph less informative). It does **not** cite or discuss the stale-state argument of FedRecon/Reddi.

## 3. Method

### 3.1 Objective Function
Local BCE loss on binarised implicit feedback (Eq. 1, p.6), identical to PFedRec:

$$
\min_{w,\,\theta_i}\; \mathcal{L}_{\mathcal{D}_i} \;=\; -\sum_{c_{ij}\in\mathcal{D}_i}\big[\, r_{ij}\log \hat r_{ij} + (1-r_{ij})\log(1-\hat r_{ij}) \big],\qquad \hat r_{ij}=\mathcal{F}_L(\mathbf v_j;\,\theta_i)
$$

- $w = V \in \mathbb{R}^{m\times d}$: global item embedding table (paper: V), the only thing uploaded.
- $\theta_i$: client i's local linear score function $\mathcal{F}_L$ (paper: Θ_i). No user embedding in the model.
- $r_{ij}=1$ for observed items; $r_{ij}=0$ for negatives sampled from the user's non-interacted items (ratio 1:4).
- Other model structures listed (p.6): FedMF $\mathcal{F}_L(u_i\odot v_j)$, FedNCF $\mathcal{F}_M(u_i\|v_j)$.

Aggregation, standard (Eq. 2, p.7) and FedSC (Eq. 4, p.9): unweighted mean of the uploaded tables

$$
w^{t+1} = \frac{1}{|\widetilde{\mathcal U}^t|}\sum_{i\in\widetilde{\mathcal U}^t} w^{t,(i)},\qquad |\widetilde{\mathcal U}^t| = \gamma\, N .
$$

Standard inference (Eq. 3, p.7): $\hat r_{ij}=\mathcal F_L(\mathbf v^{t+1}_j;\theta_i^{t,(i)})$, i.e. latest *aggregated* table with the previous-round local head. Consistency inference (§4.3, p.13): $\hat r_{ij}=\mathcal F_L(\mathbf v^{t,(i)}_j;\theta_i^{t,(i)})$, i.e. the user's own locally trained table and head. Stale-state formula for a user not sampled for 3 rounds (p.12): $\hat r_{ij}=\mathcal F_L(\mathbf v^{t-3,(i)}_j;\theta_i^{t-3,(i)})$.

Diversity measure (p.8): $d$ = reciprocal of the probability that a user is selected in two consecutive rounds; A1 with X=0.9 gives $d_1=1/(0.9\times0.9)=1.23$, A2 gives $d_2=1$.

Theory (§4.5, p.14-17, proofs App. D-E): variable-projection argument (BCE Hessian in θ_i is PSD, so $F_i(V)=\min_{\theta_i}\mathcal L(V,\theta_i)$). Assumptions: L-smooth, PL, bounded variance, bounded gradient dissimilarity, compact domain. Theorem 1: O(1/t) convergence, constant $B=\sigma_k^2/M+\frac{N-M}{N-1}\frac{\Gamma^2}{M}$. Corollary 1: $\mathbb E\|V^{t,(i)}-V^t\|^2\le\eta_t^2G^2$. Theorem 2: generalisation gap $\le \frac{2R_{imp}X_{max}}{\sqrt N}\sqrt{\gamma/(1-\gamma)}+3C_L\sqrt{\ln(2/\delta)/2N}$, i.e. smaller γ acts as implicit regularisation. The proof passes through a QG/PL step and the strong "H(V) ≳ ‖∇F(V)‖²" assumption (p.39). The theory is about the aggregation noise, not about stale local state.

### 3.2 Algorithm
Algorithm 1 (p.13), verified on the rendered page:

**Server:**
1. Initialise $V^1$, $\Theta^1$. For $t=1..T$: draw $\widetilde{\mathcal U}_t\subset\mathcal U$ with sampling ratio γ.
2. For **all** users $i\in\mathcal U$ in parallel: send $V^t$; run `ClientTraining(V^t)` returning $V^{t,(i)},\Theta_i^{t,(i)}$; run `ClientTesting`.
3. Only users in $\widetilde{\mathcal U}_t$ return $V^{t,(i)}$.
4. $V^{t+1}\leftarrow \frac{1}{|\widetilde{\mathcal U}_t|}\sum_{i\in\widetilde{\mathcal U}_t}V^{t,(i)}$.

**Client training:**
1. Initialise the item table with the received $V^t$ (the client's *own* previous table is overwritten, so only Θ_i persists as local state).
2. Initialise the head with $\Theta_i^{t-1,(i)}$ (or the server-initialised $\Theta^1$ on first use).
3. For τ local epochs, for each batch: compute Eq. 1, update $V^{t,(i)},\Theta_i^{t,(i)}$ (the pseudocode shows a single joint update; the text of §5.1.3 describes PFedRec's baseline as alternating).

**Client testing (every round, Lines 21-23):** score every item of test set $\mathcal T_i$ with $\mathcal F_L(\mathbf v_j^{t,(i)};\Theta_i^{t,(i)})$.

### 3.3 Key Hyperparameters
| Hyperparameter | Symbol | Value | Source |
|---|---|---|---|
| Embedding dim | d | 32 | §5.1.4 p.19 |
| Batch size | B | text says 256 (p.19); Table A2 (p.32) says 64. **Inconsistent**; Table A4 ablates 32/64/128 | p.19, p.32-33 |
| Local epochs | τ | 1 (Table A4 ablates 1-4) | p.19, p.32 |
| Global rounds | T | 100 | p.19 |
| Optimizer | - | Adam (text, p.19) | p.19 |
| Learning rate | η | grid {0.5,0.1,0.05,0.01,0.005,0.001} chosen on validation; PFedRec and FedSC 0.1 on ML-100K/ML-1M, 1.0 on Steam/Lastfm; FedMF 0.1; FedNCF 0.01; FedRecon 0.5; FedRAP/GPFedRec 0.01 | Table A3 p.32 |
| Init | - | Normal(0, 0.1) | p.19 |
| MLP score fn (FedNCF etc.) | - | 64→32→16→1 | p.19 |
| Train negatives | - | 4 per positive (1:4), **fixed once** | p.19, Table A2 |
| Val/test negatives | - | 99 each | p.19 |
| Aggregation rule | - | FedAvg, unweighted | Table A2 |
| **Aggregation ratio** | γ | 0.9 default for FedSC; 1 for baselines (A2) or 0.9 (A1); studied {0.7,0.8,0.9,1.0} | p.20, p.23, Table A2 |
| **Training rate** (fraction training each round) | - | 1 for FedSC; baselines A1: 0.9, A2: 1 | Table A2 p.32 |
| Repetitions | - | 5, mean reported | p.20 |
| Hardware / software | - | PyTorch 2.5.1, 2x RTX 3090 | p.20 |

### 3.4 Architectural Decisions
- **Why train everyone but aggregate a subset.** Aggregation from a subset gives more diverse global tables (and, by Theorem 2, an implicit-regulariser effect); training everyone keeps every user's Θ_i and table aligned to the latest V (p.8-9). Pilot Table 1 (p.8): A3 (all train, X% aggregate) beats A1 and A2 on ML-100K and Lastfm-2K.
- **Why local table at inference.** Fig. 3 / Table 2 (p.10-11) show that local test-item embeddings have a larger positive-negative cosine gap against the user-interest vector than V^{t+1}. Ablation replacing local embeddings by global ones during inference lowers ML-100K and Steam performance (Table 2).
- **No extra privacy leakage claimed** (§4.6, p.18): the same item table is uploaded, only by γ·N users; compatible with DP / HE / SecAgg (not tested).
- **Cost** (§4.6, p.17-18): unsampled users download V and train locally each round: extra communication (1-γ)n|V| (downloads only) and compute O(τ d |V_i|) per unsampled user. Table 8 (p.26) reports FedSC 0.86 MB vs others 0.90 MB per user-round on ML-1M, counting upload only for the aggregated users.

## 4. Implementation Notes
- **Framework**: PyTorch 2.5.1; simulation (all N users per round), not a deployment.
- **Model architecture**: `item_embedding (m×32)` then `Linear(32,1)` then sigmoid (PFedRec's lightweight structure); FedMF/FedNCF/FedRecon/FedRAP/GPFedRec implemented as described p.19.
- **Training details**: Adam (p.19), τ=1, T=100, γ=0.9, batch 256 or 64 (see 3.3), BCE.
- **Data preprocessing and split (§5.1.2, p.18-19)**: leave-one-out by recency. Latest item = test item; second-to-last = **validation item**; the rest = training items. For the validation and test item, 99 non-interacted items are sampled to build each candidate set. For each training positive, 4 non-interacted items are sampled as negatives "to construct the training dataset". "We use the validation dataset to select the hyper-parameters and the test dataset to evaluate the model's performance. After constructing the training, validation, and test datasets, we start the training of the FedRec model and keep the datasets fixed throughout the entire process." (p.19). This is the paper's "correct evaluation protocol" (p.21).
- **Which round's number is reported** (last round vs best round on validation, early stopping): **not stated in the text I read; unverified.** Algorithm 1 tests every round. The validation item is described only as used for hyper-parameter (learning-rate) selection.
- **ML-1M filter**: users have at least 20 ratings (p.18); users with fewer than 10 interactions are removed from Lastfm-2K and Steam-200K only.
- **Tricks and gotchas**:
  - Training negatives are not resampled per round; the paper says resampling is the leak (§5.2 (v)).
  - Metric naming: Table 10 (p.26) lists ML-100K "NDCG@10" at delay 0 as 0.4354, which equals the NDCG@20 entry of Table A1 at γ=0.9. Treat Table 10 ML-100K NDCG as probably mislabeled.
  - GPFedRec-A1 is unavailable because unsampled users cannot obtain user-specific item embeddings (p.20).
  - Reporting inconsistency: FedSC ML-1M at γ=0.9 is 64.67/37.41 in Tables 4, 5, 6 but 0.6457/0.3732 in Tables A1 and A4 (the same run is probably different). Use the A1 table with its ± if exact values matter.

## 5. Experimental Results

### 5.1 Datasets Used
| Dataset | Users | Items | Interactions | Sparsity (as printed) |
|---|---|---|---|---|
| MovieLens-100K | 943 | 1,682 | 100,000 | 6.30% |
| MovieLens-1M | 6,040 | 3,706 | 1,000,209 | 4.47% |
| Steam-200K | 2,188 | 5,055 | 104,330 | 0.94% |
| Lastfm-2K | 1,269 | 12,322 | 183,415 | 1.17% |
(Table 3, p.11. The paper calls the ML datasets "more sparse" in places; the printed figure is density.)

### 5.2 Key Results
**Table 4 (p.12), ML-1M and ML-100K, HR@10 / NDCG@10 in %, 5 runs, 100 rounds, all-user-visible simulation:**

| Method | ML-100K | ML-1M |
|---|---|---|
| CenterRec MF | 58.75 / 33.38 | 65.24 / 38.21 |
| CenterRec NCF | 61.40 / 34.60 | 63.99 / 37.17 |
| FedMF-A1 / A2 | 50.58 / 29.07 ; 51.01 / 29.37 | 51.92 / 29.73 ; 51.57 / 29.15 |
| FedNCF-A1 / A2 | 34.19 / 18.44 ; 35.31 / 19.63 | 43.82 / 24.03 ; 40.45 / 22.89 |
| FedRecon-A1 / A2 | 47.38 / 26.49 ; 49.20 / 27.56 | 54.24 / 30.20 ; 53.44 / 29.84 |
| **PFedRec-A1 (90% of users per round)** | 54.89 / 31.70 | **55.23 / 31.80** |
| **PFedRec-A2 (100% of users per round)** | 54.51 / 31.78 | **55.31 / 32.15** |
| FedRAP-A1 / A2 | 30.97 / 16.33 ; 29.27 / 15.56 | 28.25 / 15.77 ; 27.05 / 15.16 |
| GPFedRec-A2 (A1 n/a) | 47.51 / 26.70 | 31.44 / 17.45 |
| **FedSC (γ=0.9)** | 67.64 / 38.79 | 64.67 / 37.41 |

Table 6 (p.22) PFedRec on ML-1M vs sampling ratio γ (HR@10 / NDCG@10): γ=0.7 55.12 / 31.80; 0.8 55.13 / 31.81; 0.9 55.23 / 31.80; 1.0 55.31 / 32.15. FedSC: 59.83 / 34.01; 62.52 / 35.66; 64.67 / 37.41; 58.66 / 33.94. Table A1 (p.32) gives FedSC ML-1M with ±: γ=0.7 NDCG@10 0.3366, 0.8 0.3550, 0.9 0.3732, 1.0 0.3370; γ=0.9 HR@10 0.6457 ± 0.0048. No std is printed for the PFedRec ML-1M rows.

Table 7 (p.24): plugging stochastic aggregation + consistency inference into FedMF/FedNCF/FedRecon gives gains on ML-100K and Lastfm-2K (e.g. FedMF ML-100K 51.01 / 29.37 to 64.48 / 37.17).

### 5.3 Ablation Highlights
- **Table 5 (p.22), ML-1M HR@10 / NDCG@10**: w/oS (γ=1, consistency inference on) 58.66 / 33.94; w/oC (γ=0.9, global inference) 59.02 / 34.08; w/oSC 55.58 / 32.17 (≈ PFedRec-A2); FedSC 64.67 / 37.41. So on ML-1M each half gives about +2 NDCG points, jointly about +5.
- **Table 1 (p.8) pilot, ML-100K**: A1 with X=70/80/90: 52.81 / 30.52, 56.63 / 32.88, 57.90 / 32.66; A2: 57.37 / 33.23; A3: 56.95 / 32.90, 58.22 / 33.38, 60.23 / 34.42. On Lastfm-2K the A1 trend is reversed (41.45 at X=70 vs 39.09 at X=90). Fewer participating users hurt ML-100K and help Lastfm-2K.
- **Table 2 and Fig. 3 (p.10-11)**: replacing local positive/negative item embeddings by global ones at inference. On ML-100K "w/oAll" (= global everything) 60.42 / 35.27 vs FedSC 66.96 / 38.92.
- **Table 10 (p.26), consecutive delay**: 20% of clients delay their *upload* by 5/10/15 rounds, while they "continue local training" and always receive the latest global table (p.24-25). Performance holds. This tests delayed upload, not stale local state.
- **L2 safeguard (Fig. A1, p.31)**: substituting global for local item embeddings when relative L2 distance exceeds τ lowers accuracy.
- **Tables A4-A5 (p.33)**: batch size and epochs on FedSC ML-1M: batch 32/64/128 NDCG@10 0.3876/0.3732/0.3516; epochs 1-4 0.3732/0.3906/0.3935/0.3939. A5 negative ratio: more negatives (1:19) raise ML-100K numbers a lot (HR@10 0.8747); ML-1M is not in A5.
- **Table A6 (p.33)**: only ML-100K, Steam, Lastfm; PFedRec ML-100K HR@10 out of 100 = 0.6946.

## 6. Connections to My Thesis

### 6.1 Directly Applicable Ideas
1. **Independent corroboration that PFedRec's published ML-1M number is not reproducible on a leak-free protocol.** §5.2 (v), p.21: "We observe that PFedRec, FedRAP, and GPFedRec perform much worse in our tests than originally reported. After checking their source codes, we find that this difference is because their implementations result in a serious issue of data leakage, which artificially increases their results." Their PFedRec ML-1M value is 55.23 / 31.80 (A1) or 55.31 / 32.15 (A2) (Table 4, p.12), close to the thesis's shared-table 0.3447 NDCG@10 at C=0.1, much below the published 73.26 / 44.36 (see `zhang_2023_pfedrec.md`).
2. **Staleness framing at partial participation.** Fig. 1 (p.3), §4.1 (p.7) and §4.3 "Preliminary" (p.12) describe exactly the stale-private-state problem for PFedRec-style models: "if a user keeps unsampled for several consecutive rounds, their local parameters maybe outdated". Cite alongside `singhal_2021_fedrecon.md` (which proposes reconstruction as the stateless fix) when writing the stale-state threat to validity. Table 1 (p.8) gives a small data point (ML-100K, fewer sampled users, lower HR/NDCG).
3. **Consistency inference as a candidate protocol knob.** Scoring with the user's own locally trained item table is the same object the thesis calls the post-tuned/own item table. FedSC's Table 5 shows it adds about +3 NDCG points on ML-1M when all users train every round. Compare against the thesis's "shared table vs own table" columns (see 6.3 for why this might conflict with the thesis result).
4. **Protocol columns for the comparison table** (record FedSC's row as): C(train)=0.9 or 1.0, aggregation γ in {0.7..1.0}; shared-table inference for the PFedRec baseline (Eq. 3); test item excluded from fixed training negatives (as stated); validation item present (used for learning-rate choice); 4 training negatives fixed, 99 eval negatives; ML-1M; Adam; τ=1, T=100; 5 seeds.

### 6.2 Potential Integration Points
- **Do not import stochastic aggregation as a thesis fix.** It requires every user to train every round (extra compute and download, p.17-18), which is outside cross-device C=0.1.
- A **"train-all, upload-γ" arm** is the only way to separate staleness from aggregation diversity at the thesis's N=6040 scale; the thesis's cached-vs-calibrated measurement already estimates the staleness cost more directly. Mention FedSC as the alternative remedy, not as a competing result.
- The thesis `final-calibration` step (one head-only epoch on all users after training) is the post-hoc analogue of FedSC's per-round train-all for the head; neither FedSC nor the thesis tests it at C<0.7 together.

### 6.3 Limitations & Gaps
- **Participation range**: the study covers only γ in {0.7, 0.8, 0.9, 1.0} (§5.4 p.23, Table 6, Table A1); the baselines' lowest *training* participation is 0.7 (Table 1) or 0.9 (Table 4). **C=0.1 is outside the studied range**, and no result speaks to the thesis's regime or to ~10 participations per user over 100 rounds.
- **No controlled leakage experiment.** The leak is argued from code reading (§5.2 (v), p.21); the paper reports no run of the released code with and without resampling, no decomposition of how many points the leak is worth, and no estimate of the leak for PFedRec specifically (the FedRAP near-100% HR@10 on ML-100K is the only quantitative remark). The thesis's +0.0608 NDCG@10 on 639 users with n⁻ = 0 is therefore a more specific, quantified finding than anything here.
- **Mechanism description is brief and implicit.** They say that, because negatives are resampled each round from non-interacted items, "the model can access all non-interacted items and treat them as negative items to train. Consequently, after overall training, the model already knows the negative test items, thus easily assigning the highest prediction score to the positive test items." The text does not say in terms that the test positive is excluded from the negative pool, nor does it mention post-tuning negatives. The argument only works if the test item is not drawn as a negative, so that is an inference, not a quote.
- **Unverified in the paper**: which round is reported (best or last), whether early stopping is used, whether the training negatives can overlap the 99 test negatives (not discussed), whether their PFedRec baseline evaluates with the global table or the client's own post-tuned table (Eq. 3, p.7 says the standard pipeline uses V^{t+1}; the text does not say they modified PFedRec's released evaluation to do so), how the validation item enters training (it appears to be excluded).
- **Batch size inconsistency** (256 in text p.19, 64 in Table A2 p.32) and **result inconsistencies** between Tables 4-6 and A1/A4 for FedSC (see 4).
- **Optimizer differs from PFedRec**: text says Adam for all methods (p.19); the released PFedRec uses SGD with lr x num_items x lr_eta on the item table. This could explain part of the absolute-number difference with the thesis (0.318 at 90% participation vs 0.3447 at C=0.1); not verified.
- **Potential conflict with the thesis.** FedSC reports that using the user's locally trained item table at inference is *better* than the global table by about +3 NDCG points on ML-1M (Table 5, w/oC vs FedSC), in a protocol with no per-round negative resampling. The thesis's clean-negative post-tuning result lowers the score relative to the shared table. The setups differ (every user trains every round; Adam; no post-hoc tuning at C=0.1; unknown overlap of training and test negatives), so this is a point to discuss, not a refutation.
- Security/privacy section is qualitative only (§4.6, p.18).

## 7. Key References to Follow
- [Zhang et al., IJCAI 2023, PFedRec] — digested as `zhang_2023_pfedrec`; the code FedSC audits (github.com/Zhangcx19/IJCAI-23-PFedRec).
- [Li et al., ICLR 2024, FedRAP] — digested as `li_2024_fedrap`; FedSC says the released code (github.com/mtics/FedRAP) is leaky and near-100% HR@10 on ML-100K.
- [Zhang et al., KDD 2024, GPFedRec] — digested as `zhang_2024_gpfedrec`; code github.com/Zhangcx19/GPFedRec; needs all users every round, so no A1 run.
- [Singhal et al., NeurIPS 2021, FedRecon] — `singhal_2021_fedrecon`; the stateless alternative to FedSC's train-all remedy.
- [Perifanis and Efraimidis, KBS 2022, FedNCF] and [Chai et al., 2020, FedMF] — baselines for the plug-in test (Table 7).
