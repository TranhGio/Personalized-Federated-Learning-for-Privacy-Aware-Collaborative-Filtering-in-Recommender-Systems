# Official PFedRec code, runs on this project's machine and data

`sh_result_ml-1m.txt` is a verbatim copy (2026-11-29) of `IJCAI-23-PFedRec/sh_result/ml-1m.txt`
from the training machine. Each line is appended by `train.py` of the released code
(github.com/Zhangcx19/IJCAI-23-PFedRec, commit abc23809) at the end of a run
(`python train.py --dataset ml-1m`, default arguments, compatibility patch
`.bug-investigation/ijcai_pfedrec_compat.patch`). Fields: timestamp, latent_dim, lr,
clients_sample_ratio, num_round, negatives, lr_eta, batch_size, test hr / ndcg at the
best-validation round, that round (0-based), optimizer, l2_regularization. The number of local
epochs is not written (default 1). The thesis cites the last line (its `_manifest.pfr08_verification`
reference); `thesis/scripts/build_assets.py` reads this file for the Appendix D macros.
