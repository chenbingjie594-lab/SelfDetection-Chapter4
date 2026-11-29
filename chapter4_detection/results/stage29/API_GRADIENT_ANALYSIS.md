# API gradient analysis

Real-image audits show perturbation/feature ratios of roughly 0.00072-0.00075 (P3), 0.00046-0.00054 (P4), and 0.00045-0.00047 (P5). P3 box and DFL directions were positively aligned (cosine .58-.91), while classification was nearly orthogonal or weakly opposed. On P4/P5, box and DFL raw norms were frequently effectively zero; classification dominated and the mean direction norm collapsed to about 1/3. Thus nominally equal branch normalization does not provide three meaningful task directions at the coarser levels. These measurements explain a plausible mechanism but do not themselves establish detection improvement.

Only one real batch per fold was audited after training, so epoch trajectories and class-conditioned averages are not claimed.
