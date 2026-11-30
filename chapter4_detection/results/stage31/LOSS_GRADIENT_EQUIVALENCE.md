# Loss and gradient equivalence

On the same real batch all four AMP losses equal 4.186604977. E2/E3 gradients and AdamW updates are exactly equal; E1/E4 gradients and updates are exactly equal. Their BN states differ by construction. Thus E3 preserves Z0 loss/gradient while committing one BN update, and E4 preserves Z1 loss/gradient while committing two.

E2 versus E1 has gradient cosine approximately 1 but maximum absolute difference 0.03259 under AMP. After clipping to norm 10, their one-step AdamW update directions remain different. Exact machine-readable comparisons are in `diagnostics/bn_state_audit_fold0.json`.

