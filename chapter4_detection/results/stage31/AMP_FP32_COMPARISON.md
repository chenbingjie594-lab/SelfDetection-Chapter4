# AMP versus FP32

With AMP, E2−E1 maximum gradient error is 0.03259. In FP32 it falls to 0.000512. Controlled-pair errors E2−E3 and E1−E4 are zero under the audited AMP execution and at most about 5.1e-6 in separate FP32 executions.

The 3-epoch trajectory audit also observed GradScaler overflow/skip events: early optimizer-step calls have non-finite pre-clip norms and zero parameter updates. After valid updates begin, E1/E4 and E2/E3 remain internally identical but separate from each other. AMP numerical behavior is therefore a material source of trajectory divergence, independent of BN buffer count.

