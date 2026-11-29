# Z0 zero-perturbation control

Z0 passes identical feature tensors through the same Detect head twice and invokes target assignment/loss computation twice. It is not implemented as an assumed `2 * loss` shortcut. Unit tests establish exact gradient equality for a deterministic shared-head case. The real Fold0 audit measured identical primary/secondary components `[1.3610026, 0.5504248, 0.6745067]`, maximum absolute difference 0, and nonzero propagation through backbone, neck, and Detect. Thus any Z0/A1 difference isolates the perturbation under this protocol.
