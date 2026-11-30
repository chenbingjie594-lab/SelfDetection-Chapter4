# Stage31 Fold0 results

| Method | mAP50 | mAP50-95 | AP75 | AP80 | AP85 | AP90 | Flash AP | Black AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 Z1 | 0.796002 | 0.381421 | 0.321870 | 0.167928 | 0.063484 | 0.000000 | 0.263071 | 0.499770 |
| E2 Z0 | 0.825704 | 0.389568 | 0.295723 | 0.150696 | 0.068360 | 0.025682 | 0.269265 | 0.509871 |
| E3 Z0-BN1 | 0.825611 | 0.389559 | 0.295723 | 0.150696 | 0.068360 | 0.025682 | 0.269247 | 0.509871 |
| E4 Z1-BN2 | 0.795713 | 0.381394 | 0.322227 | 0.168083 | 0.063484 | 0.000000 | 0.263071 | 0.499717 |

All are fixed `last.pt` results at original-image evaluation settings. E3 stays with E2 and E4 stays with E1 to numerical precision. Tiny IoU75 recall is 0.50 for E2/E3 and 0.4333 for E1/E4. This is exploration on the repeatedly examined Fold0, not independent-test evidence.

