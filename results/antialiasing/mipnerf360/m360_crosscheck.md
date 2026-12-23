# Cross-check: our Mip-NeRF 360 evaluator vs official Gaussian Blending render.py

views = expected / our evaluator / GB; GT diff = largest difference of the two ground truths in 8-bit levels;
re-scored = GB renders (saved PNG) scored with our PSNR on our ground truth.

per-channel = the same renders scored with GB's definition (mean of the three channel PSNRs).

| scene | scale | views | GT size equal | GT diff | GB printed | per-channel | re-scored | gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bicycle | 1/1 | 25 / 25 / 25 | True | 0 | 25.1975 | 25.1971 | 25.1817 | -0.0158 |
| bicycle | 1/2 | 25 / 25 / 25 | True | 0 | 26.7859 | 26.7843 | 26.7580 | -0.0279 |
| bicycle | 1/4 | 25 / 25 / 25 | True | 0 | 28.4389 | 28.4351 | 28.3910 | -0.0479 |
| bicycle | 1/8 | 25 / 25 / 25 | True | 0 | 29.3257 | 29.3211 | 29.2554 | -0.0703 |
| flowers | 1/1 | 22 / 22 / 22 | True | 0 | 21.8472 | 21.8528 | 21.8282 | -0.0190 |
| flowers | 1/2 | 22 / 22 / 22 | True | 0 | 23.4582 | 23.4612 | 23.4242 | -0.0340 |
| flowers | 1/4 | 22 / 22 / 22 | True | 0 | 25.6574 | 25.6570 | 25.6039 | -0.0535 |
| flowers | 1/8 | 22 / 22 / 22 | True | 0 | 27.7841 | 27.7811 | 27.7184 | -0.0657 |
| garden | 1/1 | 24 / 24 / 24 | True | 0 | 27.0806 | 27.0861 | 27.0769 | -0.0037 |
| garden | 1/2 | 24 / 24 / 24 | True | 0 | 28.8045 | 28.8085 | 28.7937 | -0.0108 |
| garden | 1/4 | 24 / 24 / 24 | True | 0 | 30.2949 | 30.2957 | 30.2749 | -0.0200 |
| garden | 1/8 | 24 / 24 / 24 | True | 0 | 30.8749 | 30.8741 | 30.8522 | -0.0227 |
| stump | 1/1 | 16 / 16 / 16 | True | 0 | 26.3033 | 26.3018 | 26.1864 | -0.1169 |
| stump | 1/2 | 16 / 16 / 16 | True | 0 | 27.2657 | 27.2634 | 27.1258 | -0.1399 |
| stump | 1/4 | 16 / 16 / 16 | True | 0 | 28.8391 | 28.8350 | 28.6686 | -0.1705 |
| stump | 1/8 | 16 / 16 / 16 | True | 0 | 30.5237 | 30.5173 | 30.3270 | -0.1967 |
| treehill | 1/1 | 18 / 18 / 18 | True | 0 | 22.9729 | 22.9784 | 22.9567 | -0.0162 |
| treehill | 1/2 | 18 / 18 / 18 | True | 0 | 24.2110 | 24.2146 | 24.1839 | -0.0271 |
| treehill | 1/4 | 18 / 18 / 18 | True | 0 | 25.8303 | 25.8312 | 25.7919 | -0.0384 |
| treehill | 1/8 | 18 / 18 / 18 | True | 0 | 27.4025 | 27.4007 | 27.3557 | -0.0468 |
| room | 1/1 | 39 / 39 / 39 | True | 0 | 30.9252 | 30.9178 | 30.8728 | -0.0524 |
| room | 1/2 | 39 / 39 / 39 | True | 0 | 31.5402 | 31.5314 | 31.4803 | -0.0599 |
| room | 1/4 | 39 / 39 / 39 | True | 0 | 32.2704 | 32.2594 | 32.2032 | -0.0672 |
| room | 1/8 | 39 / 39 / 39 | True | 0 | 32.8072 | 32.7946 | 32.7379 | -0.0693 |
| counter | 1/1 | 30 / 30 / 30 | True | 0 | 28.2440 | 28.2453 | 28.2190 | -0.0250 |
| counter | 1/2 | 30 / 30 / 30 | True | 0 | 28.6700 | 28.6712 | 28.6415 | -0.0285 |
| counter | 1/4 | 30 / 30 / 30 | True | 0 | 29.2963 | 29.2973 | 29.2624 | -0.0339 |
| counter | 1/8 | 30 / 30 / 30 | True | 0 | 30.1465 | 30.1459 | 30.1045 | -0.0420 |
| kitchen | 1/1 | 35 / 35 / 35 | True | 0 | 29.6976 | 29.6922 | 29.5449 | -0.1527 |
| kitchen | 1/2 | 35 / 35 / 35 | True | 0 | 30.2559 | 30.2496 | 30.0766 | -0.1793 |
| kitchen | 1/4 | 35 / 35 / 35 | True | 0 | 31.1234 | 31.1155 | 30.9014 | -0.2220 |
| kitchen | 1/8 | 35 / 35 / 35 | True | 0 | 31.6897 | 31.6799 | 31.4589 | -0.2308 |
| bonsai | 1/1 | 37 / 37 / 37 | True | 0 | 31.1736 | 31.1663 | 31.1101 | -0.0635 |
| bonsai | 1/2 | 37 / 37 / 37 | True | 0 | 31.5958 | 31.5875 | 31.5271 | -0.0687 |
| bonsai | 1/4 | 37 / 37 / 37 | True | 0 | 32.3536 | 32.3431 | 32.2744 | -0.0792 |
| bonsai | 1/8 | 37 / 37 / 37 | True | 0 | 32.9703 | 32.9575 | 32.8841 | -0.0862 |

Summary: views equal True; GT sizes equal True; largest GT difference 0 levels; largest PSNR gap 0.2308 dB (with GB's per-channel definition 0.0128 dB).
