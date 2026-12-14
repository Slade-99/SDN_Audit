# Interim results

## Progress

| stage | done | planned | failed (pending retry) |
|---|---|---|---|
| tune | 60 | 60 | 0 |
| audit | 127 | 127 | 0 |
| closed | 571 | 869 | 298 |
| cap | 5 | 100 | 95 |
| neardup | 0 | 28 | 26 |
| purge | 0 | 8 | 0 |
| openset | 0 | 166 | 0 |
| adaptive | 0 | 5 | 0 |
| ablation | 0 | 119 | 0 |
| crossdata | 0 | 351 | 0 |
| timing | 0 | 1 | 0 |

## Closed-set results so far (full data)

macro-F1 'supported' = classes with >= min_support test flows (new headline); 'seen' = all classes in train and test (comparable with v11). LOTO/SW pooled over folds. ± = 95% t-interval over runs.

| dataset | protocol | model | macro-F1 supported | macro-F1 seen | accuracy | classes sup/seen | v11 |
|---|---|---|---|---|---|---|---|
| aseados | P2 | base | 0.616 ± 0.007 (n=3) | 0.616 ± 0.007 (n=3) | 0.8547 | 5/5 |  |
| aseados | P2 | bilstm | 0.636 ± 0.007 (n=3) | 0.636 ± 0.007 (n=3) | 0.8602 | 5/5 |  |
| aseados | P2 | cnn | 0.622 ± 0.018 (n=3) | 0.622 ± 0.018 (n=3) | 0.8496 | 5/5 |  |
| aseados | P2 | ext | 0.646 ± 0.044 (n=3) | 0.646 ± 0.044 (n=3) | 0.8603 | 5/5 |  |
| aseados | P2 | hgb | 0.631 ± 0.004 (n=5) | 0.631 ± 0.004 (n=5) | 0.8370 | 5/5 |  |
| aseados | P2 | knn | 0.627 ± 0.008 (n=5) | 0.627 ± 0.008 (n=5) | 0.8701 | 5/5 |  |
| aseados | P2 | lr | 0.582 ± 0.001 (n=5) | 0.582 ± 0.001 (n=5) | 0.8035 | 5/5 |  |
| aseados | P2 | mlp | 0.627 ± 0.013 (n=3) | 0.627 ± 0.013 (n=3) | 0.8617 | 5/5 |  |
| aseados | P2 | rf | 0.683 ± 0.002 (n=5) | 0.683 ± 0.002 (n=5) | 0.8668 | 5/5 | 0.63 |
| aseados | P2 | svm | 0.601 ± 0.002 (n=5) | 0.601 ± 0.002 (n=5) | 0.8233 | 5/5 |  |
| aseados | P3 | base | 0.586 ± 0.024 (n=3) | 0.586 ± 0.024 (n=3) | 0.8670 | 5/5 |  |
| aseados | P3 | bilstm | 0.596 ± 0.019 (n=3) | 0.596 ± 0.019 (n=3) | 0.8666 | 5/5 |  |
| aseados | P3 | cnn | 0.600 ± 0.012 (n=3) | 0.600 ± 0.012 (n=3) | 0.8596 | 5/5 |  |
| aseados | P3 | ext | 0.607 ± 0.013 (n=3) | 0.607 ± 0.013 (n=3) | 0.8663 | 5/5 |  |
| aseados | P3 | hgb | 0.585 ± 0.001 (n=5) | 0.585 ± 0.001 (n=5) | 0.8494 | 5/5 |  |
| aseados | P3 | knn | 0.552 (n=1) | 0.552 (n=1) | 0.8678 | 5/5 |  |
| aseados | P3 | lr | 0.578 (n=1) | 0.578 (n=1) | 0.8387 | 5/5 |  |
| aseados | P3 | mlp | 0.598 ± 0.004 (n=3) | 0.598 ± 0.004 (n=3) | 0.8670 | 5/5 |  |
| aseados | P3 | rf | 0.602 ± 0.001 (n=5) | 0.602 ± 0.001 (n=5) | 0.8684 | 5/5 | 0.638 |
| aseados | P3 | svm | 0.597 (n=1) | 0.597 (n=1) | 0.8602 | 5/5 |  |
| aseados | P3P5 | hgb | 0.394 ± 0.022 (n=5) | 0.394 ± 0.022 (n=5) | 0.7375 | 5/5 |  |
| aseados | P3P5 | knn | 0.391 ± 0.026 (n=5) | 0.391 ± 0.026 (n=5) | 0.7766 | 5/5 |  |
| aseados | P3P5 | lr | 0.385 ± 0.018 (n=5) | 0.385 ± 0.018 (n=5) | 0.7291 | 5/5 |  |
| aseados | P3P5 | rf | 0.418 ± 0.029 (n=5) | 0.418 ± 0.029 (n=5) | 0.7634 | 5/5 |  |
| aseados | P3P5 | svm | 0.406 ± 0.016 (n=5) | 0.406 ± 0.016 (n=5) | 0.7572 | 5/5 |  |
| aseados | P4 | hgb | 0.161 ± 0.001 (n=5) | 0.161 ± 0.001 (n=5) | 0.1684 | 2/2 |  |
| aseados | P4 | knn | 0.392 (n=1) | 0.392 (n=1) | 0.3725 | 2/2 |  |
| aseados | P4 | lr | 0.626 (n=1) | 0.626 (n=1) | 0.6128 | 2/2 |  |
| aseados | P4 | rf | 0.158 ± 0.000 (n=5) | 0.158 ± 0.000 (n=5) | 0.1684 | 2/2 |  |
| aseados | P4 | svm | 0.593 (n=1) | 0.593 (n=1) | 0.5780 | 2/2 |  |
| aseados | P5 | base | 0.470 ± 0.078 (n=3) | 0.470 ± 0.078 (n=3) | 0.7233 | 5/5 |  |
| aseados | P5 | bilstm | 0.452 ± 0.028 (n=3) | 0.452 ± 0.028 (n=3) | 0.6856 | 5/5 |  |
| aseados | P5 | cnn | 0.447 ± 0.056 (n=3) | 0.447 ± 0.056 (n=3) | 0.6886 | 5/5 |  |
| aseados | P5 | ext | 0.481 ± 0.078 (n=3) | 0.481 ± 0.078 (n=3) | 0.7006 | 5/5 |  |
| aseados | P5 | hgb | 0.429 ± 0.034 (n=5) | 0.429 ± 0.034 (n=5) | 0.6531 | 5/5 |  |
| aseados | P5 | knn | 0.420 ± 0.045 (n=5) | 0.420 ± 0.045 (n=5) | 0.6996 | 5/5 |  |
| aseados | P5 | lr | 0.448 ± 0.064 (n=5) | 0.448 ± 0.064 (n=5) | 0.6783 | 5/5 |  |
| aseados | P5 | mlp | 0.483 ± 0.095 (n=3) | 0.483 ± 0.095 (n=3) | 0.7251 | 5/5 |  |
| aseados | P5 | rf | 0.487 ± 0.035 (n=5) | 0.487 ± 0.035 (n=5) | 0.6891 | 5/5 | 0.547 |
| aseados | P5 | svm | 0.437 ± 0.030 (n=5) | 0.437 ± 0.030 (n=5) | 0.6747 | 5/5 |  |
| cic2017 | P2 | lr | 0.555 ± 0.011 (n=5) | 0.555 ± 0.011 (n=5) | 0.9368 | 7/7 |  |
| cic2017 | P2 | svm | 0.826 (n=1) | 0.826 (n=1) | 0.9875 | 7/7 |  |
| insdn | P2 | base | 0.943 ± 0.017 (n=5) | 0.784 ± 0.031 (n=5) | 0.9888 | 5/8 |  |
| insdn | P2 | bilstm | 0.962 ± 0.008 (n=5) | 0.854 ± 0.049 (n=5) | 0.9948 | 5/8 |  |
| insdn | P2 | cnn | 0.948 ± 0.028 (n=5) | 0.831 ± 0.078 (n=5) | 0.9923 | 5/8 |  |
| insdn | P2 | ext | 0.970 ± 0.013 (n=5) | 0.872 ± 0.059 (n=5) | 0.9960 | 5/8 | 0.891 |
| insdn | P2 | hgb | 0.959 ± 0.009 (n=5) | 0.896 ± 0.020 (n=5) | 0.9961 | 5/8 | 0.917 |
| insdn | P2 | knn | 0.976 ± 0.004 (n=5) | 0.867 ± 0.055 (n=5) | 0.9972 | 5/8 |  |
| insdn | P2 | lr | 0.901 ± 0.006 (n=5) | 0.791 ± 0.021 (n=5) | 0.9853 | 5/8 |  |
| insdn | P2 | mlp | 0.966 ± 0.006 (n=5) | 0.867 ± 0.021 (n=5) | 0.9959 | 5/8 |  |
| insdn | P2 | rf | 0.981 ± 0.003 (n=5) | 0.911 ± 0.051 (n=5) | 0.9981 | 5/8 | 0.915 |
| insdn | P2 | svm | 0.962 ± 0.001 (n=5) | 0.831 ± 0.027 (n=5) | 0.9943 | 5/8 |  |
| insdn | P3 | base | 0.747 ± 0.064 (n=5) | 0.590 ± 0.065 (n=5) | 0.7990 | 5/8 |  |
| insdn | P3 | bilstm | 0.703 ± 0.010 (n=5) | 0.615 ± 0.014 (n=5) | 0.7567 | 5/8 |  |
| insdn | P3 | cnn | 0.701 ± 0.041 (n=5) | 0.580 ± 0.040 (n=5) | 0.7677 | 5/8 |  |
| insdn | P3 | ext | 0.732 ± 0.070 (n=5) | 0.597 ± 0.050 (n=5) | 0.7979 | 5/8 | 0.583 |
| insdn | P3 | hgb | 0.705 ± 0.001 (n=5) | 0.652 ± 0.009 (n=5) | 0.8203 | 5/8 | 0.617 |
| insdn | P3 | knn | 0.702 (n=1) | 0.601 (n=1) | 0.7604 | 5/8 |  |
| insdn | P3 | lr | 0.653 (n=1) | 0.539 (n=1) | 0.7213 | 5/8 |  |
| insdn | P3 | mlp | 0.717 ± 0.017 (n=5) | 0.600 ± 0.042 (n=5) | 0.7826 | 5/8 |  |
| insdn | P3 | rf | 0.689 ± 0.002 (n=5) | 0.680 ± 0.005 (n=5) | 0.7569 | 5/8 | 0.696 |
| insdn | P3 | svm | 0.716 (n=1) | 0.567 (n=1) | 0.7949 | 5/8 |  |
| insdn | P3P5 | hgb | 0.785 ± 0.316 (n=5) | 0.507 ± 0.162 (n=5) | 0.8236 | 2/5 |  |
| insdn | P3P5 | knn | 0.809 ± 0.319 (n=5) | 0.527 ± 0.147 (n=5) | 0.8109 | 2/5 |  |
| insdn | P3P5 | lr | 0.781 ± 0.333 (n=5) | 0.502 ± 0.175 (n=5) | 0.8154 | 2/5 |  |
| insdn | P3P5 | rf | 0.803 ± 0.342 (n=5) | 0.520 ± 0.165 (n=5) | 0.8270 | 2/5 |  |
| insdn | P3P5 | svm | 0.794 ± 0.303 (n=5) | 0.486 ± 0.140 (n=5) | 0.7915 | 2/5 |  |
| insdn | P3g | hgb | 0.839 ± 0.014 (n=5) | 0.747 ± 0.031 (n=5) | 0.9688 | 5/8 |  |
| insdn | P3g | knn | 0.786 (n=1) | 0.639 (n=1) | 0.9185 | 5/8 |  |
| insdn | P3g | lr | 0.635 (n=1) | 0.548 (n=1) | 0.7110 | 5/8 |  |
| insdn | P3g | rf | 0.908 ± 0.002 (n=5) | 0.792 ± 0.021 (n=5) | 0.9699 | 5/8 |  |
| insdn | P3g | svm | 0.889 (n=1) | 0.674 (n=1) | 0.9727 | 5/8 |  |
| insdn | P4 | hgb | 0.951 ± 0.009 (n=5) | 0.951 ± 0.009 (n=5) | 0.9067 | 1/1 |  |
| insdn | P4 | knn | 0.911 (n=1) | 0.911 (n=1) | 0.8366 | 1/1 |  |
| insdn | P4 | lr | 0.966 (n=1) | 0.966 (n=1) | 0.9341 | 1/1 |  |
| insdn | P4 | rf | 0.935 ± 0.011 (n=5) | 0.935 ± 0.011 (n=5) | 0.8778 | 1/1 |  |
| insdn | P4 | svm | 0.961 (n=1) | 0.961 (n=1) | 0.9247 | 1/1 |  |
| insdn | P5 | base | 0.789 ± 0.316 (n=5) | 0.505 ± 0.084 (n=5) | 0.8574 | 3/7 |  |
| insdn | P5 | bilstm | 0.770 ± 0.355 (n=5) | 0.492 ± 0.115 (n=5) | 0.8232 | 3/7 |  |
| insdn | P5 | cnn | 0.774 ± 0.372 (n=5) | 0.555 ± 0.139 (n=5) | 0.8452 | 3/7 |  |
| insdn | P5 | ext | 0.828 ± 0.485 (n=4) | 0.529 ± 0.191 (n=4) | 0.8150 | 3/7 |  |
| insdn | P5 | hgb | 0.828 ± 0.490 (n=4) | 0.515 ± 0.247 (n=4) | 0.8184 | 3/7 | 0.568 |
| insdn | P5 | knn | 0.789 ± 0.349 (n=5) | 0.517 ± 0.078 (n=5) | 0.8410 | 3/7 |  |
| insdn | P5 | lr | 0.769 ± 0.332 (n=5) | 0.511 ± 0.112 (n=5) | 0.8328 | 3/7 |  |
| insdn | P5 | mlp | 0.804 ± 0.310 (n=5) | 0.534 ± 0.117 (n=5) | 0.8680 | 3/7 |  |
| insdn | P5 | rf | 0.784 ± 0.380 (n=5) | 0.535 ± 0.171 (n=5) | 0.8506 | 3/7 | 0.572 |
| insdn | P5 | svm | 0.779 ± 0.344 (n=5) | 0.509 ± 0.144 (n=5) | 0.8206 | 3/7 |  |
| insdn | XCAP:META>OVS | hgb | 0.263 ± 0.038 (n=5) | 0.211 ± 0.030 (n=5) | 0.3887 | 4/5 |  |
| insdn | XCAP:META>OVS | knn | 0.375 ± 0.000 (n=5) | 0.405 ± 0.001 (n=5) | 0.4947 | 4/5 |  |
| insdn | XCAP:META>OVS | lr | 0.358 ± 0.022 (n=5) | 0.290 ± 0.018 (n=5) | 0.4606 | 4/5 |  |
| insdn | XCAP:META>OVS | rf | 0.331 ± 0.035 (n=5) | 0.406 ± 0.030 (n=5) | 0.4727 | 4/5 | 0.432 |
| insdn | XCAP:META>OVS | svm | 0.396 ± 0.035 (n=5) | 0.325 ± 0.045 (n=5) | 0.5085 | 4/5 |  |
| insdn | XCAP:OVS>META | hgb | 0.369 ± 0.002 (n=5) | 0.369 ± 0.002 (n=5) | 0.4251 | 5/5 |  |
| insdn | XCAP:OVS>META | knn | 0.323 ± 0.004 (n=5) | 0.323 ± 0.004 (n=5) | 0.4286 | 5/5 |  |
| insdn | XCAP:OVS>META | lr | 0.365 ± 0.004 (n=5) | 0.365 ± 0.004 (n=5) | 0.4289 | 5/5 |  |
| insdn | XCAP:OVS>META | rf | 0.344 ± 0.013 (n=5) | 0.344 ± 0.013 (n=5) | 0.4253 | 5/5 | 0.332 |
| insdn | XCAP:OVS>META | svm | 0.372 ± 0.000 (n=5) | 0.372 ± 0.000 (n=5) | 0.4239 | 5/5 |  |
| lan | LOTO | base | 0.911 ± 0.045 (n=5) | 0.911 ± 0.045 (n=5) | 0.9814 | 6/6 |  |
| lan | LOTO | cnn | 0.916 ± 0.059 (n=5) | 0.916 ± 0.059 (n=5) | 0.9820 | 6/6 |  |
| lan | LOTO | ext | 0.920 ± 0.046 (n=5) | 0.920 ± 0.046 (n=5) | 0.9814 | 6/6 | 0.893 |
| lan | LOTO | hgb | 0.914 ± 0.021 (n=25) | 0.914 ± 0.021 (n=25) | 0.9823 | 6/6 | 0.887 |
| lan | LOTO | knn | 0.914 ± 0.017 (n=25) | 0.914 ± 0.017 (n=25) | 0.9889 | 6/6 |  |
| lan | LOTO | lr | 0.884 ± 0.019 (n=25) | 0.884 ± 0.019 (n=25) | 0.9674 | 6/6 |  |
| lan | LOTO | mlp | 0.910 ± 0.063 (n=5) | 0.910 ± 0.063 (n=5) | 0.9788 | 6/6 |  |
| lan | LOTO | rf | 0.912 ± 0.024 (n=25) | 0.912 ± 0.024 (n=25) | 0.9885 | 6/6 | 0.882 |
| lan | LOTO | svm | 0.887 ± 0.020 (n=25) | 0.887 ± 0.020 (n=25) | 0.9746 | 6/6 |  |
| lan | P2 | base | 0.932 ± 0.015 (n=3) | 0.932 ± 0.015 (n=3) | 0.9877 | 6/6 |  |
| lan | P2 | cnn | 0.928 ± 0.031 (n=3) | 0.928 ± 0.031 (n=3) | 0.9869 | 6/6 |  |
| lan | P2 | ext | 0.935 ± 0.008 (n=3) | 0.935 ± 0.008 (n=3) | 0.9877 | 6/6 | 0.899 |
| lan | P2 | hgb | 0.935 ± 0.002 (n=5) | 0.935 ± 0.002 (n=5) | 0.9874 | 6/6 | 0.902 |
| lan | P2 | knn | 0.946 ± 0.001 (n=5) | 0.946 ± 0.001 (n=5) | 0.9932 | 6/6 |  |
| lan | P2 | lr | 0.863 ± 0.003 (n=5) | 0.863 ± 0.003 (n=5) | 0.9702 | 6/6 |  |
| lan | P2 | mlp | 0.936 ± 0.005 (n=3) | 0.936 ± 0.005 (n=3) | 0.9882 | 6/6 |  |
| lan | P2 | rf | 0.952 ± 0.001 (n=5) | 0.952 ± 0.001 (n=5) | 0.9940 | 6/6 | 0.899 |
| lan | P2 | svm | 0.893 ± 0.002 (n=5) | 0.893 ± 0.002 (n=5) | 0.9765 | 6/6 |  |

## Do the v11 claims hold so far?

Automatic first reading only (thresholds are rules of thumb); check the numbers above.

- **InSDN is inflated under the random split (RF P2 >> P3, P5, cross-capture)**: consistent with v11. RF seen-class macro-F1: P2 0.911, P3 0.68, P5 0.535, OVS>META 0.344, META>OVS 0.406 (v11: 0.915 / 0.696 / 0.572 / 0.332 / 0.432).
- **LAN-SDN-NIDS holds up (RF P2 ≈ leave-one-topology-out)**: consistent with v11. RF: P2 0.952, LOTO 0.912 (v11: 0.899 / 0.882).
- **CIC-IDS2017 falls under time order (RF P2 >> P3)**: not enough results yet. RF: P2 None, P3 None (v11: 0.859 / 0.547).
- **SDN-DDoS Traffic is at chance**: not enough results yet. RF: P2 None, held-out switches None (v11: 0.500 / 0.500).
- **ASEADOS-SDN-IoT: moderate behavioural scores (identifiers do the work)**: consistent with v11. RF: P2 0.683, P3 0.602, P5 0.487 (v11: 0.630 / 0.638 / 0.547); see the identifier probes below.
- **SDNFlow (new dataset): random vs host-pair-disjoint**: not enough results yet. RF: P2 None, P5 None. No v11 reference; a large gap would put it with InSDN, a small one with LAN.
- **The proposed (extended) hybrid does not beat the random forest**: consistent with v11. ext − RF (supported macro-F1, paired seeds): aseados P2 -0.038 (n=3); aseados P3 +0.005 (n=3); aseados P5 +0.002 (n=3); insdn P2 -0.011 (n=5); insdn P3 +0.043 (n=5); insdn P5 -0.002 (n=4); lan LOTO -0.012 (n=1); lan P2 -0.018 (n=3)

## Identifier probes (one-column decision tree, macro-F1 over seen classes)

| dataset | split | best identifier | its F1 | best behavioural | its F1 |
|---|---|---|---|---|---|
| aseados | P1_random_raw | id:Timestamp | 1.0 | Bwd Pkts/s | 0.470 |
| aseados | P3_time_dedup | id:Timestamp | 0.6827510135691919 | Bwd Pkts/s | 0.424 |
| cic2017 | P1_random_raw | id:Destination Port | 0.40031447143468313 | Average Packet Size | 0.675 |
| cic2017 | P3_time_dedup | id:Destination Port | 0.19214659821375996 | Total Length of Fwd Packets | 0.397 |
| insdn | P1_random_raw | id:Timestamp | 1.0 | Init Bwd Win Byts | 0.661 |
| insdn | P3_time_dedup | id:Timestamp | 0.7487542406533301 | Init Bwd Win Byts | 0.549 |
| lan | P1_random_raw | topology | 0.16356395085350464 | fw_bytes | 0.580 |
| sdnddos | P1_random_raw | id:dst_ip | 0.4964628177736742 | packet_per_massg | 0.501 |
| sdnflow | P1_random_raw | id:ipv4_src | 1.0 | tot_len_pkts | 0.712 |

## Random-forest ladder (identifiers / duplicates), macro-F1 seen

| dataset | variant | macro-F1 seen | v11 (InSDN) |
|---|---|---|---|
| aseados | P1_ident | 1.000 ± 0.000 (n=5) |  |
| aseados | P1_noident | 0.685 ± 0.003 (n=5) |  |
| aseados | P2_ident | 1.000 ± 0.000 (n=5) |  |
| aseados | P3_ident | 0.776 ± 0.039 (n=5) |  |
| cic2017 | P1_ident | 0.965 ± 0.002 (n=5) |  |
| cic2017 | P1_noident | 0.957 ± 0.002 (n=5) |  |
| cic2017 | P2_ident | 0.952 ± 0.003 (n=5) |  |
| cic2017 | P3_ident | 0.563 ± 0.001 (n=5) |  |
| insdn | P1_ident | 0.965 ± 0.063 (n=5) | 0.935 |
| insdn | P1_noident | 0.903 ± 0.042 (n=5) | 0.902 |
| insdn | P2_ident | 0.966 ± 0.033 (n=5) |  |
| insdn | P3_ident | 0.742 ± 0.008 (n=5) | 0.769 |
| lan | P1_ident | 0.960 ± 0.001 (n=5) |  |
| lan | P1_noident | 0.951 ± 0.001 (n=5) |  |
| lan | P2_ident | 0.961 ± 0.001 (n=5) |  |
| sdnddos | P1_ident | 0.501 ± 0.000 (n=5) |  |
| sdnddos | P1_noident | 0.499 ± 0.001 (n=5) |  |
| sdnddos | P2_ident | 0.501 ± 0.000 (n=5) |  |
| sdnflow | P1_ident | 1.000 ± 0.000 (n=5) |  |
| sdnflow | P1_noident | 0.999 ± 0.000 (n=5) |  |
| sdnflow | P2_ident | 1.000 ± 0.000 (n=5) |  |
| sdnflow | P2_noagg | 0.892 ± 0.001 (n=5) |  |
| sdnflow | P5_noagg | 0.755 ± 0.081 (n=5) |  |

## Training cap (v11 style) vs full data, macro-F1 supported

| dataset | protocol | model | capped | full |
|---|---|---|---|---|
| insdn | P2 | rf | 0.969 ± 0.007 (n=5) | 0.981 ± 0.003 (n=5) |