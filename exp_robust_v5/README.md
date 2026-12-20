# Second expanded-data architecture

ResNet-50 uses exactly the verified expanded manifest and protocol in [exp_robust_v4](../exp_robust_v4/README.md). Initialization is clean ImageNet weights, training seed is 1337, and the time cap is 0.8 hours with the same early stopping. Source-photo split seed is 91; legacy actor/video partitions remain fixed. This run is compared with the activated v3 ensemble and will not automatically replace it unless all declared overall and per-dataset checks pass.
