Ablation experiments (all with 20 epochs, constant lr = 1e-3, no lr scheduler).
Main comparison HourGlass vs U-Net (run_exp.py, 30 epochs + scheduler) is NOT here:
it is in the output_<Model>_<features>_<depth>_aug_seed<N> folders.

1_frameSplit_noBN/            Original template: frame-level train/test split (DATA LEAKAGE),
                              no validation set, no BatchNorm, no augmentation.
                              Contains the first runs (output, outputunet, outputhourglass)
                              and the 5 configurations of the first run_exp.py.
2_UNet64-4_noBN_noAug/        Video-level split + validation. No BN, no augmentation.
3_UNet64-4_noBN_aug/          Video-level split. No BN, with augmentation -> training "dead" (flat loss).
4_UNet64-4_BN_noAug_seed42/   Video-level split. BN, no augmentation, seed 42.   } paired comparison
5_UNet64-4_BN_aug_seed42/     Video-level split. BN, with augmentation, seed 42. } (same seed)
6_UNet64-4_BN_aug_noSeed/     Video-level split. BN, with augmentation, no seed (first BN run).

U-Net (64,4) = features 64, depth 4.
These folders were renamed: predict.py can no longer find them by name.
