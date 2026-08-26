#蒸馏命令
python -u distill_from_ensemble.py `
--model ResNet20  `
--distill `
--generalist_model ResNet56 `
--generalist_path checkpoints/CIFAR10/ResNet56/epoch_180.pth `
--amp  > logs/CIFAR10/ResNet20_distill_from_ResNet56_ensemble.log 2>&1 