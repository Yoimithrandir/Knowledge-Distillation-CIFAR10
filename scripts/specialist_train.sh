python specialist_train.py \
--model ResNet56 \
--focus_classes 3 5 \
--generalist_path checkpoints/CIFAR10/ResNet56/epoch_180.pth \
--amp > logs/CIFAR10/specialist_ResNet56_focus_3_5.log
