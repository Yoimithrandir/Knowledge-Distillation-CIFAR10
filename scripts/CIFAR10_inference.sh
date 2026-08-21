#选择模型，在测试集上测试

python CIFAR10_Inference.py --model PlainNet20  --model_path checkpoints/CIFAR10/PlainNet20_distill_from_ResNet56/epoch_180.pth --target_class 3 --bias_value  0
#python CIFAR10_Inference.py --model ResNet20  --model_path checkpoints/CIFAR10/ResNet20_distill_from_ResNet56_ex_3/epoch_180.pth --target_class 3 --bias_value  0