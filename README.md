# Sports Image Classification with Transfer Learning

Classifying sports images into **7 classes** (football, basketball, chess, Formula 1, gymnastics, swimming, WWE) by fine-tuning four ImageNet-pretrained CNNs in PyTorch, then comparing them.

**Best result:** DenseNet121 reached **90.1% test accuracy**, with ResNet50 close behind at 89.7%.

## Approach

- **Data:** an `ImageFolder` dataset with separate train, validation and test splits. Images are resized to 224×224 (227×227 for AlexNet) and normalized with ImageNet mean and standard deviation.
- **Models:** VGG16, ResNet50, AlexNet and DenseNet121 from `torchvision`, all pretrained on ImageNet.
- **Classifier head:** each model's final layer is replaced with `Linear → ReLU → Dropout → Linear(10 → 7)`.
- **Training:** full fine-tuning (all layers trainable) with Adam and cross-entropy loss for 10 epochs on a GPU.
- **Tuning:** 4 hyperparameter combinations per architecture, 16 runs in total, varying the learning rate (1e-5 to 1e-1), weight decay (1e-4 to 0.1), dropout (0.3 to 0.7) and batch size (16 or 32).

## Results (best combination per architecture)

| Model | Learning rate | Weight decay | Dropout | Batch | Train acc. | Val acc. | **Test acc.** |
|---|---|---|---|---|---|---|---|
| **DenseNet121** | 1e-4 | 1e-3 | 0.5 | 16 | 76.1% | 91.8% | **90.1%** |
| **ResNet50** | 1e-4 | 1e-4 | 0.3 | 32 | 85.4% | 90.7% | **89.7%** |
| AlexNet | 1e-4 | 1e-4 | 0.3 | 32 | 92.9% | 85.8% | 81.0% |
| VGG16 | 1e-4 | 1e-2 | 0.5 | 16 | 69.8% | 76.7% | 71.4% |

The saved notebook keeps outputs only for these best runs. Training accuracy is measured with dropout active, which is why it can sit below validation accuracy.

## What the results show

- **A learning rate of 1e-4 won for every architecture.** Higher rates (1e-3 to 1e-1) were too aggressive for fine-tuning pretrained weights.
- **The newer architectures generalize better.** DenseNet121 and ResNet50 kept test accuracy close to validation accuracy.
- **AlexNet overfit.** It had the highest training accuracy (92.9%) but dropped to 81.0% on the test set.
- **VGG16 underfit** in 10 epochs with this small head.

## Interface

The last notebook cell is a small command-line tool. You pick one of the four trained models, enter an image path, and it shows the image with the predicted class. For example, a chess image from the test set is correctly predicted as `chess`.

## Tech stack

Python · PyTorch · torchvision · PIL · Matplotlib · Google Colab (GPU)

## How to run

1. Put the dataset in `Train_Test_file/Sports_Classes/` with `train/`, `val/` and `test/` folders, one subfolder per class. The images aren't included in this repo.
2. Install the dependencies: `pip install torch torchvision pillow matplotlib`
3. Run `Image_Classification_Project.ipynb`. A GPU is strongly recommended.

## Next steps

- Use a wider classifier head. The 10-unit hidden layer is a tight bottleneck.
- Add data augmentation (random crops, flips and color jitter), a learning-rate scheduler and early stopping.
- Report per-class precision and recall and a confusion matrix, not just accuracy.
- Compare full fine-tuning with freezing the backbone and training only the head.
