# Day 8 — Core concepts

## 1. Why MLPs struggle with images
An MLP flattens the image, so it has no idea which pixels are neighbours. It needs a separate weight for every pixel, and the same pattern in a different position looks completely new. That means many parameters, poor generalisation, and no built-in tolerance to shifts.

## 2. Convolution
A small filter (kernel), e.g. 3×3, slides across the image. At each position it computes a weighted sum of the patch, producing a **feature map** that shows where the pattern appears. Two key properties:
- **Local connectivity:** each output looks at a small neighbourhood.
- **Weight sharing:** the same filter is used everywhere, so the parameter count doesn't depend on image size. Here: 32 filters × (9 weights + 1 bias) = 320 parameters for the whole first layer.

Output size = (input − kernel + 2 × padding) / stride + 1. "Same" padding (1 for a 3×3 kernel) keeps the size.

## 3. Channels
Input images have channels (1 for grayscale, 3 for RGB). A conv layer with 64 filters outputs 64 channels, each one a feature map. A filter in layer 2 spans all 32 input channels: 3 × 3 × 32 weights.

## 4. Pooling
Max pooling (2×2) keeps the strongest response in each window, halving width and height. It reduces computation, enlarges what later layers "see" (their receptive field), and adds tolerance to small shifts. Modern networks sometimes use strided convolutions instead.

## 5. Receptive field and feature hierarchy
Each layer sees a larger area of the original image. Early layers detect edges and textures, middle layers detect shapes and parts, and deep layers detect whole objects. This hierarchy is why pretrained features transfer: edges are useful for almost any image task.

## 6. Batch normalisation
Normalises each channel's activations over the mini-batch, then learns a scale and shift. It stabilises and speeds up training and allows higher learning rates. At inference it uses running averages, so call `model.eval()`. Frozen pretrained layers should keep their stored statistics.

## 7. Classic CNN architectures
- **LeNet (1998):** digits; the conv → pool → dense pattern.
- **AlexNet (2012):** ReLU, dropout, GPUs; the start of the deep-learning boom.
- **VGG:** stacks of 3×3 convolutions.
- **ResNet:** skip connections (output = F(x) + x) make very deep networks trainable by letting gradients flow.
- **EfficientNet, ConvNeXt:** scaled and modernised CNNs.
- **Vision Transformers (ViT):** attention over image patches instead of convolutions.

## 8. Transfer learning
Reuse a model trained on a large task (usually ImageNet) for a new task.
- **Feature extraction:** freeze the backbone and train only a new head. Best with very little data or a very similar task.
- **Fine-tuning:** unfreeze some or all layers and train with a small learning rate (e.g. 10× lower) so pretrained features aren't destroyed. Often you fine-tune only the later layers, since early layers learn generic edges.
- **When it helps most:** large, diverse pretraining; a related target task; scarce labels. In this project the pretraining was small, so gains were about 1 point. With ImageNet backbones on natural images, gains are usually much larger.

## 9. Data augmentation
Random flips, crops, shifts, rotations and colour jitter create new training examples and teach invariances. Apply them to the training set only, and only transformations that keep the label (a horizontal flip is fine for clothes, but not for digits like 2 or 7).

## 10. PyTorch essentials
`nn.Module` with `forward()`; `loss.backward()` computes all gradients (autograd); `optimizer.step()` updates the weights; `optimizer.zero_grad()` clears old gradients. Use `model.train()` vs `model.eval()` (affects dropout and batch norm) and `torch.no_grad()` for inference. `requires_grad = False` freezes parameters.

## 11. Experimental rigour
Small differences (under 1 point) can be noise. Run several random seeds and report the mean ± standard deviation. Here, 3 seeds showed transfer gains were consistent but small.

## Interview questions to practise
1. Why do CNNs work better than MLPs on images? Explain weight sharing and local connectivity.
2. Calculate the output size and parameter count of a conv layer (e.g. 3×3, 64 filters, on 32 input channels).
3. What does max pooling do? What are the alternatives?
4. What is a receptive field, and how does it grow with depth?
5. What does batch normalisation do, and how does it behave differently in training and inference?
6. Explain ResNet skip connections and why they help very deep networks.
7. Feature extraction vs fine-tuning: when would you use each?
8. Why use a lower learning rate when fine-tuning?
9. Transfer learning gave you only a 1% gain. What might explain that?
10. Which data augmentations would you use for clothing images vs handwritten digits, and why?
