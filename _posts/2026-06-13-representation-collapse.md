---
title: "representation collapse"
date: 2026-06-13
permalink: /representation-collapse/
excerpt: "If I’d picked a training run by looking at the loss curve alone, I’d have picked the one that scored 0.1% on ImageNet."
read_time: false
tags:
  - Self-Supervised Learning
  - Representation Learning
  - Deep Learning
---

*5 min read · Self-Supervised Learning · Representation Learning · Deep Learning*

If I’d picked a training run by looking at the loss curve alone, I’d have picked the one that scored 0.1% on ImageNet.

Have a look at the red curve in [Figure 2 of the SimSiam paper](https://arxiv.org/pdf/2011.10566#page=3). The loss drops almost immediately to the lowest value it can possibly reach. It stays there for the rest of training.

The plot right next to it is the giveaway. The network is producing essentially the same vector for every image.

That’s **representation collapse**. What bothered me when I first started reading about self-supervised learning was how easy it seemed to get there. If we teach a network to agree with itself, why doesn’t every image become the same vector?

## 1. A perfectly good way to get zero loss

Take the photograph of the dog with the red collar from [my last post](/what-happens-to-information-inside-a-neural-network/). Crop it a little for one view and change the colours for another. I’d like the network to recognise that the two views came from the same photograph.

Call the views *x*₁ and *x*₂. Pass both through the same encoder *f*<sub>θ</sub>.

*z*₁ = *f*<sub>θ</sub>(*x*₁) and *z*₂ = *f*<sub>θ</sub>(*x*₂)

For now, let’s use the simplest loss I can think of, the squared distance between the two vectors.

*L* = ‖*z*₁ − *z*₂‖²

Suppose the encoder ignores the image and always returns the same vector *c*. Here’s what that might look like with three numbers per image.

| Image | One possible encoding | After collapse |
| --- | --- | --- |
| Dog | [0.8, 0.2, 0.5] | [0.5, 0.5, 0.5] |
| Cat | [0.7, 0.3, 0.4] | [0.5, 0.5, 0.5] |
| Car | [0.1, 0.9, 0.2] | [0.5, 0.5, 0.5] |
| Mountain | [0.3, 0.1, 0.9] | [0.5, 0.5, 0.5] |

For every pair, *L* = ‖*c* − *c*‖² = 0. I could replace the entire dataset with random noise and still get a perfect score.

I’d asked the network to bring two views of the dog together. I’d forgotten to give it a reason to keep the car apart.

## 2. Where labels help

In supervised classification, the problem shows up pretty quickly. If the dog and the car produce identical vectors, a classifier that sees only those vectors has to give both the same prediction. At least one answer will be wrong. On a balanced dataset of 1,000 classes, predicting the same class every time gets you 0.1% accuracy.

Without labels, where does the pressure to tell images apart come from?

## 3. SimCLR gives the dog some competition

Let’s put 256 photographs in a batch and use [SimCLR](https://arxiv.org/abs/2002.05709) to make two views of each. Pick one view of the dog. Among the other 511 views, exactly one came from the same photograph. The other 510 count as negatives, including any other dogs that happen to be in the batch.

The model has to pick out the matching view. I find the NT-Xent loss easier to read in two steps. First, turn the cosine similarity of two projected vectors into a weight, using temperature *τ*.

*w*<sub>ij</sub> = exp(cos(*z*ᵢ, *z*ⱼ) / *τ*)

For view *i*, divide the weight of its match *j* by the total weight of all the candidates. The loss is the negative log of that fraction.

*L*<sub>ij</sub> = −ln(*w*<sub>ij</sub> / ∑<sub>k ≠ i</sub> *w*<sub>ik</sub>)

Now give every image the same nonzero vector. Every cosine similarity is 1, so all 511 weights are equal. The correct view gets exactly 1/511 of the total.

**−ln(1/511) = ln(511) ≈ 6.24**

The model can do better by giving the matching view a larger share. That made sense to me. Then I came across BYOL.

## 4. What happens if we remove the negatives?

[BYOL](https://arxiv.org/abs/2006.07733) learns without explicitly comparing the dog to any other image. An online network takes one view and uses a predictor to estimate what a target network produces for the other view.

Gradients stop at the target. After each step, the target weights move a little towards the corresponding online weights. That’s an exponential moving average, with *m* close to 1.

*θ*<sub>target</sub> ← *mθ*<sub>target</sub> + (1 − *m*)*θ*<sub>online</sub>

[SimSiam](https://arxiv.org/abs/2011.10566) goes a step further. It drops the moving-average network, shares the encoder across the two views and keeps the predictor and the stop-gradient operation.

Here’s the part I’d pay attention to, written in PyTorch. The encoder gives us `z1` and `z2`. The predictor turns them into `p1` and `p2`.

```python
import torch.nn.functional as F

def D(p, z):
    return -F.cosine_similarity(
        p, z.detach(), dim=1
    ).mean()

loss = 0.5 * (
    D(p1, z2) + D(p2, z1)
)
```

Delete `.detach()` and run the same inputs through the same weights. You’ll get exactly the same loss. The difference shows up when you call `backward()`. With `.detach()`, each term treats its target as fixed. The other term swaps the roles of the two views.

That’s the only change between the two runs at the start of this post. After 100 epochs of pretraining, Chen and He froze the features and trained a linear classifier on ImageNet.

| SimSiam setup | Top-1 accuracy |
| --- | ---: |
| With stop-gradient | 67.7% ± 0.1% |
| Without stop-gradient | 0.1% |

The red curve hit −1, the minimum for negative cosine similarity. The standard deviation of the normalised features across images also fell to nearly zero.

Poor accuracy alone wouldn’t have told us the features had collapsed. The flat line at zero did.

What clicked for me was that the loss still allows a constant solution in both runs. Changing where the gradients flow changes which solution training reaches. Whether stop-gradient helps depends on the rest of the setup, including the predictor and normalisation.

## 5. DINO can go wrong in two directions

In [DINO](https://arxiv.org/abs/2104.14294), a student tries to match a moving-average teacher’s predictions across different views. Imagine the teacher has just four outputs.

It could put almost all the probability on the first output for every image, giving us something close to `[1, 0, 0, 0]`. Or it could give every image the same uniform distribution, `[0.25, 0.25, 0.25, 0.25]`. Either way, swapping a dog for a car makes no difference.

DINO adjusts the teacher’s raw scores *g*<sub>t</sub>(*x*) before turning them into probabilities.

*P*<sub>t</sub>(*x*) = softmax((*g*<sub>t</sub>(*x*) − *c*) / *τ*<sub>t</sub>)

**Centring** subtracts a running average *c* of the teacher’s raw scores, which discourages any one output from dominating across images. On its own, this can push predictions towards uniformity. **Sharpening** uses a low temperature *τ*<sub>t</sub> to accentuate the differences that remain.

Given how little supervision goes into this, I still find it surprising how closely some of DINO’s attention maps follow object boundaries.

## 6. What if every vector is different?

Imagine collecting 10,000 distinct embeddings, each 768 numbers long. Almost all their variation might still fit into just 20 directions.

This is where I’d reach for [singular value decomposition](/why-svd-is-the-most-beautiful-idea-ive-encountered-in-ML/). Stack the embeddings as rows, subtract the mean of each column and decompose the resulting matrix *Z* = *UΣV*ᵀ.

Here are three hypothetical sets of singular values.

| Value | Spread out | Partial collapse | Complete collapse |
| --- | ---: | ---: | ---: |
| σ₁ | 100 | 100 | 0 |
| σ₂ | 95 | 45 | 0 |
| σ₃ | 89 | 2 | 0 |
| σ₄ | 82 | 0.01 | 0 |
| σ₅ | 76 | 0 | 0 |
| Rest | Gradual decay | 0 | 0 |

In the last column, subtracting the mean leaves an entire matrix of zeros. In the middle one, the vectors can all be different while most of their variation lies along just two directions.

Even methods with negative examples can suffer from [dimensional collapse](https://arxiv.org/abs/2110.09348). Whether that hurts depends on what disappeared. A task might genuinely need very few dimensions.

## 7. VICReg puts the requirements into the loss

[VICReg](https://arxiv.org/abs/2105.04906) appeals to me because I can point to the part of the loss that deals with each problem.

*L* = *λL*<sub>inv</sub> + *μL*<sub>var</sub> + *νL*<sub>cov</sub>

| Term | What it penalises |
| --- | --- |
| Invariance | Two views of the same image ending up far apart |
| Variance | A coordinate’s standard deviation across the batch falling below a threshold |
| Covariance | Large off-diagonal entries in the covariance matrix |

Why bother with the last term? Imagine taking one number that varies nicely across images and copying it into all 768 coordinates. Every coordinate could pass the variance test. You’d still have only one number’s worth of variation.

## 8. Is avoiding collapse enough?

I could assign every photograph a random vector and save the results in a lookup table. With enough images, I could get a lovely spread of singular values. Good luck finding another picture of the same dog.

The example I keep coming back to is a video of someone opening a door. Play it backwards and they’re closing it. The frames are identical. Only their order has changed.

A model that averages features extracted independently from each frame will give both clips exactly the same vector. It might still distinguish thousands of other videos perfectly well.

That’s why, even after checking the loss curve and the singular values, I’d still play the clip backwards.

**Can the model tell me which way the door moved?**
