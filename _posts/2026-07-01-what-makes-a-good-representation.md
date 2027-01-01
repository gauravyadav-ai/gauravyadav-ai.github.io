---
title: "What Makes a Good Representation?"
date: 2026-07-01
permalink: /what-makes-a-good-representation/
excerpt: "I move a dog 32 pixels to the right. The model gives me exactly the same answer. Should I be pleased?"
read_time: false
tags:
  - Representation Learning
  - Computer Vision
  - Self-Supervised Learning
---

*5 min read · Representation Learning · Computer Vision · Self-Supervised Learning*

I move a dog 32 pixels to the right. The model gives me exactly the same answer. Should I be pleased?

If I asked what breed it was, yes. If I asked for a segmentation mask, I’m now labelling a patch of grass as part of the dog.

Working on semantic segmentation has made me a little wary of a phrase I see in research papers. *Our model learns better visual representations.* Sometimes the evidence is a higher ImageNet score. Sometimes it’s an attention map that traces the outline of an animal.

I’d happily trade a little classification accuracy for a model that gets the boundary around the dog’s ears right. Someone building a breed classifier might think that’s a terrible trade.

## 1. What goes into those 768 numbers?

Let’s go back to [the dog with the red collar](/what-happens-to-information-inside-a-neural-network/). Suppose an encoder takes the photograph *x* and gives me a single vector.

*z* = *f*<sub>θ</sub>(*x*)

We’ve gone from 150,528 values in a 224 × 224 RGB image to a vector of length 768. What can I get back out of it?

Does the vector tell me the dog is a golden retriever? Could I use it to find the *same* retriever in another photograph? Could I tell where the fur ends and the grass begins?

It’s easy to say we should discard irrelevant details. I find it much harder to name one I’m comfortable throwing away.

## 2. What can I safely change?

I brighten the photograph, flip it horizontally and crop out a bit of the lawn. As long as I can still see the dog, I’d expect the breed prediction to stay much the same.

That’s **invariance**. If *T* transforms the image and *f* makes the prediction, I want

*f*(*T*(*x*)) ≈ *f*(*x*).

SimCLR encourages two augmented views of the same photograph to end up close together in its projection space. That puts a fair bit of responsibility on whoever chooses the augmentations.

Take a traffic light. Crop the image so tightly around the lit bulb that I can’t use its position as a clue. If my representation also ignores the difference between red and green, what have I left the classifier to work with?

## 3. Sometimes the answer should move

Back to the 32-pixel shift. Imagine sliding the whole photograph to the right, keeping the dog fully in frame.

| Task | What I’d like to happen |
| --- | --- |
| Classification | The breed stays the same. |
| Detection | The bounding box moves 32 pixels right. |
| Segmentation | The mask moves with the dog. |
| Pose estimation | Each visible keypoint shifts to the right. |
| Tracking | The location changes and the dog keeps its identity. |

When a change to the input produces a corresponding change to the output, we call it **equivariance**.

*f*(*T*(*x*)) = *T′*(*f*(*x*))

The little prime on *T′* earns its place here. If my mask is a quarter of the image width and height, a shift of 32 image pixels corresponds to eight cells on the mask.

I want the model to know it’s the same dog and to notice that it moved. Different parts of a representation can help me do both.

## 4. Two identical scores, two very different results

In their [2020 paper on contrastive learning](https://proceedings.mlr.press/v119/wang20k.html), Wang and Isola describe two properties of embeddings normalised to unit length.

**Alignment** asks how close two views of the same image are. Call those views *x* and *x*⁺, and let *d* be the Euclidean distance between their embeddings. One measure of alignment is the average squared distance over these pairs.

*L*<sub>align</sub> = E[*d*(*x*, *x*⁺)²]

**Uniformity** asks how evenly the embeddings spread over the unit sphere. For independently sampled images *x* and *y*, and a positive constant *t*, the authors use

*L*<sub>uniform</sub> = log E[exp(−*t* *d*(*x*, *y*)²)].

Lower is better for both losses. Map every image to the same point, as in [my example of representation collapse](/representation-collapse/), and you get perfect alignment and the worst possible uniformity loss.

But here’s what the two scores can miss. Take four photographs, two of dogs and two of cars. Each is equally likely to be sampled. Suppose every augmented view of a photograph lands exactly on its original point. Now swap the positions of one dog and one car.

<img class="align-center" src="/images/representation-geometry.svg" alt="Two unit circles with four points each. In A, dogs are on the left and cars on the right. In B, dogs and cars alternate around the circle." />

Alignment is still perfect. The four points occupy exactly the same positions, so the distribution of distances and the uniformity score are unchanged.

In A, I can separate the dogs from the cars with a straight line. In B, try drawing one. The line segment joining the dogs crosses the one joining the cars right at the centre.

That’s what I mean by **discriminability**. How easy is it to make the distinction I care about? If the two dogs are golden retrievers, I’d group them together for breed classification. If I’m looking for my missing dog, I need to tell them apart.

## 5. Where I’d look for the dog’s ears

In a [ViT-B/16](https://arxiv.org/abs/2010.11929), a 224 × 224 image splits into 14 × 14 = 196 patches. Each patch covers 16 × 16 pixels. Alongside the patch tokens, the model carries a class token called CLS.

| Features | Shape for one image |
| --- | --- |
| CLS token | 1 × 768 |
| Patch tokens | 196 × 768 |
| The same patch tokens laid out as a grid | 14 × 14 × 768 |

The CLS vector might be all I need for classification. For segmentation, I’d start with the grid. I can point to the patch that straddles the tip of the dog’s ear. The harder question is which of the 256 pixels in that patch belong to the ear.

This is why the attention maps in [DINO](https://arxiv.org/abs/2104.14294) caught my eye. Some heads picked out object boundaries even though the model had never seen a segmentation mask during training. I’d still want to measure how closely a predicted mask follows the ear.

## 6. Five ways to train on the same photograph

When I read these papers, I try to picture what each model would have to do with that one photograph.

| Method | What the model has to do |
| --- | --- |
| [SimCLR](https://arxiv.org/abs/2002.05709) | Pick out the matching view among other views in the batch. |
| [MAE](https://arxiv.org/abs/2111.06377) | Reconstruct the pixels in masked patches. |
| DINO | Match a teacher’s predictions across different views. |
| [CLIP](https://arxiv.org/abs/2103.00020) | Match images to their captions. |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | Predict the representations of hidden regions from visible context. |

Cover up the ear. MAE has to predict pixel values there. I-JEPA has to predict the features a target encoder produces for that region. How much the exact texture of the fur matters now depends on what the target encoder preserves.

And a caption like *a golden retriever sitting on grass* could be a perfectly good match for the photo even if I’d cropped the ear out entirely.

## 7. How I’d compare two backbones

I’d freeze both models first and compare intermediate layers as well as the final one. For each task, I’d use the same data, the same kind of prediction head and the same training budget.

| Test | What I’d look for |
| --- | --- |
| Linear probe | Can a linear classifier read out the breed? |
| k-nearest neighbours | Which images end up close together? |
| Segmentation | How closely does the mask follow the outline? |
| Detection | Can I locate each dog when there are several? |
| Depth estimation | Can I recover the geometry of the scene? |
| Image retrieval | Can I find the same dog in a different setting? |
| Few-shot learning | How far can I get with a handful of labels? |
| Distribution shift | What happens when I move from sunny lawns to dimly lit rooms? |
| Full fine-tuning | How well can the whole model adapt? |

For segmentation, I’d look at the overlap between the predicted and true masks, then zoom in on the errors around the boundary. On a large dog, getting most of the torso right can hide quite a few mistakes around the ears.

Only then would I fine-tune both models. With a frozen backbone, I’m testing what a simple decoder can read out of a particular layer. Once I let the backbone learn from the masks too, I’m testing how well it adapts. I’d like to know both.

## 8. The question can come later

In my last post, I ended with a video of someone opening a door. Play it backwards and they’re closing it. A model that averages features extracted independently from each frame gives both clips the same vector.

For finding all the clips filmed in the hallway, that might work beautifully.

Now imagine asking, after an hour of footage, *“Who left the door open when the dog got out?”*

The person who opened it might have walked away half an hour earlier. I’d need to identify them, keep track of the door and check whether anyone closed it in between.

That’s the part of representation learning I find hardest. I have to decide what the model can afford to forget before I know the question. If two events have become identical in the only representation I’ve kept, no classifier working from that representation alone can tell them apart.

So when I read that a model learns better representations, I now have three questions.

*Better at preserving what?*

*Better at ignoring what?*

*And better for whom?*
