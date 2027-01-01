---
title: "What Happens to Information Inside a Neural Network?"
date: 2026-05-20
permalink: /what-happens-to-information-inside-a-neural-network/
excerpt: "A network recognises a dog in a photograph. Could you still tell, from its final embedding, what colour the dog’s collar was?"
read_time: false
tags:
  - Representation Learning
  - Computer Vision
  - Deep Learning
---

*5 min read · Representation Learning · Computer Vision · Deep Learning*

You feed an image classifier a photograph of a dog sitting on the grass, wearing a red collar. It gets the breed right.

Now I take away the photograph and give you just the vector that went into the final layer, the one that predicted the breed.

**Can you still tell me what colour the collar was?**

I kept coming back to this question while studying Vision Transformers, contrastive learning and eventually video understanding. I could work out the dimensions at every layer and still have very little idea what had happened to the red collar.

## 1. Three questions about the same image

Resize the photograph to 224 × 224 pixels. With three colour channels, that gives us **224 × 224 × 3 = 150,528** numbers. Now consider three questions.

- What animal is in the picture?
- Which pixels belong to the animal?
- What colour is its collar?

Change the collar from red to blue. I’d want the first two answers to stay exactly the same and the third to change.

It’s the second question I think about when I’m working on segmentation. I could crop out a few strands of fur sticking out against the grass and still recognise the dog just fine. When I’m drawing a mask, I have to decide exactly where the fur ends and the grass begins.

## 2. What changes when the dimensions stay the same?

Each layer passes its own representation of the image to the next.

*X* → *H*₁ → *H*₂ → … → *H*<sub>L</sub> → prediction

In a conventional convolutional network, early layers often pick up local patterns like edges and textures. Deeper layers can combine them into larger structures.

Now look at [ViT-B/16](https://arxiv.org/abs/2010.11929). We split the image into patches of 16 × 16 pixels. That gives us 14 × 14 = 196 patches, each with 16 × 16 × 3 = 768 values. The model projects each patch into a 768-dimensional vector and adds a learnable class token, usually called CLS.

| Stage | Shape for one image |
| --- | --- |
| RGB image | 224 × 224 × 3 |
| Flattened patches | 196 × 768 |
| Patch embeddings plus CLS | 197 × 768 |
| After block 1 | 197 × 768 |
| After block 6 | 197 × 768 |
| After block 12 | 197 × 768 |
| Final CLS vector alone | 768 |

If I printed the shape after every block, I’d get the same line twelve times.

Think about a patch that contains a little brown fur. In isolation it could just as easily be part of a rug. Through self-attention, its representation can draw on patches containing an ear, an eye or the collar. [Raghu and colleagues](https://arxiv.org/abs/2108.08810) found that ViTs can bring together information from distant parts of an image even in early layers.

So if the shape stays the same, how do we tell whether the network is using all 768 dimensions?

## 3. A reason to come back to SVD

In [Why SVD Is the Most Beautiful Idea I’ve Encountered in ML](/why-svd-is-the-most-beautiful-idea-ive-encountered-in-ML/), I wrote about using singular value decomposition to see the structure of a matrix.

Suppose I run 10,000 images through the network and save one 768-dimensional CLS vector per image at a particular layer. I stack the vectors as rows and subtract the mean of each column. That gives me a centred matrix *Z* with 10,000 rows and 768 columns.

Its singular value decomposition is *Z* = *UΣV*ᵀ.

Here’s a hypothetical comparison of two layers.

| Singular value | Layer A | Layer B |
| --- | ---: | ---: |
| σ₁ | 100 | 100 |
| σ₂ | 95 | 8 |
| σ₃ | 89 | 2 |
| σ₄ | 82 | 0.5 |
| σ₅ | 76 | 0.01 |
| Remaining values | Gradual decay | Nearly zero |

The variance along each principal direction is proportional to the **square** of its singular value. In layer A, the first few directions account for similar amounts of variance. In layer B, the first direction alone accounts for over 99% of the total.

This is the sort of pattern I’d look for when investigating [dimensional collapse](https://arxiv.org/abs/2110.09348). But suppose collar colour varies only along a direction with very little variance. I could keep over 99% of the variance and lose the answer to my question. SVD alone can’t tell me whether that happened.

## 4. Can a network create information?

Here’s the bit I found counterintuitive. A linear classifier might struggle to recognise dogs from raw pixels and do very well on the final embeddings. Where did the extra information come from?

Let *Y* be the true class label, *X* the image and *H*₁ and *H*₂ the full hidden states at two successive stages. For a fixed, deterministic network where each stage takes only the previous stage’s output, these variables form a Markov chain.

*Y* → *X* → *H*₁ → *H*₂

The **data processing inequality** gives us

*I*(*Y*; *X*) ≥ *I*(*Y*; *H*₁) ≥ *I*(*Y*; *H*₂)

Here, *I* stands for mutual information. The network can’t increase the information about the label beyond what was in the image. It can make that information much easier to get at.

Imagine someone hands you a book with all the pages shuffled. The page numbers are intact. Putting the pages back in order doesn’t add a single word, but it makes following the story considerably easier.

In a network, a nonlinear transformation can rearrange the examples so that a straight line, or a hyperplane in higher dimensions, separates two classes. A linear classifier can now do a job it struggled with before.

There’s a catch here that matters for our ViT. Each block receives **all 197 tokens**. The CLS token can gain information about the label by attending to the patch tokens. The inequality applies to the full sequence at each block. Comparing just the two CLS vectors is a different question.

## 5. What gets to survive?

When I’m trying to understand a new training method, I start with the same photograph and ask what the model gets rewarded for.

| Method | What the training objective encourages |
| --- | --- |
| Supervised ViT | Predict the image’s class label. |
| [SimCLR](https://arxiv.org/abs/2002.05709) | Bring two augmented views of the same image closer in projection space while distinguishing them from other images. |
| [MAE](https://arxiv.org/abs/2111.06377) | Reconstruct the pixels in masked patches. |
| [DINO](https://arxiv.org/abs/2104.14294) | Match a teacher network’s predictions across different views of an image. |
| [CLIP](https://arxiv.org/abs/2103.00020) | Match images with their corresponding captions. |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | Predict the representations of hidden regions from the visible context. |

Take colour jitter in contrastive learning. If I change the colours in two copies of an image and treat them as a positive pair, I’m asking the model to recognise what they have in common. I’d be a little more careful with that choice if the task were to tell whether a traffic light was red or green.

The model may still retain colour elsewhere in the network. And sometimes it learns something we never asked for. In the DINO paper, some attention maps follow the outlines of objects remarkably well, even though the researchers never gave the model segmentation masks.

## 6. What if the question comes forty minutes later?

An hour of video at 30 frames per second gives us **3,600 × 30 = 108,000 frames**. With a fixed camera, thousands of those frames might look almost identical. Skipping frames, merging tokens and compressing older observations into memory all seem reasonable.

Now imagine someone lifts a flowerpot, slips a key underneath it and puts the pot back. The whole thing takes two seconds. For the next forty minutes, the camera records much the same scene.

Then someone asks, *“Where did they hide the key?”*

If the model skipped those two seconds and the pot looks exactly as it did before, it can make a plausible guess. It has no way to check that guess unless it can go back to the footage or retrieve some other record of the event.

This is the problem that keeps drawing me towards long-video understanding and memory-augmented networks. **How do you decide what to forget when you don’t yet know what you’ll be asked?**

## 7. Back to the collar

Say two ViTs get exactly the same accuracy on dog breeds. Here’s the experiment I’d like to run.

I’d make two versions of each photograph, identical except for the collar. One red, one blue. I’d split the data by dog, keeping all photos of the same dog together. Then I’d freeze both networks and train a separate linear classifier on each layer’s CLS vectors to predict collar colour.

If the classifier struggled on new dogs, I’d try the patch tokens around the collar. Maybe the colour is still there and the classification head never needed it. Even if both tests failed, I’d only know that my particular classifiers couldn’t read it out.

Suppose both models agree on the breed of every dog, but only one makes the collar colour easy to recover. On a breed classification benchmark, I’d call it a tie.

If I were searching through a week’s worth of footage for a missing dog in a red collar, I know which one I’d want.
