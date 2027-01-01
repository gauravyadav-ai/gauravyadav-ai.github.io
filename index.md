---
layout: single
title: "Gaurav Yadav"
seo_title: "Gaurav Yadav — Image and Video Modelling"
excerpt: "I’m Gaurav Yadav, a data scientist studying how neural networks represent images and video, what they remember and why they fail."
author_profile: true
permalink: /
redirect_from:
  - /about.html
---

Hi, I’m Gaurav, a data scientist focused on **image and video modelling** and **visual representation learning**. I study how a network’s architecture and training objective influence what it remembers and where it fails.

I got into computer vision through semantic segmentation. Even when my models scored well, their [segmentation masks](/first-post/) often missed small objects or blurred the boundaries between them.

That led me to build a [memory-augmented U-Net](/cv/#memory-augmented-semantic-segmentation) that uses cross-attention to give each pixel access to a shared memory of the whole image. In my experiments, it achieved a higher mean intersection over union (mIoU) than a standard DeepLab baseline.

## Research Interests

### Image and Video Modelling

I’m interested in how models locate objects in images and follow them across frames. A model can recognise a key and a drawer in a single frame. Can it tell whether someone put the key in or took it out? That’s where [video understanding](/processing-video-vs-understanding-video/) gets interesting to me.

### Representation Learning

[What makes a good representation?](/what-makes-a-good-representation/) A classifier can recognise a dog without knowing where its ears end. I’m curious how well contrastive learning, masked image modelling, self-distillation and predictive learning preserve the spatial detail needed for segmentation.

### Attention and Memory

Two seconds of footage can hold the answer to a question about an hour of video. How can a model with [limited memory](/understanding-attention-2017-2026/) decide what deserves its attention before it knows the question?

### Failure Analysis and Model Reliability

I like to start with a prediction the model got right. If I hide the action and leave the background, does the answer change? Tests like this can reveal shortcuts that an average accuracy score hides.

## Current Explorations

- Spatial and temporal attention in Vision Transformers, from ViT and Swin to TimeSformer
- Self-supervised learning for images and video with DINO, VideoMAE and V-JEPA
- Image–text alignment and multimodal learning with CLIP
- Efficient video modelling through [knowledge distillation](/knowledge-distillation/), adaptive frame sampling and memory compression

## Technical Background

I work in **Python** with **PyTorch** and **NumPy**. My background spans computer vision, deep learning, neural network architectures, optimisation and statistics.

## Research Philosophy

I want to build efficient, reliable vision models. I start from first principles, working through the intuition and maths behind a design choice, then looking for the experiment that tests it.

With segmentation, I wanted to know whether seeing the whole image would help a model classify a single pixel. Now I’m asking a similar question about video. **How much of the past does a model need to remember to understand what’s happening now?**

[Read my blog](/year-archive/) · [View my CV](/cv/)
