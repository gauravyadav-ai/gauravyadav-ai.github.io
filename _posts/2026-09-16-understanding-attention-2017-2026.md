---
title: "Understanding Attention 2017 -2026"
date: 2026-09-16
permalink: /understanding-attention-2017-2026/
excerpt: "At 9 am, a camera records someone putting a key in a drawer. At 1 pm, I ask a model where the key is. It finds exactly the frame I had in mind and gives me the wrong answer."
tags:
  - Transformers
  - Computer Vision
  - Memory
---

<link rel="stylesheet" href="/assets/css/attention-2017-2026.css" />

*A research retrospective · 2017–2026*

Suppose I ask a model to go through four hours of footage and tell me where I left a key.

It finds a frame from 9 in the morning. There’s my hand, there’s the key and I can see quite clearly which drawer I put it in.

I open the drawer. It’s empty.

I’ll come back to what happened to the key. For now, what interests me is that I’d have been quite impressed with this result if I’d asked a slightly different question. *Where did I put the key this morning?*

When I first came across the Transformer, most of my questions had to do with this equation.

<div class="att-equation" role="math" aria-label="Attention of Q, K and V equals the softmax of Q times K transpose divided by the square root of d sub k, multiplied by V">
  <span>Attention(<i>Q</i>, <i>K</i>, <i>V</i>) = softmax</span><span class="att-paren">(</span><span class="att-fraction"><span><i>QK</i><sup>T</sup></span><span>√<span class="att-root"><i>d</i><sub>k</sub></span></span></span><span class="att-paren">)</span><i>V</i>
</div>

Why do I need a key *and* a value? Why the square root? What do I gain by doing this eight times in parallel?

I’ve since encountered the same equation in papers on image classification, self-supervised learning, video understanding and memory. I wanted to go back through those papers and see how I got from worrying about a square root to worrying about an empty drawer.

## Before 2017 · The problem of remembering

Take a recurrent network reading an English sentence one word at a time. At each step it updates a hidden state.

<div class="att-equation"><span><i>h</i><sub>t</sub> = <i>f</i>(<i>h</i><sub>t−1</sub>, <i>x</i><sub>t</sub>)</span></div>

In an early encoder–decoder translation model, the encoder had to fit everything the decoder would need into a fixed-size vector. Whether I gave it five words or five hundred, the size of that vector stayed the same.

Imagine the decoder is halfway through the French translation when it needs a detail from the first few words. The encoder had that information at some point. Did it survive all those updates?

In 2014, [Bahdanau, Cho and Bengio](https://arxiv.org/abs/1409.0473) gave the decoder access to the sequence of encoder states. For each new word it could form a fresh context vector.

<div class="att-equation"><span><i>c</i><sub>t</sub> = ∑<sub>i</sub> α<sub>t,i</sub> <i>h</i><sub>i</sub></span></div>

The encoder states stay put. The weights change as the decoder writes the translation. I like that the encoder gets to postpone a decision here. It can leave some of the work of deciding what matters to the decoder, which knows what it’s trying to say next.

## 2017 · Attention Is All You Need

In [the original Transformer](https://arxiv.org/abs/1706.03762), words in the source sentence could also attend to one another. The authors built the translation model without recurrence or convolution.

> The animal didn’t cross the street because it was too tired.

What does *it* refer to? Try replacing *tired* with *wide*. Now I’m thinking about the street.

Self-attention gives the representation at *it* a direct path to information from *animal*, *street* and the word that changes my answer. Here’s what happens in one head of the encoder. We take the same input matrix *X* and apply three learned projections.

<div class="att-equation att-group">
  <span><i>Q</i> = <i>XW</i><sub>Q</sub></span>
  <span><i>K</i> = <i>XW</i><sub>K</sub></span>
  <span><i>V</i> = <i>XW</i><sub>V</sub></span>
</div>

| Projection | How I think about it |
| --- | --- |
| Query | What am I looking for? |
| Key | What can another token match against? |
| Value | What information can I pass on? |

It helped me to work through just one row. For token *i*, take the dot product of its query with each available key, scale the scores and apply softmax across that row.

<div class="att-equation" role="math" aria-label="Alpha i j is the exponential of the scaled dot product of query i and key j, divided by the sum of these exponentials over all available keys">
  <span>α<sub>ij</sub> = </span><span class="att-fraction"><span>exp(<i>q</i><sub>i</sub><sup>T</sup><i>k</i><sub>j</sub> / √<span class="att-root"><i>d</i><sub>k</sub></span>)</span><span>∑<sub>ℓ</sub> exp(<i>q</i><sub>i</sub><sup>T</sup><i>k</i><sub>ℓ</sub> / √<span class="att-root"><i>d</i><sub>k</sub></span>)</span></span>
</div>

Then use those weights to take a weighted average of the values.

<div class="att-equation"><span><i>z</i><sub>i</sub> = ∑<sub>j</sub> α<sub>ij</sub> <i>v</i><sub>j</sub></span></div>

That’s the distinction I was missing. A feature that makes a word easy to find might be quite different from the information I want to read from it. Separate projections let the network learn both.

### Why divide by the square root?

Suppose the components of a query and a key are independent, with mean zero and variance one. Their dot product adds up *d*<sub>k</sub> products, one for each component.

<div class="att-equation att-group">
  <span><i>q</i><sup>T</sup><i>k</i> = <span class="att-sum"><sup>dₖ</sup>∑<sub>r=1</sub></span> <i>q</i><sub>r</sub><i>k</i><sub>r</sub></span>
  <span>Var(<i>q</i><sup>T</sup><i>k</i>) = <i>d</i><sub>k</sub></span>
  <span>Var(<i>q</i><sup>T</sup><i>k</i> / √<span class="att-root"><i>d</i><sub>k</sub></span>) = 1</span>
</div>

For a head with 64 components, the unscaled dot product has a standard deviation of 8. Dividing by 8 brings the variance back to one under those assumptions.

To see why that matters, take three made-up scores, **16, 8 and 0**. Softmax gives the first key more than 99.96% of the weight. Divide the scores by 8 first and you get **66.5%, 24.5% and 9.0%**. The ranking hasn’t changed. The gradients through softmax can be tiny when one entry takes almost all the weight.

Each head learns its own projections, so one token can draw on several different mixtures of information. The model combines the heads and adds the result back to the input through a residual connection. Position encodings give the model information about word order.

During training, the model could compute all those rows in parallel. A word near the end of a sentence could draw on the first word in a single layer.

## 2018–2019 · What does a word mean on its own?

> I deposited money in the bank.<br />
> I sat beside the river bank.

A static word embedding gives me the same vector for *bank* both times. I’d be quite happy with that at the input. I’d be worried if I still couldn’t tell the two apart at the output.

[GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) learnt to predict the next token from the tokens to its left. [BERT](https://arxiv.org/abs/1810.04805) learnt to predict masked tokens using context on both sides. Both showed how useful the representations learnt during pretraining could be on other tasks.

Meanwhile, there was still a fairly obvious way to make the model forget something. Put it just outside the context window.

In 2019, [Transformer-XL](https://arxiv.org/abs/1901.02860) reused hidden states from earlier segments as context for the current one. Two years after the Transformer did away with recurrence, here it was again, this time between segments.

## 2020 · An Image Is Worth 16×16 Words

This is probably my favourite part of the story. What if the tokens were little squares of an image?

The [Vision Transformer paper](https://arxiv.org/abs/2010.11929) appeared in 2020. Take the ViT-B/16 model and give it a 224 × 224 RGB image.

- Each side fits 14 patches of width 16. That gives us **14 × 14 = 196 patches**.
- Each patch contains **16 × 16 × 3 = 768** colour values.
- Flatten each patch, project it into a 768-dimensional embedding, prepend a classification token and add positional embeddings. The encoder sees **197 × 768** numbers.

The two 768s used to confuse me. The first follows from the patch size and the number of channels. The second is a choice about the width of the model. I can change one without changing the other.

A patch containing a dog’s ear can now draw on a patch containing its tail in the very first layer. With a stack of small convolutions, the receptive field grows as I go deeper. In return, convolutions give me useful assumptions about locality and how a feature should move when I shift the image.

### What if I shuffle the patches?

Cut the photograph into 196 squares and shuffle them. Put the dog’s ear in the bottom right corner.

Without positional information, ordinary self-attention is *permutation equivariant*. Shuffle the patch tokens and their outputs shuffle the same way. Leave the classification token in place and its output stays the same. As far as that token is concerned, I’ve done absolutely nothing to the dog.

That’s why ViT adds positional embeddings. Keep this experiment in mind when we get to video.

## 2021 · Three things I learnt from vision models

### DeiT and the extra token

In [DeiT](https://arxiv.org/abs/2012.12877), the student has a second learnable token alongside the classification token.

<div class="att-equation"><span>[CLS, DIST, <i>x</i><sub>1</sub>, …, <i>x</i><sub>N</sub>]</span></div>

The classification head learns from the ground-truth labels. The distillation head learns from a teacher’s predictions. Both tokens interact with the image patches and with each other throughout the encoder.

I wrote about [what a teacher can pass on to a student](/knowledge-distillation/) last month. One of my favourite details in DeiT is that a convolutional teacher worked particularly well for a Transformer student.

### Swin and the edge of a window

Suppose two neighbouring patches fall on opposite sides of a window boundary. If I only allow attention within each window and never move the boundaries, those neighbours can spend the entire stage ignoring each other.

[Swin Transformer](https://arxiv.org/abs/2103.14030) shifts the windows in alternating blocks. The neighbours get a chance to interact, and for a fixed window size the cost of window attention grows linearly with the number of patches.

For segmentation, I also like the hierarchy. By merging patches in stages, Swin gives a decoder several resolutions to work with. I want enough context to recognise the dog and enough spatial detail to trace the edge of its ear.

### DINO and the outline of an object

Look at [Figure 1 in the DINO paper](https://arxiv.org/pdf/2104.14294#page=1). Some of the last-layer attention maps from the classification token pick out strikingly clear object boundaries. The researchers trained the model through self-distillation without giving it class labels or segmentation masks.

How much of the work of segmentation has already happened by the time I attach a decoder? Which layers would I want to keep?

I have to be careful here. An attention map shows me the weights in one operation. A patch can get a large weight and contribute a very small value. The output projection, other heads, residual connections and later layers all have a say in the prediction. I’d want to intervene and see what changes before claiming I knew why the model made a decision.

## 2021–2022 · What changes when the image moves?

In an [earlier post](/representation-collapse/), I used a clip of someone opening a door. Play it backwards and they’re closing it. If I extract features from each frame independently and average them, the two clips give me exactly the same vector.

It’s the shuffled dog all over again.

One way to let the frames interact is to put all the patches into a single sequence, give them spatial and temporal positions, and run self-attention. Let’s keep the 196 patches per frame and leave out special tokens.

One frame gives me 196² = 38,416 scores per head. At 32 frames I have 6,272 tokens, so I need **6,272² = 39,337,984 scores**. That’s 1,024 times as many comparisons for 32 times as many frames.

<div id="attention-cost">
  <div class="att-controls" hidden>
    <label for="att-frames">Frames <output for="att-frames">32</output></label>
    <div class="att-range"><span>1</span><input id="att-frames" type="range" min="1" max="128" value="32" /><span>128</span></div>
  </div>
  <div class="att-summary" aria-live="polite" aria-atomic="true">
    <strong><span id="att-count">32 frames</span> × 196 patches</strong>
    <div class="att-row"><span>Tokens</span><b id="att-tokens">6,272</b></div>
    <div class="att-bar"><span id="att-linear" style="width: 25%"></span></div>
    <div class="att-row"><span>Scores per head</span><b id="att-scores">39,337,984</b></div>
    <div class="att-bar"><span id="att-square" style="width: 6.25%"></span></div>
    <div class="att-row"><span>Scores vs. one frame</span><b id="att-factor">1,024×</b></div>
    <div class="att-row"><span>One FP16 matrix</span><b id="att-memory">75.03 MiB</b></div>
  </div>
  <small>Each bar shows a fraction of its own total at 128 frames. Memory assumes we store every score at two bytes each.</small>
</div>
<script defer src="/assets/js/attention-2017-2026.js"></script>

Double the clip from 32 to 64 frames and the score matrix alone goes from about 75 MiB to 300 MiB. There are several ways to bring that cost down.

| Model | What the researchers tried |
| --- | --- |
| [TimeSformer](https://proceedings.mlr.press/v139/bertasius21a.html) | Attend across time at each patch location, then across space within each frame. |
| [ViViT](https://arxiv.org/abs/2103.15691) | Try several ways of separating spatial and temporal processing, including separate encoders. |
| [Video Swin](https://arxiv.org/abs/2106.13230) | Extend shifted windows into time. |
| [VideoMAE](https://arxiv.org/abs/2203.12602) | During masked pretraining, send only the small visible subset of tokens through the encoder. |

### How much does temporal attention help?

I’d have expected a fairly straightforward answer to this. Then I saw [Table 1 in the TimeSformer paper](https://proceedings.mlr.press/v139/bertasius21a/bertasius21a.pdf#page=5). Here are the validation accuracies on Kinetics-400 (K400) and Something-Something V2 (SSv2).

| Attention | Parameters | K400 | SSv2 |
| --- | ---: | ---: | ---: |
| Spatial only | 85.9M | 76.9% | 36.6% |
| Joint space-time | 85.9M | 77.4% | 58.5% |
| Divided space-time | 121.4M | 78.0% | 59.5% |

I’m most interested in the first two rows because the parameter counts match. Allowing joint space-time attention buys **0.5 percentage points** on Kinetics-400 and **21.9 points** on Something-Something V2.

Pause a video of someone playing the guitar and I can probably guess the activity. Pause a video with a hand, a cup and a box, and ask me whether the person is putting the cup into the box or taking it out. I’d like to see the next frame.

If I’d run the experiment on Kinetics alone, I might have decided temporal attention was hardly worth the trouble.

## 2022 · Where do all those scores go?

For *N* tokens and a head of width *d*, the two dense attention matrix products take O(*N*²*d*) arithmetic. Here’s what it would cost just to write down one full *N* × *N* matrix in FP16.

| Tokens | Entries | Memory per head |
| ---: | ---: | ---: |
| 1,024 | 1.05 million | 2 MiB |
| 4,096 | 16.78 million | 32 MiB |
| 16,384 | 268.44 million | 512 MiB |
| 65,536 | 4.29 billion | 8 GiB |
| 131,072 | 17.18 billion | 32 GiB |

That last number is for one head and one example. I haven’t counted the other activations or the gradients.

### FlashAttention

Go back to the equation at the top. The quantity I actually want is the weighted sum of the values. Once I’ve got that sum, what am I going to do with 17 billion weights?

There’s a catch. If I read the keys a block at a time, I don’t know the denominator of the softmax until I’ve seen the last block. A very large score in that block could change the weight of everything I’ve already read.

[FlashAttention](https://arxiv.org/abs/2205.14135) keeps a running maximum, a normalising sum and a partial output for each row. When the maximum changes, it rescales the earlier contributions. That lets it work in tiles that fit in fast on-chip memory.

| Property | Naive dense attention | FlashAttention |
| --- | --- | --- |
| Pairs considered | All | All |
| Arithmetic in sequence length | Quadratic | Quadratic |
| Full score matrix in GPU high-bandwidth memory | Yes | No |
| Reads and writes to that memory | More | Fewer |

Up to floating-point rounding, I get the same answer. I find this a useful distinction when reading efficiency papers. Did the authors change which tokens can interact, or did they find a cheaper way to compute the same interactions?

## 2023–2024 · What happened to the patch of sky?

While reading about [DINOv2](https://arxiv.org/abs/2304.07193), I came across a paper called [*Vision Transformers Need Registers*](https://arxiv.org/abs/2309.16588).

The authors found patch tokens with unusually large norms in several vision models. They often turned up in visually repetitive parts of an image. Think of a patch of clear sky with almost identical patches all around it.

If the surrounding tokens can already tell me what’s in that patch, what else could the network do with the space? The authors found evidence that some of these tokens were being used for global computations. They’d lost a surprising amount of information about their own location and pixels.

The proposed fix was to give the network a few extra learnable tokens, called *registers*.

<div class="att-equation att-stack">
  <span>[CLS, <i>x</i><sub>1</sub>, …, <i>x</i><sub>N</sub>]</span>
  <span>↓</span>
  <span>[CLS, <i>R</i><sub>1</sub>, …, <i>R</i><sub>k</sub>, <i>x</i><sub>1</sub>, …, <i>x</i><sub>N</sub>]</span>
</div>

I tend to reshape patch tokens into a grid and look at the result as an image. It’s such a convenient operation that it’s easy to forget the assumption I’ve just made. I know exactly which 16 × 16 square a token came from. [What information it still carries](/what-happens-to-information-inside-a-neural-network/) twelve layers later is an experimental question.

## 2023–2024 · Do we need to look back at every token?

This was where I got interested in structured state-space models, starting with [S4](https://arxiv.org/abs/2111.00396). A simplified discrete state-space model looks like this.

<div class="att-equation att-stack">
  <span><i>h</i><sub>t</sub> = <span class="att-root"><i>A</i></span><i>h</i><sub>t−1</sub> + <span class="att-root"><i>B</i></span><i>x</i><sub>t</sub></span>
  <span><i>y</i><sub>t</sub> = <i>C</i><i>h</i><sub>t</sub></span>
</div>

There’s our old friend, the hidden state. In [Mamba](https://arxiv.org/abs/2312.00752), the input influences how the state gets updated and read out. The bars above *A* and *B* denote the discretised parameters. I’ve left out the skip connection and gating to make the difference easier to see.

<div class="att-equation att-stack">
  <span><i>h</i><sub>t</sub> = <span class="att-root"><i>A</i></span><sub>t</sub><i>h</i><sub>t−1</sub> + <span class="att-root"><i>B</i></span><sub>t</sub><i>x</i><sub>t</sub></span>
  <span><i>y</i><sub>t</sub> = <i>C</i><sub>t</sub><i>h</i><sub>t</sub></span>
</div>

Those little *t*s matter. The model can learn to let one input make a lasting change to the state and another pass with very little effect.

| At fixed model width | Dense causal attention | Selective state-space model |
| --- | --- | --- |
| What carries the history? | Cached keys and values | A recurrent state |
| Work over a sequence | Quadratic in length | Linear in length |
| Memory for history at inference | Grows with retained context | Fixed per layer |
| How do I access an old detail? | Attend to its cached entry | Read what survived the updates |
| What’s difficult? | Paying for a long history | Keeping the right details |

[VideoMamba](https://arxiv.org/abs/2403.06977) explored this approach for video. Then [Mamba-2](https://proceedings.mlr.press/v235/dao24a.html) showed a mathematical connection between structured state-space models and certain forms of attention through *state space duality*.

I went into these papers wondering which architecture would work better for long videos. I came out wanting to know at what point each model has to commit to forgetting something.

## 2025 · Which parts are worth a second look?

If you asked me to check a number in a hundred-page paper, I’d probably skim the section headings, find the table and read the footnote quite carefully. The footnote might be the only place that tells me the two models were trained on different datasets.

[Native Sparse Attention](https://arxiv.org/abs/2502.11089) combines three ways of reading a long history. It attends to compressed blocks, selects particular blocks for a closer look at individual tokens and keeps a sliding window of recent context. The authors designed the block operations around how GPUs move and process data.

What interests me about this approach for video is how unevenly useful information can be distributed. An hour of footage at 30 frames per second gives me 108,000 frames of the same wall. Someone handing over a key might occupy 30 of them.

I can tell you which 30 to keep because I already know the question. The camera didn’t.

## 2026 · Where is the key?

Here’s the rest of the footage from this morning.

| Time | What the camera records |
| --- | --- |
| 09:00 | I put the key in a drawer. |
| 09:35 | Someone else takes it out. |
| 10:20 | The key goes into a backpack. |
| 11:40 | Someone takes the backpack outside. |
| 13:00 | I open the drawer and look for the key. |

**Where is the key, and why can’t I find it?**

I can answer the second part quite confidently. Someone took it out at 9:35. For the first part, the last place I actually saw the key was inside the backpack at 10:20. I saw the bag leave at 11:40. I don’t know for certain where the key is at 1.

The frame at 9 is a very good match for a query about a key and a drawer. The frame at 11:40 might contain neither. I’d still like the model to find it.

Two papers at CVPR 2026 approach this problem from different directions.

### MuKV and the level of detail

[MuKV](https://cvpr.thecvf.com/virtual/2026/poster/39020) tackles question answering over long video streams. It builds a compressed key–value cache at three levels, covering patches, frames and segments. When a question arrives, it retrieves relevant parts of that cache.

A segment might be enough to locate the moment someone leaves the room. To tell whether the key went into the front pocket of the bag, I might need a small region of a single frame. [The paper](https://arxiv.org/abs/2605.22269) goes into how the authors use attention and frequency information to decide what to keep.

### WorldMM and what a summary leaves out

Suppose I save the following description of a clip.

> A person entered the room and put an object on the table.

Now someone asks me whether it was a silver key or a black pen. I could read that sentence a hundred times.

[WorldMM](https://cvpr.thecvf.com/virtual/2026/poster/39925) builds three kinds of memory for long videos. Episodic memory indexes events over different time spans. Semantic memory keeps track of broader concepts. Visual memory retains scene details. [A retrieval agent](https://arxiv.org/abs/2512.02425) can consult one source, look at what it found and decide which source to try next.

**Attention determines how the model reads the information available to it. Memory determines what’s still there to read.**

## Nine years of attention in perspective

I’ve grouped these by the questions I associate with each period. Some of the papers circulated as preprints the year before they appeared at a conference, and several of these lines of work were going on at the same time.

| Period | Question | Examples |
| --- | --- | --- |
| 2017 | Can we translate without recurrence? | Transformer |
| 2018–2019 | What does context add to a representation? | GPT, BERT, Transformer-XL |
| 2020 | Can a patch play the role of a word? | ViT |
| 2021 | What can tokens learn from a teacher or a neighbour? | DeiT, Swin, DINO |
| 2021–2022 | When does the order of frames matter? | TimeSformer, ViViT, Video Swin, VideoMAE |
| 2022 | Do we have to store every score? | FlashAttention |
| 2023–2024 | What else is a patch token doing? | ViT registers |
| 2023–2024 | How much history can a recurrent state carry? | Mamba, VideoMamba, Mamba-2 |
| 2025 | Which blocks deserve a closer look? | Native Sparse Attention |
| 2026 | What evidence should survive hours of video? | MuKV, WorldMM |

## What attention still doesn’t solve

There are five things I’d want to check before trusting a model with the footage.

1. **Does it understand cause and effect?** Someone walks past the drawer just before I discover the key is missing. A strong association between those events would be a poor reason to blame them.
2. **What did the training objective reward?** MAE, DINO, CLIP and I-JEPA can all use a Vision Transformer. The details worth preserving depend on what the model has to reconstruct, match or predict. That’s the question behind [what makes a good representation](/what-makes-a-good-representation/).
3. **Can it still tell different inputs apart?** Even a large Transformer can learn to give every example the same embedding if the objective allows it. Adding more heads won’t by itself prevent [representation collapse](/representation-collapse/).
4. **Did it ever see the event?** If I sampled a frame just before the hand entered the drawer and another just after it left, I may have missed the only evidence of who took the key.
5. **What will I ask tomorrow?** I’ve spent this entire article worrying about the key. What colour was the backpack?

## Final thoughts

There is something particularly interesting about returning to the original Transformer paper after studying nine years of subsequent research.

The equation that initially fascinated me remains remarkably recognizable.

<div class="att-equation att-boxed" role="math" aria-label="Attention of Q, K and V equals the softmax of Q times K transpose divided by the square root of d sub k, multiplied by V">
  <span>Attention(<i>Q</i>, <i>K</i>, <i>V</i>) = softmax</span><span class="att-paren">(</span><span class="att-fraction"><span><i>QK</i><sup>T</sup></span><span>√<span class="att-root"><i>d</i><sub>k</sub></span></span></span><span class="att-paren">)</span><i>V</i>
</div>

Yet the questions surrounding it have changed considerably.

When I first studied attention, I wanted to understand how a word could retrieve information from another word.

When I studied Vision Transformers, I wanted to understand how different regions of an image could communicate.

When I studied self-supervised learning, I wanted to understand how meaningful structure could emerge without explicit supervision.

When I studied video understanding, I wanted to understand how relationships evolve across time.

And when I began studying memory-augmented architectures, I found myself asking a question remarkably similar to the one that motivated early attention mechanisms.

**How can a neural network preserve information from the past and access it precisely when it becomes relevant?**

We began with recurrent networks struggling to compress long sequences into fixed-dimensional states.

We introduced attention to provide direct access to historical representations.

We subsequently discovered that retaining and processing every representation was computationally expensive.

And now we are once again exploring recurrence, compression, selective forgetting and external memory.

There is a certain beauty in how research comes full circle.

Perhaps the next major breakthrough will emerge from understanding how these mechanisms should coexist.

What deserves immediate attention?

What deserves to be remembered?

What can safely be forgotten?

And how can a model possibly know the difference before it knows what the future holds?
