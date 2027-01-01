---
title: "Knowledge Distillation — What Exactly Does a Neural Network Teach Another?"
date: 2026-08-07
permalink: /knowledge-distillation/
excerpt: "A student network trained without a single handwritten 3 recognised 877 of them on the test. What did its teacher give away?"
read_time: false
tags:
  - Deep Learning
  - Knowledge Distillation
  - Representation Learning
---

*5 min read · Deep Learning · Knowledge Distillation · Representation Learning*

There’s an experiment in the original distillation paper that I keep coming back to. The researchers took every handwritten 3 out of the data they gave a small neural network. When they tested it on 1,010 threes, it got **877 right**.

The detail I like is what they left in. For every handwritten 2, the student still got to see how much a larger network thought it looked like a 3.

I first came across **knowledge distillation** while thinking about how to make a large model small enough to use. You train a big network, call it the teacher, and use its predictions to help train a smaller one, the student. But if the student can recognise a digit it’s never seen, what exactly passed between them?

## 1. My favourite number in this table is 0.100

Suppose I show a classifier a photograph of a Siberian Husky. Here’s a made-up example with five classes.

| Class | Label | Teacher |
| --- | ---: | ---: |
| Siberian Husky | 1 | 0.850 |
| Alaskan Malamute | 0 | 0.100 |
| German Shepherd | 0 | 0.040 |
| Cat | 0 | 0.009 |
| Airplane | 0 | 0.001 |

The one-hot label gives the Malamute and the airplane exactly the same score. The teacher considers the Malamute a hundred times more likely than the airplane.

I’m interested in how that number changes from one Husky to the next. Which ones does the teacher almost mistake for Malamutes? Does it get confused when the ears are hidden? Or has it just seen a lot of both breeds standing in snow?

These patterns in the probabilities assigned to wrong answers are often called *dark knowledge*. I’d like the student to pick up on the shape of the ears. I’m less keen on passing along the association with snow.

## 2. Turning up the temperature

A confident teacher can leave very little probability for the alternatives. Take a second example with the same five classes, in the same order. The raw scores before softmax, called logits, are **[10, 6, 4, 2, 1]**.

In [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531), Hinton, Vinyals and Dean soften the distribution by dividing the logits by a temperature *T* before applying softmax.

*p*<sub>i</sub>(*T*) = exp(*z*<sub>i</sub> / *T*) / ∑<sub>j</sub> exp(*z*<sub>j</sub> / *T*)

Watch what happens to the German Shepherd as *T* goes from 1 to 5.

<link rel="stylesheet" href="/assets/css/distillation-temperature.css" />
<div id="kd-temperature">
  <div class="kd-controls" hidden>
    <label for="kd-slider">Temperature <output for="kd-slider">T = 2.0</output></label>
    <div class="kd-range">
      <span>1</span>
      <input type="range" id="kd-slider" min="1" max="5" step="0.1" value="2" />
      <span>5</span>
    </div>
    <ul class="kd-chart" aria-label="Class probabilities at the selected temperature"></ul>
  </div>
  <details open>
    <summary>Compare temperatures 1, 2 and 5</summary>
    <table aria-label="Softmax probabilities by temperature">
      <thead><tr><th scope="col">Class</th><th scope="col">T = 1</th><th scope="col">T = 2</th><th scope="col">T = 5</th></tr></thead>
      <tbody>
        <tr data-logit="10"><th scope="row">Siberian Husky</th><td>97.92%</td><td>82.34%</td><td>47.22%</td></tr>
        <tr data-logit="6"><th scope="row">Alaskan Malamute</th><td>1.79%</td><td>11.14%</td><td>21.22%</td></tr>
        <tr data-logit="4"><th scope="row">German Shepherd</th><td>0.24%</td><td>4.10%</td><td>14.22%</td></tr>
        <tr data-logit="2"><th scope="row">Cat</th><td>0.03%</td><td>1.51%</td><td>9.53%</td></tr>
        <tr data-logit="1"><th scope="row">Airplane</th><td>0.01%</td><td>0.91%</td><td>7.81%</td></tr>
      </tbody>
    </table>
  </details>
</div>
<script defer src="/assets/js/distillation-temperature.js"></script>

It goes from 0.24% to 14.22%. The teacher hasn’t seen a new photograph or changed a single weight. We’ve given the alternatives a larger share of the target distribution.

The ranking stays the same for every positive temperature. Keep raising *T* and all five probabilities approach 20%.

## 3. What the student learns from each answer

When I have labels, I can give the student two jobs. Get the class right, and try to match the teacher’s distribution across all five classes.

One common way to combine the losses is

*L* = (1 − *α*) *L*<sub>hard</sub> + *αT*² *L*<sub>soft</sub>

- **Hard loss** is the cross-entropy between the label and the student’s prediction at *T* = 1.
- **Soft loss** is the KL divergence *D*<sub>KL</sub>(*p*<sub>teacher</sub>(*T*) ‖ *p*<sub>student</sub>(*T*)). Both networks use the same temperature here.

The weight *α* controls the balance. The *T*² is easy to miss. At high temperatures, the gradients of the soft loss with respect to the student’s logits shrink roughly as 1/*T*². Multiplying by *T*² helps keep their contribution comparable as we change the temperature.

All the student needs from the teacher here is its output. A convolutional network can teach a Transformer. An ensemble can teach a single model.

## 4. Back to the missing threes

The teacher in the [MNIST experiment](https://arxiv.org/pdf/1503.02531#page=4) had seen all ten digits. Even after the researchers removed every 3 from the student’s transfer set, the teacher still gave it ten probabilities for each remaining image.

Picture two handwritten 2s. One has a flat base. The other curls back on itself and looks halfway to a 3. Both get the same label. The teacher can give them very different scores for 3.

Here’s how the student did on the 1,010 test images of threes.

| Student | Errors | Accuracy |
| --- | ---: | ---: |
| As trained | 133 | 86.8% |
| After increasing the bias for 3 by 3.5 | 14 | 98.6% |

I’d put more weight on the first row. The authors chose the bias adjustment to optimise overall accuracy on the test set. The second row tells us something interesting about how reluctant the student was to predict a 3, but it’s no longer an independent test.

## 5. Did they learn to look at the same thing?

Suppose two models correctly identify a cow. One picks up the shape of its head. The other relies on the grass in the background. I could get them to agree on a whole field of cows and never notice the difference.

This is where distillation overlaps with [what makes a good representation](/what-makes-a-good-representation/). We get to choose what the student tries to match.

| Approach | What the student tries to reproduce |
| --- | --- |
| Response distillation | Logits or class probabilities |
| [Feature distillation](https://arxiv.org/abs/1412.6550) | Activations at an intermediate layer |
| [Attention transfer](https://arxiv.org/abs/1612.03928) | Patterns of activation across spatial locations |
| [Relational distillation](https://arxiv.org/abs/1904.05068) | Distances and angles between examples |

In *FitNets*, a thinner, deeper student gets a hint from a hidden layer of the teacher. If the features have different shapes, we can learn a mapping *g* and minimise a loss like

*L*<sub>feature</sub> = ‖*g*(*F*<sub>student</sub>) − *F*<sub>teacher</sub>‖².

I especially like the relational approach. Rotate an entire embedding space and every vector can change while all the distances and angles stay intact. If the teacher puts two dogs close together and a car far away, the student has room to express that relationship in its own coordinates.

## 6. The result in DeiT that surprised me

After all that effort to bring out the small probabilities, what happens if we throw them away and keep only the teacher’s top prediction?

The [DeiT authors](https://arxiv.org/pdf/2012.12877#page=10) tried it. They used a convolutional teacher, RegNetY-16GF, to train a Vision Transformer. Here are four rows from Table 3 for DeiT-Base at 224 × 224 resolution.

| Training setup | ImageNet top-1 |
| --- | ---: |
| No distillation | 81.8% |
| Conventional soft distillation | 81.8% |
| Hard distillation | 83.0% |
| Hard distillation with both heads combined | 83.4% |

In the last setup, the Transformer has 196 patch tokens and two special tokens. The classification head learns from the dataset label. A second head, attached to a **distillation token**, learns from the teacher’s top choice. Both tokens interact with the patches and each other through self-attention.

One possible reason the hard targets help is that they can change with the augmentation. Crop a photograph until only a patch of fur is visible. The dataset label still says Husky. The teacher gets to look at the crop and change its answer.

## 7. Who teaches the teacher?

[DINO](https://arxiv.org/abs/2104.14294) uses self-distillation. The teacher starts as a copy of the student. The student learns by gradient descent, and the teacher follows an exponential moving average of the student’s weights. The momentum *m* determines how much of the previous teacher we keep.

*θ*<sub>teacher</sub> ← *mθ*<sub>teacher</sub> + (1 − *m*) *θ*<sub>student</sub>

The student tries to match the teacher’s predictions across different views of the image. Centring and sharpening the teacher’s outputs, together with the moving average, help prevent [representation collapse](/representation-collapse/).

This is the example that changed how I thought about distillation. Neither network starts out knowing where a dog ends and the grass begins. Yet some of the attention maps eventually trace that boundary, without anyone providing a segmentation mask.

## 8. Would I pick the most accurate teacher?

I’d train a small student with a few candidates first. In [*On the Efficacy of Knowledge Distillation*](https://arxiv.org/abs/1910.01348), Cho and Hariharan found that a more accurate teacher could produce a less accurate student.

One possible explanation is the gap in capacity. The student may struggle to approximate the larger model’s behaviour. That’s one reason to try a [teacher assistant](https://arxiv.org/abs/1902.03393), an intermediate model that learns from the largest network and then teaches the smallest one.

I’d also keep a baseline. In Table 1 of Cho and Hariharan’s paper, a ResNet-18 trained from scratch made fewer errors on ImageNet than any of the distilled ResNet-18s in that comparison.

## 9. What if the student missed the moment that mattered?

Imagine a teacher that sees 128 frames of a video and a smaller student that sees eight. Someone opens a drawer, slips a key inside and closes it.

Now make a second clip. This time the person slips the key into their pocket. Arrange the two clips so that the eight frames the student sees are identical. Only the teacher sees where the key went.

What should I ask the student to copy? The teacher’s final answer? The trajectory of the hand? Its features around the drawer?

I could try all three and still have the same problem. At test time, the student gets exactly the same input for two different answers. It can learn where people usually put their keys. It can’t tell which of those two clips I just showed it.

That’s why I’d first compare the two models on all 128 frames. Then I’d measure what happens when I cut the smaller model’s input to eight. I want to know how much I lost by making the network smaller and how much I lost by deciding where it could look.

There’s a question I’d still have even if the student matched its teacher on every benchmark. Did they arrive at the same answers for the same reasons?

I’d start by taking that cow off the grass and seeing which model changed its mind.
