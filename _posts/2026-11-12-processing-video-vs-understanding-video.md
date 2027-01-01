---
title: "Processing Video vs Understanding Video — Is the Model Really Watching?"
date: 2026-11-12
permalink: /processing-video-vs-understanding-video/
excerpt: "I can tell whether someone opened or closed a door by looking at the first and last frames. So I tried asking a slightly harder question. How many times did they open it?"
read_time: false
tags:
  - Video Understanding
  - Representation Learning
  - Artificial Intelligence
---

*8 min read · Video Understanding · Representation Learning · Artificial Intelligence*

I’ve used the same example in [June](/representation-collapse/), [July](/what-makes-a-good-representation/) and [September](/understanding-attention-2017-2026/). Someone opens a door. Play the video backwards and they’re closing it.

There’s a problem with my favourite example.

If you asked me which way the door moved, I’d look at the first frame and the last one. I could skip practically the entire video and still get the answer right.

So I’d like to change the question.

**How many times did they open the door?**

## 1. How far can I get with a photograph?

A man is on stage with a guitar. What’s he doing?

My first guess was *playing the guitar*. I’d be a little annoyed if you marked me wrong and then showed me the next ten seconds of him tuning it.

I’ve just done something I worry about when training a classifier. I’ve used the objects and the setting to fill in the action. If most people holding guitars on stage in my training set are playing them, and the test set has much the same mix, I’ll probably get away with it.

There’s a name for this, [shortcut learning](https://arxiv.org/abs/2004.07780). The awkward part is that even a perfectly correct prediction can leave me wondering whether the model ever looked at the guitarist’s hands.

## 2. A model that sees every frame

Here’s a baseline I’d try. Run each frame through the same image encoder, say [DINOv3](https://arxiv.org/abs/2508.10104) or the image encoder in [CLIP](https://arxiv.org/abs/2103.00020). Average the resulting vectors and train a classifier on top.

For *T* frames, each encoded independently without a timestamp,

*z*<sub>t</sub> = *f*<sub>θ</sub>(*x*<sub>t</sub>)

*z*<sub>video</sub> = (*z*<sub>1</sub> + *z*<sub>2</sub> + … + *z*<sub>T</sub>) / *T*

Now take two stills of the same door, one closed and one open. I’ll call them C and O. Use copies of those two pictures to make two little sequences.

| Clip | Frames in order | Openings |
| --- | --- | ---: |
| A | C → O → O → C → C | 1 |
| B | C → O → C → O → C | 2 |

Both start and end with the door closed. In A the two open frames are consecutive. In B someone closes the door in between.

The average is identical.

**z<sub>A</sub> = z<sub>B</sub> = (3f(C) + 2f(O)) / 5**

I could spend a fortune upgrading the image encoder and I’d still be adding the same five vectors. The information I need disappears in the addition.

As a sanity check, I can solve this toy problem without learning a single parameter. Count the number of times a C is immediately followed by an O.

## 3. When invariance costs me the answer

In [SimCLR](https://arxiv.org/abs/2002.05709), two augmented views of a photograph form a positive pair. The training objective encourages the model to bring their representations closer together. I’m usually quite happy for a photograph of a dog and its mirror image to be recognised as the same dog.

Now flip a video of a dog running from left to right. What should happen to the label?

| Change | I can still ask | I might need to relabel |
| --- | --- | --- |
| Flip the image | Which dog? | Left or right? |
| Reverse the clip | Who’s in it? | Entering or leaving? |
| Shuffle frames | Which objects appear? | What happened first? |
| Crop the ending | Where are we? | Did the attempt succeed? |
| Change playback speed | What’s moving? | How fast? |
| Drop frames | Which room? | How many flashes? |

The model in the previous section could distinguish thousands of doors and still miss every difference between A and B. Its embeddings could have plenty of variance. I’d see no obvious sign of [representation collapse](/representation-collapse/).

I’d only notice the problem if I tested for the particular distinction I cared about.

## 4. Did any water get into the glass?

Imagine someone tilting a bottle over a glass. Now imagine doing the same thing with an empty bottle.

I’d probably describe both gestures as pouring if all I could see was the person’s wrist. To answer *“Did the glass get any fuller?”* I’d look somewhere else entirely.

| What I want to know | What I’d look at |
| --- | --- |
| Is there a glass? | A single clear frame |
| Is the bottle above it? | The positions of both objects |
| When did the person tilt the bottle? | The angle of the bottle over time |
| Did water reach the glass? | The stream and where it lands |
| Did the water level rise? | The glass before and after |

I find it useful to write an event as a change of state, *s*<sub>t</sub> → *s*<sub>t+1</sub>, and ask what action took place in between.

Even a rise in the water level doesn’t tell me, on its own, where the water came from. And if I ask what would have happened had someone moved the glass, I’m asking about something the camera never recorded.

## 5. Why can’t we just use more frames?

I went through the [attention calculation](/understanding-attention-2017-2026/) in September. Divide a 224 × 224 image into 16 × 16 patches and you get 196 tokens. Keep every patch of every frame, leave out special tokens and apply dense attention across space and time.

| Frames | Tokens | Scores per head |
| ---: | ---: | ---: |
| 1 | 196 | 38,416 |
| 8 | 1,568 | 2.46 million |
| 32 | 6,272 | 39.34 million |
| 128 | 25,088 | 629.41 million |
| 1,024 | 200,704 | 40.28 billion |

The number of scores grows as (196 × frames)². Going from one frame to 32 gives me 1,024 times as many scores. An efficient implementation can avoid storing the whole matrix at once.

TimeSformer and ViViT explore ways of separating spatial and temporal processing. Video Swin limits attention to local windows that shift between blocks. VideoMamba uses selective state-space models to process long sequences.

Suppose I pick one of these approaches and can now afford 32 frames. I still have to decide **which 32**.

## 6. Two seconds in an empty corridor

An hour of footage at 30 frames per second gives me 108,000 frames of a corridor. Someone slips an envelope under a door. From the moment the envelope appears until it disappears, two seconds go by. That’s 60 frames, or about 0.056% of the recording.

I sample 32 frames at regular intervals. That’s one every 112.5 seconds. If I pick the starting offset uniformly at random within the first interval, what are my chances of catching even one frame of the delivery?

**2 / 112.5 ≈ 1.78%**

There are 3,375 possible starting offsets measured in frames. Only 60 of them land a sample inside those two seconds. Even if I get lucky, the person’s hand might be covering the envelope in the one frame I see.

This is why I’m careful with one of my favourite results from VideoMAE. The authors got good results masking **90–95%** of the video tokens during pretraining. They masked patches in tubes, hiding the same spatial locations across frames.

That experiment tells me how much a network can learn from the visible parts of a clip. I’d be very reluctant to use it to decide how often to check the corridor.

## 7. What should the model predict?

A ball is rolling towards the edge of a table. I pause the video.

If you ask me what happens next, I have a fairly good guess. If you ask me to draw the next frame, I’m already in trouble. I paid absolutely no attention to the pattern on the carpet.

That’s what drew me to V-JEPA. It masks regions of a video and trains a predictor to estimate the features a target encoder produces for the hidden regions. The missing region can be in the middle of the clip, so the task can involve filling in a gap as well as anticipating what comes next.

The V-JEPA 2 researchers went a step further. They used robot interaction data to train an action-conditioned model, V-JEPA 2-AC, which they used to plan actions such as picking up and placing objects.

Predicting that the ball will fall could be a very good guess based on how often balls fall in the training footage. How would I find out whether the model understood why?

I’d try two versions of the experiment. In one, the ball rolls freely. In the other, a piece of string attached to it starts to go taut. At what point does the model change its prediction?

## 8. Forty-eight minutes later

Here’s a shorter version of the [missing key problem](/understanding-attention-2017-2026/) from my last post.

| Time | What happens |
| --- | --- |
| 00:15 | Someone puts a key in a blue drawer. |
| 08:40 | A second person takes it out. |
| 17:25 | The key goes into a black backpack. |
| 32:10 | Someone carries the backpack into another room. |
| 48:30 | The first person searches the drawer. |

If I ask why the drawer is empty, I’d want the model to show me 08:40. If I ask which room to search next, 32:10 becomes useful. The key itself is completely hidden in that part of the recording.

One way to keep track of a long video is to update a state as new observations arrive. A simplified version of the update in a selective state-space model looks like this.

*h*<sub>t</sub> = *A*<sub>t</sub>*h*<sub>t−1</sub> + *B*<sub>t</sub>*x*<sub>t</sub>

A fixed-size state lets me carry information forward without keeping every token. Other options include caching the keys and values used by attention or storing clips and summaries in an external memory for later retrieval.

What would I have written down at 32:10? Probably *“Someone leaves the room carrying a bag.”* I wonder if I’d have bothered to mention which bag.

## 9. Can a teacher fill in what the student missed?

A large teacher sees 256 frames. A smaller student sees eight. I can combine the student’s task loss with a [distillation loss](/knowledge-distillation/) that rewards matching the teacher.

*L* = α<i>L</i><sub>task</sub> + β<i>L</i><sub>distill</sub>

Now make two recordings of the drawer. In one, someone removes the key and shuts the drawer. In the other, nobody touches it. Arrange things so the drawer is closed and the scene looks identical in all eight frames the student gets.

If *S* is the sampler, then *S*(A) = *S*(B). A deterministic student has to give the same answer for both recordings. The correct answers differ.

If the student can accept a longer input, I’d run it twice, first with all 256 frames and then with eight. If it gets both recordings right with 256 frames and fails with eight, I’d spend my next afternoon working on the sampler.

## 10. How I’d test whether a model is watching

I’d start by deliberately breaking the video.

- Give the model a single frame, then repeat that frame for the entire clip.
- Shuffle the frames, reverse them or swap the order of two events.
- Replace the background and leave the action alone.
- Cut out the moment the key changes hands.
- Insert unrelated footage between the key going into the bag and the bag leaving the room.

I’d be careful about interpreting a drop in accuracy. Reverse a clip of someone running and the motion might look very odd while the label *running* still fits.

I’d put more weight on pairs of naturally filmed clips. In one, someone turns a handle and opens the door. In the other, the lock holds. Can the model tell me which attempt succeeded? Does its answer stay the same when I change the colour of the door?

TempCompass pairs videos with similar static content and conflicting temporal properties. TemporalBench tests finer details such as how often an action happens, how far something moves and which event comes first.

There’s a row in [Table 2 of the TemporalBench paper](https://arxiv.org/pdf/2410.10818#page=9) that made me go back and read the evaluation procedure. The authors tried answering questions about videos **without showing the model any video at all**.

| Input on the short-video test | Multiple binary accuracy |
| --- | ---: |
| GPT-4o, text only | 26.5% |
| GPT-4o, one frame | 28.4% |
| GPT-4o, 16 frames | 38.5% |
| Human participants | 67.9% |

The researchers paired the correct caption with each incorrect alternative in turn. To get credit for a question, the model had to pick the correct caption every time. The chance level for this test was 9.5%.

That 26.5% is why I’d keep a text-only baseline in my own evaluation. I want to know how much of the answer the question and the choices have already given away.

## 11. Which model would I keep?

Here are two hypothetical models. I’ve made up the numbers to illustrate the trade-off.

| Measure | Model A | Model B |
| --- | ---: | ---: |
| Frames processed | 128 | 32 |
| Parameters | 500M | 80M |
| Action classification accuracy | 85% | 83% |
| Temporal order accuracy | 55% | 81% |
| Critical event recall | 60% | 89% |
| Long-range reasoning accuracy | 45% | 72% |

If I were sorting sports clips by activity, I might take A. If I were looking for the envelope, I’d try B first.

Then I’d look at the deliveries B missed. Did it sample the right two seconds? Could I still see the envelope after resizing the frame? Did the model recognise the delivery at the time and lose track of it half an hour later?

Each failure would send me back to a different part of the model. I’d also like to know how often it’s willing to say *“I didn’t see enough to tell.”*

## Final thoughts

When I started studying computer vision, I wanted to know how a network recognised a glass. Working on segmentation made me care about exactly where the glass ended and the table began. Representation learning got me interested in what survived inside the network, and knowledge distillation in how much of that a smaller model could learn.

Now I’m looking at a photograph of a broken glass on the floor and wondering how it got there.

A few seconds of video might show me an elbow knocking it off the table. If I go back a little further, I might see who left it near the edge. I might even spot someone reaching out to catch it.

I’d hate to read a beautifully written summary that got every object in the room right and said the person who tried to catch the glass was the one who knocked it over.

**Did the model understand what happened, or did it simply recognise what was there?**

## Further reading

### Video architectures

- [TimeSformer — Is Space-Time Attention All You Need for Video Understanding?](https://arxiv.org/abs/2102.05095)
- [ViViT — A Video Vision Transformer](https://arxiv.org/abs/2103.15691)
- [Video Swin Transformer](https://arxiv.org/abs/2106.13230)
- [VideoMamba — State Space Model for Efficient Video Understanding](https://arxiv.org/abs/2403.06977)

### Self-supervised and predictive learning

- [VideoMAE — Masked Autoencoders Are Data-Efficient Learners for Self-Supervised Video Pre-Training](https://arxiv.org/abs/2203.12602)
- [V-JEPA — Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471)
- [V-JEPA 2 — Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)

### Memory and evaluation

- [Mamba — Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [TempCompass — Do Video LLMs Really Understand Videos?](https://arxiv.org/abs/2403.00476)
- [TemporalBench — Benchmarking Fine-grained Temporal Understanding for Multimodal Video Models](https://arxiv.org/abs/2410.10818)
