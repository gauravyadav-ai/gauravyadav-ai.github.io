---

title: "When High Accuracy Models Fail in the Real World"
layout: single
author_profile: true
---

During training, my segmentation model achieved strong mIoU scores.
But when I tested it on slightly different images — it completely broke.

Not small errors. Completely unusable masks.

This post explains what actually went wrong.

---

## The Illusion of Metrics

Most computer vision models are optimized for average performance across pixels.

But real users don’t care about average pixels.

They care about:

* boundaries
* thin structures
* rare objects
* partially occluded objects

My model scored well because most pixels belong to background.

So the metric improved even while the model became worse for humans.

---

## The Failure Patterns I Observed

After analyzing predictions across datasets, failures grouped into consistent categories:

**1) Boundary collapse**
Edges were systematically over-smoothed.

**2) Small object blindness**
Objects below a certain pixel size were ignored.

**3) Occlusion confusion**
Partially hidden objects disappeared entirely.

---

## Why This Happens

CNNs optimize global loss, not perceptual correctness.

They learn dominant pixel distributions — not object understanding.

So the model predicts:

> statistically safe masks
> instead of
> semantically correct masks

---

## What I checked next

I went back to the images where the model had struggled and compared the predicted masks with the annotations. Could I still see the smaller objects? Did the outline follow the edge of the object? Those checks helped me see which mistakes persisted even when the overall score went up.

---

## Key Insight

The biggest improvements didn’t come from deeper networks.

They came from understanding **how the model fails**.

Accuracy optimization improves numbers.
Failure analysis improves reliability.

---

If we want deployable AI, we must stop asking
“how accurate is the model?”

and start asking
“when will the model break?”
