/* What's next: the ten improvement experiments (Dec 7-10), why each one, what it does, and how it went.
   To update a result: change its `status` ("planned" | "running" | "passed" | "failed" | "done") and fill `result`. */
window.NextPage = (() => {
  const UPDATED = "Dec 8, 2026";
  const BASELINE = 74.3, PASS = 74.8;

  const GROUPS = [
    { id: "pre", title: "Learning without labels", sub: "changes to pretraining, judged by the label stage they lead to", c: "var(--mint)" },
    { id: "lab", title: "Learning with labels", sub: "changes to the 10-minute label stage, same pretrained start", c: "var(--yellow)" },
    { id: "none", title: "No labels at all", sub: "a way to need fewer real labels", c: "var(--pink)" },
    { id: "check", title: "A question for V-JEPA", sub: "a test only, no training", c: "var(--blue)" },
  ];

  const EXPERIMENTS = [
    { id: "E5", group: "pre", title: "Agreement across time", cost: "pretraining + 2 label runs, about 3 hours",
      why: "Single-frame LeJEPA, which makes crops of one picture agree, adapted best once labels arrived (74.9 against 69.5). Predicting the future gave the best features before labels. Each did one half of the job well.",
      idea: "Take the crops from <b>different moments</b> of the same clip: a crop of the legs now must agree with the whole person half a second later. The model has to recognise the person through changes of pose, which is what re-identification asks. Predicting the future stays as a second goal.",
      status: "failed", result: "Better without labels (validation 42.7 against 39.7), but a worse start once labels arrived: 72.7 and 72.8 against 74.3. Making every frame of a clip agree also rewards what the frames share, and in MARS that is the camera and its background: the camera probe rose to 58%, against 48%." },
    { id: "E6", group: "pre", title: "Hide the camera from the start", cost: "pretraining + 2 label runs, about 3 hours",
      why: "Every model we trained without labels learned the camera first. The camera loss lowered the camera probe from 58% to 49%, but we only used it once labels were already there.",
      idea: "Camera numbers come free with the footage, so the same \"guess the camera, then do the opposite\" helper can run <b>during pretraining</b>. The easiest shortcut is blocked before it is learned, and no identity labels are needed.",
      status: "failed", result: "Three runs scored 74.4, 74.9 and 74.2, an average of 74.5, under the 74.8 pass mark. Pretraining did hide the camera (its camera guesser ended at 18%), but the label stage already removes the camera on its own, so starting from a camera-blind model added nothing measurable." },
    { id: "E7", group: "pre", title: "Predict body parts", cost: "pretraining + 2 label runs, about 3.5 hours",
      why: "The predictor sees one summary per frame. Small details such as a bag strap or the colour of shoes can get lost in a summary, yet they look the same on every camera.",
      idea: "Also predict four bands of the body (head, torso, legs, feet) in the future frames. To do that, the model has to describe each part of the person separately.",
      status: "passed", result: "Passed clearly: 75.5 and 75.2, an average of 75.35 against the 74.8 mark, and the test set agrees (mAP 54.3 and 53.4, against 51.2 and 49.4). Oddly, it was worse before labels (36.7 against 39.7). Predicting body parts makes the model keep small details in its patch tokens; the label-free score cannot see them, but the label stage can use them." },
    { id: "E9", group: "pre", title: "Bigger model, sharper pictures", cost: "pretraining + 2 label runs, about 10 hours",
      why: "Fine-tuned with the same recipe, ViT-L beat ViT-B by 4 mAP: a bigger model helps once it is trained well. Our ViT-Tiny reads 128×64 pictures.",
      idea: "ViT-Small (22 million numbers, four times Tiny) reading the full 256×128 pictures in 16×16 squares. It gets the same number of pieces per picture, but each piece shows twice the detail.",
      status: "failed", result: "A model four times bigger reading pictures with four times the pixels scored 74.1 and 73.8, below the 74.3 we started from. It learned the camera more strongly (the camera probe rose to 70%) and, with only 525 people to learn from, peaked early and then slipped. More detail helped when the training task asked for it (E7), not from size alone." },
    { id: "E1", group: "lab", title: "Weight the frames", cost: "2 label runs, about 25 minutes",
      why: "A clip's fingerprint is a plain average of its frames, so a blurry frame or one where someone walks in front counts as much as a sharp one.",
      idea: "A small extra layer gives every frame a score and averages with those weights, so clear frames count more.",
      status: "failed", result: "The first two runs scored 74.5 and 75.2, just over the pass mark. A third run scored 73.5, so the three runs average 74.4, under the 74.8 mark: the first two were a lucky draw. Stacked on top of E7 it also made things worse (74.15 against 75.35)." },
    { id: "E2", group: "lab", title: "Positives from other cameras", cost: "2 label runs, about 25 minutes",
      why: "The triplet rule picks the least similar clip of the same person. That clip is often from the same camera, where a matching background makes it too easy.",
      idea: "Only count clips of the same person <b>from other cameras</b> as positives, so the rule always asks the real question: is this the same person on a different camera?",
      status: "failed", result: "Three runs scored 74.3, 74.8 and 74.5, an average of 74.53, under the pass mark. The camera loss and erasing already push the model to match people across cameras, so insisting on it in the triplet added nothing." },
    { id: "E3", group: "lab", title: "A memory of look-alikes", cost: "2 label runs, about 25 minutes",
      why: "Going from 8 to 32 people per step was V-JEPA's best late gain: more people means a real look-alike is more often in the batch. Our GPU cannot hold many more.",
      idea: "Keep the 2,048 most recent fingerprints from earlier batches and use them as extra \"different person\" examples. Look-alikes show up far more often, at almost no memory cost.",
      status: "failed", result: "73.7 on both runs, below the 74.3 we started from. The remembered fingerprints come from older versions of the model, which changes quickly during training, so many of the 'hard' negatives in the memory are out of date." },
    { id: "E4", group: "lab", title: "Learn from V-JEPA", cost: "2 teacher passes + 2 label runs, about 1 hour",
      why: "V-JEPA ViT-L is 17 points ahead of our model. It already knows which people look alike and which only seem to.",
      idea: "Teach our small model to arrange people the way V-JEPA does: in every batch, how similar each pair of clips looks should match V-JEPA's view. Our model stays small enough to run in this page. To keep it fair, on 525 people the teacher is a ViT-B that never saw the validation people.",
      status: "failed", result: "73.6 and 74.3. The student did become more camera-blind, like its teacher, but copying how a model 15 times bigger arranges people did not help the small model tell them apart." },
    { id: "E8", group: "none", title: "Pseudo-identities", cost: "1 run + 2 label runs, about 1.5 hours",
      why: "Our best trick without labels (36.1% Rank-1) used pairs of clips on different cameras that chose each other as best match. The most confident half of those pairs were 93% right.",
      idea: "Group all training clips into \"probably the same person\" clusters, train as if those groups were real names, and regroup every few epochs as the model gets better. If it works, fewer real labels are needed.",
      status: "failed", result: "Without a single identity label, grouping lifted validation mAP from 39.7 to 55.1 and test Rank-1 from 29.6 to 46.0 (our earlier pseudo-pair method reached 36.1): our best label-free result. But as a starting point for the label stage it scored 72.2 and 73.1, below 74.3. The groups are only about half pure, so they taught the model to merge people who look alike, which is exactly what labels then have to undo." },
    { id: "E10", group: "check", title: "Does V-JEPA use motion?", cost: "1 test, about 15 minutes",
      why: "An open question from the report's limits: V-JEPA reads 16 frames in order, but we never checked whether the order matters to it.",
      idea: "Score V-JEPA ViT-L with its frames in the right order and again shuffled. If the score barely moves, it recognises people by appearance alone.",
      status: "done", result: "The order barely matters. Played backwards: -0.6 Rank-1. Frame pairs shuffled: -0.5. All 16 frames shuffled: -1.7. V-JEPA recognises people almost entirely by how they look, not how they move." },
  ];

  const STATUS = { planned: "Planned", running: "Running", passed: "Passed", failed: "No gain", done: "Done" };

  function card(e) {
    return `<article class="card nx-card" style="--c:${GROUPS.find((g) => g.id === e.group).c}">
      <div class="nx-top"><span class="nx-id">${e.id}</span><span class="nx-status s-${e.status}">${STATUS[e.status]}</span></div>
      <h3>${e.title}</h3>
      <div class="nx-row"><span class="label">What we saw</span><p>${e.why}</p></div>
      <div class="nx-row"><span class="label">The idea</span><p>${e.idea}</p></div>
      ${e.result ? `<div class="nx-row nx-result"><span class="label">Result</span><p>${e.result}</p></div>` : ""}
      <div class="nx-cost">${e.cost}</div>
    </article>`;
  }

  function render() {
    const count = (s) => EXPERIMENTS.filter((e) => e.status === s).length;
    return `
    <div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--yellow)"></span>WHAT'S NEXT · DEC 7 TO 10</span>
      <h1>Ten ways to make it <mark data-tag="PASS MARK · ${PASS}">better.</mark></h1>
      <p>Over four days we test ten ideas for improving our Temporal LeJEPA, one change at a time, with the same rules as the
        rest of the project. This page explains each idea and fills in as results come in.</p>
    </div>

    <div class="nx-rules">
      <div class="card"><span class="label">Same starting point</span><b>${BASELINE}</b><small>validation mAP of our best Temporal LeJEPA (web cut-outs v2). Every idea changes one thing on top of it.</small></div>
      <div class="card"><span class="label">Two runs each</span><b>×2</b><small>Repeating a run with a different seed moved test scores by up to 2 points, so every idea runs twice and we average.</small></div>
      <div class="card"><span class="label">Pass mark</span><b>${PASS}</b><small>average validation mAP, half a point above today. The test set never decides; it is only reported at the end.</small></div>
    </div>

    <div class="nx-progress">
      <span class="label">Progress · updated ${UPDATED}</span>
      <span class="nx-status s-planned">${count("planned")} planned</span>
      <span class="nx-status s-running">${count("running")} running</span>
      <span class="nx-status s-passed">${count("passed")} passed</span>
      <span class="nx-status s-failed">${count("failed")} no gain</span>
      <span class="nx-status s-done">${count("done")} done</span>
    </div>

    ${GROUPS.map((g) => `
      <section class="nx-group">
        <h2 class="nx-gtitle" style="--c:${g.c}">${g.title}<small>${g.sub}</small></h2>
        <div class="nx-grid">${EXPERIMENTS.filter((e) => e.group === g.id).map(card).join("")}</div>
      </section>`).join("")}

    <div class="callout key"><span class="callout-k">THEN</span><div>Ideas that pass are combined and checked again, because
      gains from separate ideas often do not add up. The winning recipe is retrained on all 625 people and tested once. It
      replaces today's 67.9 / 63.0 only if it beats it; either way, every result, including the ones that fail, ends up here
      and in the report.</div></div>`;
  }

  return { render, experiments: EXPERIMENTS };
})();
