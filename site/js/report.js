/* =====================================================================================
   The report: the whole project as readable chapters, in the order it happened.
   All numbers are MARS test results (Rank-1 / mAP, in %) unless a figure says otherwise.
   ===================================================================================== */
window.ReportPage = (() => {
  const { figure, bars, columns, line, table, flow } = window.Charts;
  const callout = (k, html) => `<div class="callout ${k}"><span class="callout-k">${{ meant: "WHAT IT MEANT", note: "NOTE", key: "KEY IDEA" }[k] || k}</span><div>${html}</div></div>`;
  const pts = (xs, ys) => xs.map((x, i) => [x, ys[i]]);

  // validation-curve data (from the training logs)
  const tinyFromTL = pts([0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60],
    [31.4,45.0,57.7,62.2,66.0,67.5,66.7,69.4,68.9,68.5,68.4,69.1,69.1,68.7,68.2,68.2,68.1,68.8,69.5,68.9,69.0,67.7,68.1,69.2,69.1,67.7,68.5,68.4,68.4,68.4,68.4]);
  const tinyFromRandom = pts([2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60],
    [5.1,14.4,20.7,27.5,29.6,34.6,38.3,43.9,44.1,48.3,50.5,51.4,52.5,54.1,54.7,56.4,57.5,58.2,60.7,61.7,61.5,63.0,63.3,64.0,64.4,64.5,64.8,64.7,64.7,64.7]);

  const CHAPTERS = [
    // ------------------------------------------------------------------------------------------------ 1
    { id: 1, short: "The task & the data", title: "Finding someone again", kicker: "The task, the data and the scores", c: "var(--blue)",
      body: () => `
      <p>Imagine a campus with six security cameras. Someone walks past camera 1, and we want to know where else they went.
        A <b>person re-identification</b> (re-ID) system takes a short video of that person and searches the footage from the
        other cameras for the same person. Faces are usually too small or turned away, so it has to go by clothes, body shape,
        bags and the way people walk.</p>
      <p>The hard part: the <i>same</i> person can look very different on two cameras (lighting, colour balance, angle,
        background), while two <i>different</i> people in similar clothes can look almost identical.</p>
      <h3>The data: MARS</h3>
      <p>MARS has <b>1,261 people</b> filmed by <b>6 cameras</b> on a university campus, in about 20,000 short clips
        (<i>tracklets</i>). The official split gives 625 people for training and 636 different people for testing, plus
        "distractor" clips that match nobody. Test people never appear in training, so the model always meets strangers.</p>
      ${figure("1.1", "MARS is uneven, which tempts a model to learn the camera", `<div class="fig-two">
        <div><div class="label">Training clips per camera</div>${bars({ rows: [1816, 1957, 1321, 750, 1880, 574].map((v, i) => ({ label: `CAM ${i + 1}`, values: v })), max: 2000, dec: 0 })}</div>
        <div><div class="label">Cameras each training person appears on</div>${bars({ rows: [6, 221, 184, 137, 55, 22].map((v, i) => ({ label: `${i + 1} camera${i ? "s" : ""}`, values: v })), max: 240, dec: 0 })}</div>
      </div>`, "Most people were seen by only 2 to 4 cameras, and some cameras have three times more clips than others. Recognising a camera's typical background already tells a model a lot about who it might be.")}
      <h3>Fair testing: validation people</h3>
      <p>From the 625 training people we held back <b>100 as validation people</b>. Every decision (which epoch to keep, which
        setting, whether an idea stays) was made on them. The 636 test people were only used to <i>report</i> numbers, never to
        choose anything; otherwise we would slowly tune the system to the test set. At the very end, once every choice was made,
        the final recipe was retrained on all 625 people.</p>
      ${callout("note", "Validation scores are always higher than test scores (often 80 vs 70). Searching among 100 people is easier than among 636 plus distractors. Only test numbers are compared between models.")}
      <h3>The scores</h3>
      <div class="defs">
        <div><b>Rank-1</b><span>How often the very first result is the right person.</span></div>
        <div><b>mAP</b><span>Whether <i>all</i> of the person's clips are near the top, not only the first. Stricter.</span></div>
        <div><b>Camera probe</b><span>Our own warning light: a tiny classifier guesses the camera from a fingerprint. Random guessing gets about 17%. High = the fingerprint still "knows" the camera, which is bad.</span></div>
      </div>
      <h3>The hardware</h3>
      ${callout("note", "Everything in this report was trained on one consumer graphics card: an <b>NVIDIA GeForce RTX 4080</b> with 16 GB of memory (PyTorch, Windows 11). Pretraining our Temporal LeJEPA takes about 3 hours, one label run about 10 minutes, and fine-tuning V-JEPA ViT-L about 3.3 hours.")}` },

    // ------------------------------------------------------------------------------------------------ 2
    { id: 2, short: "Learning without labels", title: "It learned the camera, not the person", kicker: "LeJEPA, our Temporal LeJEPA, and the camera shortcut", c: "var(--mint)",
      body: () => `
      <p>The brief: build re-ID on a <b>JEPA world model</b>, with LeJEPA as the baseline. JEPA models learn without labels by
        predicting the <i>fingerprints</i> of hidden or future parts of the input, not the pixels. LeJEPA adds <b>SIGReg</b>,
        a rule that keeps fingerprints spread out so the network can't cheat by giving everything the same fingerprint.</p>
      <h3>First try: LeJEPA from scratch (iLIDS-VID)</h3>
      <p>The training loss fell smoothly for 100 epochs, which normally means "learning well". But re-ID got <i>worse</i>:</p>
      ${figure("2.1", "A falling loss, a failing model", line({
        series: [{ name: "LeJEPA Rank-1", points: pts([0,10,20,30,40,50,60,70,80,90,100], [0.7,4.7,5.3,8.7,6.0,6.7,4.0,6.0,6.0,3.3,2.7]) }],
        xLabel: "epoch", yLabel: "Rank-1 (%)", xMin: 0, xMax: 100, yMin: 0, yMax: 12, hline: { y: 8.9, label: "raw pixels 8.9" }, xTicks: 10, yTicks: 4 }),
        "Re-ID peaked at epoch 30, below simply comparing pixels, then sank. The network was getting better at its own puzzle and worse at ours.")}
      <p>Why? For each clip we checked whether its most similar clip came from the <b>same camera</b>. With two cameras and every
        person on both, that should happen about half the time if the camera didn't matter.</p>
      ${figure("2.2", "The camera shortcut: nearest neighbour from the same camera", bars({ rows: [
        { label: "Raw pixels", values: 90 }, { label: "Untrained ViT-Tiny", values: 92 }, { label: "LeJEPA, epoch 30", values: 98, hi: true },
        { label: "LeJEPA, epoch 100", values: 99, hi: true }, { label: "+ colour changes", values: 98 }, { label: "+ colour + crops", values: 95 },
        { label: "+ colour + crops + background swap", values: 81 }], max: 100, unit: "%", dec: 0, ref: 50 }),
        "LeJEPA made the camera bias worse. Only swapping the background (cutting the person out and pasting them onto another clip's background) clearly reduced it.")}
      ${callout("key", "LeJEPA's two views come from the same frame, so they share the camera's tint, lighting and background. Matching those is the cheapest way to solve the puzzle. This is <b>shortcut learning</b>, and it follows us through the whole project.")}
      <h3>Our model: Temporal LeJEPA</h3>
      <p>We moved to MARS (30× bigger) and built our own world model. If a network must predict how a video of a person
        <i>continues</i>, it should have to understand that person.</p>
      ${figure("2.3", "Temporal LeJEPA", flow([
        { tag: "INPUT", t: "8 frames", d: "of one person" }, { tag: "ENCODER", t: "ViT-Tiny", d: "each frame → fingerprint" },
        { tag: "PREDICTOR", t: "4 past → 4 future", d: "guess future fingerprints", k: "y" },
        { tag: "LOSS", t: "error + SIGReg", d: "0.95 × error + 0.05 × SIGReg", k: "b" }]),
        "After training, the predictor is thrown away. A clip's fingerprint is the average of its frames' fingerprints.")}
      ${figure("2.4", "Label-free results on MARS", table({ head: ["Model (no labels)", "Rank-1", "mAP", "Camera probe"], rows: [
        ["Raw pixels", "8.6", "3.8", "57%"], ["LeJEPA, ViT-Tiny (baseline)", "27.4", "12.8", "—"], ["<b>Temporal LeJEPA (ours)</b>", "<b>33.9</b>", "<b>17.3</b>", "76%"],
        { sub: true, cells: ["+ extra training, no pairs (control)", "32.7", "17.3", "78%"] }, { sub: true, cells: ["+ pull guessed same-person pairs together", "36.1", "18.2", "66%"] },
        { sub: true, cells: ["+ contrastive guessed pairs", "36.0", "18.9", "72%"] }, ["“who” part of a who/how split", "30.6", "15.5", "—"],
        ["Temporal LeJEPA + web cut-outs v2 (chapter 6)", "29.6", "18.5", "—"], { sub: true, cells: ["<b>+ pseudo-identities (chapter 8)</b>", "<b>46.0</b>", "<b>31.2</b>", "64%"] }], hi: [2, 8] }),
        "Guessed pairs: two clips on different cameras that pick each other as best match. Keeping the most confident half gave pairs that were 93% right. Pseudo-identities came much later: whole groups of clips that look like one person.")}
      <p>Temporal LeJEPA beat the baseline (27.4 → 33.9), and its predictions were real: about 18× more accurate than a lazy
        "the future looks like the past" guess. But the camera probe still guessed the camera <b>76%</b> of the time.
        A camera's colours and background are perfectly predictable from frame to frame, so a prediction task has every
        reason to keep them.</p>
      ${callout("meant", "Four very different label-free ideas all stopped between 33% and 36%, so we turned to a much bigger model that had seen far more video. Much later, one more label-free idea did break through: grouping all training clips into pseudo-people and treating each group as a person reached 46.0% (chapter 8).")}` },

    // ------------------------------------------------------------------------------------------------ 3
    { id: 3, short: "V-JEPA 2.1, frozen", title: "Borrowing a big world model", kicker: "Meta's V-JEPA 2.1: frozen, label-free, then labels", c: "var(--pink)",
      body: () => `
      <p><b>V-JEPA 2.1</b> is Meta's JEPA world model for video: the same family of ideas as ours (predict hidden parts of a
        video as fingerprints), but trained on a vastly bigger collection of video with a much bigger network. ViT-B has
        87 million numbers, 16× our ViT-Tiny. It reads 16 frames at 256×128 and outputs 1,024 tokens of 768 numbers each.</p>
      <h3>How you read it matters more than you'd think</h3>
      ${figure("3.1", "Frozen V-JEPA, no training at all", bars({ rows: [
        { label: "ViT-B: average of all 1,024 tokens", values: 4.3 }, { label: "ViT-B: centre tokens + whitening", values: 27.3, hi: true },
        { label: "ViT-L: centre tokens + whitening", values: 16.4 }, { label: "Our Temporal LeJEPA (reference)", values: 33.9, dim: true }], max: 40, unit: "%" }),
        "Averaging everything gave 4.3% Rank-1, while the camera could be guessed 97% of the time: V-JEPA described the scene, not the person. Reading only the centre (where the person is) and whitening (giving every direction of the fingerprint an equal vote) fixed most of it.")}
      <h3>Label-free training on top: it fails again</h3>
      <p>We trained a small head on frozen V-JEPA with our best label-free recipe (predict the future, stay constant over time,
        guessed pairs, SIGReg). Every epoch made it worse.</p>
      ${figure("3.2", "Label-free heads on frozen V-JEPA ViT-B", line({ series: [
        { name: "head that starts as the readout", points: pts([0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100], [27.3,28.1,27.7,27.1,26.5,25.7,25.8,24.6,24.9,24.3,23.5,23.4,23.6,23.2,23.5,23.3,23.1,23.0,23.0,22.8,22.8]) },
        { name: "head that starts from random numbers", points: pts([5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100], [13.6,16.8,16.1,16.0,15.4,16.3,16.4,16.0,15.3,15.9,15.1,15.7,15.1,14.9,14.4,14.4,14.5,14.2,14.2,14.3]) }],
        xLabel: "epoch", yLabel: "Rank-1 (%)", xMin: 0, xMax: 100, yMin: 10, yMax: 32, hline: { y: 27.3, label: "untrained readout 27.3" }, xTicks: 10 }),
        "Predicting the future, staying constant and roughly-right pairs can all be satisfied by keeping scene and camera information. None of them says what makes two people different.")}
      <h3>Then: labels</h3>
      <p>JEPA models are always judged the same way: learn without labels first, then train a small model on top with labelled
        data. We did exactly that. Each step showed 32 training people × 4 clips, with two standard re-ID losses:</p>
      <div class="defs">
        <div><b>ID loss</b><span>Guess which training person this is. The camera can't help, because every person appears on several cameras.</span></div>
        <div><b>Triplet loss</b><span>The hardest same-person clip must be closer than the most similar other person, by a margin.</span></div>
      </div>
      ${figure("3.3", "A head trained with labels on frozen V-JEPA (3 runs each)", table({ head: ["Encoder", "Training goals", "Rank-1", "mAP"], rows: [
        ["ViT-B", "labels only", "54.0 ± 1.0", "38.5 ± 0.5"], ["ViT-B", "labels + future prediction", "54.4 ± 0.5", "38.6 ± 0.4"],
        ["ViT-L", "<b>labels only</b>", "<b>57.1 ± 0.2</b>", "<b>42.1 ± 0.2</b>"], ["ViT-L", "labels + future prediction", "54.3 ± 0.9", "40.6 ± 0.3"]], hi: [2] }),
        "From 36% (best label-free) to 54% after one minute of training. Adding our future-prediction loss was neutral on ViT-B and hurt ViT-L.")}
      ${callout("meant", "The identity information was inside V-JEPA all along; labels told the head which part to keep. The bigger ViT-L was <i>worse</i> without labels and <i>better</i> with them: it holds more scene detail, which drowns identity in a simple readout. Re-ranking (two clips that list each other as best matches are probably the same person) lifted ViT-B to 59.0 / 51.7.")}` },

    // ------------------------------------------------------------------------------------------------ 4
    { id: 4, short: "Fine-tuning V-JEPA", title: "From 54 to 84.5, one step at a time", kicker: "Letting V-JEPA itself learn, and every trick we tested", c: "var(--yellow)",
      body: () => `
      <p>Frozen, V-JEPA can only offer the features it already has. To go further, its own layers had to adapt. We unlocked the
        top layers and trained them gently (10× slower than the head, warm-up, clipped updates), starting from the trained head
        so the first steps don't damage what V-JEPA knows. Every step below was kept only if <b>validation</b> agreed.</p>
      ${figure("4.1", "The ladder (each step includes everything to its left)", columns({
        cats: ["first fine-tune<br>4 layers", "sharper<br>images", "8 layers<br>+ erasing", "+ camera<br>loss", "all 625<br>people", "+ test<br>extras", "32 people<br>per step", "+ re-<br>ranking"],
        series: ["Rank-1", "mAP"], data: [[68.3, 68.9, 76.8, 77.8, 79.4, 80.5, 81.6, 83.9], [53.8, 54.6, 65.9, 66.4, 68.9, 70.3, 71.9, 81.9]] }),
        "Unlocking more layers with harder training was the biggest jump; 32 people per step added 1 to 2 points; re-ranking mostly lifts mAP.")}
      <div class="steps">
        <div><b>Sharper images: a wrong guess.</b> We suspected blurry 128×64 frames hid details like logos and straps. Full 256×128 gave only +0.6. Kept (it's free), but resolution wasn't the bottleneck.</div>
        <div><b>8 layers + random erasing: +8 points.</b> Erasing covers a random rectangle in every frame, like a pole or another pedestrian, so the model must use several body parts. Unlocking all 12 layers added nothing.</div>
        <div><b>Test-time extras: +1 to 1.5.</b> Read two different 16-frame clips and their mirror images, and average.</div>
        <div><b>Hiding the camera on purpose.</b> A small helper tries to guess the camera; the gradient is flipped on its way back into V-JEPA, so V-JEPA learns to make guessing harder (gradient reversal). Camera probe 58% → 49%.</div>
        <div><b>All 625 people.</b> Once validation had made every choice, the final recipe was retrained on everyone: +1.5. Camera probe 43%, the lowest of the project.</div>
      </div>
      ${figure("4.2", "Validation mAP while fine-tuning", line({ series: [
        { name: "4 layers", points: pts([0,1,2,3,4,5,6,7,8,9,10,11,12], [62.0,68.2,70.7,72.8,72.0,73.9,73.7,75.0,76.0,75.7,76.3,76.4,76.4]) },
        { name: "12 layers", points: pts([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25], [62.0,70.8,74.4,76.4,76.4,77.7,79.4,79.0,80.8,81.5,81.2,82.3,82.0,81.7,82.4,82.3,82.8,82.7,83.2,83.3,83.2,83.2,83.3,83.2,83.3,83.3]) },
        { name: "8 layers + erasing", points: pts([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25], [62.0,71.1,75.0,77.1,77.3,78.1,79.8,79.4,81.1,81.6,81.5,82.3,82.3,82.2,82.8,82.8,82.9,83.0,83.4,83.6,83.5,83.4,83.3,83.3,83.5,83.5]) },
        { name: "8 layers + erasing + camera loss", points: pts([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25], [62.0,71.2,75.6,77.7,77.5,78.8,80.3,79.9,81.2,82.2,81.8,82.8,83.0,83.2,83.6,83.4,83.2,83.9,83.7,83.9,84.2,84.1,84.1,84.1,84.1,84.0]) }],
        xLabel: "epoch", yLabel: "validation mAP (%)", xMin: 0, xMax: 25, yMin: 60, yMax: 90, yTicks: 6 }), "Hover the chart to read values. All runs start from the same trained head (epoch 0).")}
      <h3>The biggest late win: harder examples</h3>
      <p>The training logs showed that <b>98% of triplets were already solved</b> halfway through. A solved triplet teaches
        nothing. The reason: each step showed only 8 people, so a real look-alike was rarely in the batch. Gradient
        checkpointing (recomputing instead of storing) freed enough memory for <b>32 people per step</b>.</p>
      ${figure("4.3", "8 vs 32 people per step: triplets already solved", line({ series: [
        { name: "8 people per step", points: pts([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25], [66,83,88,90,92,93,93,95,95,95,96,97,97,97,98,97,98,97,98,98,98,98,98,98,99]) },
        { name: "32 people per step", points: pts([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40], [43,64,73,76,79,82,85,85,88,89,90,91,93,93,94,94,95,95,95,95,96,96,97,97,97,97,97,98,97,98,98,98,97,97,97,98,98,98,98,98]) }],
        xLabel: "epoch", yLabel: "triplets solved (%)", xMin: 0, xMax: 40, yMin: 40, yMax: 100, xTicks: 8, yTicks: 6 }),
        "With 32 people the examples stay hard for longer, and validation mAP ends 2 points higher (86.2 vs 84.2).")}
      ${figure("4.4", "People per step (Rank-1 / mAP)", table({ head: ["Training people", "People per step", "1 clip", "Extras", "Extras + re-ranked"], rows: [
        ["525", "8", "77.8 / 66.4", "78.3 / 67.6", "80.0 / 79.1"], ["525", "32", "80.1 / 68.8", "80.3 / 70.2", "82.0 / 80.8"],
        ["625", "8", "79.4 / 68.9", "80.5 / 70.3", "81.1 / 80.0"], ["625", "<b>32</b>", "<b>80.9 / 70.7</b>", "<b>81.6 / 71.9</b>", "<b>83.9 / 81.9</b>"]], hi: [3] }))}
      <h3>What didn't help</h3>
      <div class="steps">
        <div><b>300 extra people from iLIDS-VID.</b> About 1 point worse: they come from a different world (an airport), and the camera loss got busy hiding the <i>dataset</i> instead of the camera.</div>
        <div><b>Teaching V-JEPA to predict the future first.</b> Its readout fell from 45.4 to 31.6: it learned to make fingerprints barely change over time, which makes the future trivially easy to predict.</div>
        <div><b>Person cut-out pretraining.</b> Tied with the original (validation mAP 86.0 and 86.3 vs 86.2). See chapter 6.</div>
        <div><b>An ensemble of 3 models.</b> Slightly better mAP (83.8 / 82.7) but no better Rank-1 for 3× the cost.</div>
      </div>
      <h3>The same recipe on the bigger ViT-L</h3>
      <p>Last, we took the finished recipe (last 8 layers, 256×128, erasing, camera loss, 32 people per step, all 625 people,
        35 epochs) and ran it once, unchanged, on <b>V-JEPA 2.1 ViT-L</b>: 300M parameters and 24 layers instead of 87M and 12. Nothing
        was tuned for it, so the only difference is the model's size. It took about 3 hours on our RTX 4080.</p>
      ${figure("4.5", "ViT-B vs ViT-L, same recipe (all 625 people)", table({ head: ["Model", "1 clip", "Extras", "Extras + re-ranked", "Camera probe"], rows: [
        ["V-JEPA ViT-B (87M)", "80.9 / 70.7", "81.6 / 71.9", "83.9 / 81.9", "43%"],
        ["<b>V-JEPA ViT-L (300M)</b>", "<b>83.2 / 75.0</b>", "<b>83.2 / 76.0</b>", "<b>84.5 / 83.8</b>", "44%"]], hi: [1] }),
        "Rank-1 / mAP. The bigger model gains about 4 mAP points before re-ranking, more than run-to-run noise; re-ranking narrows the gap to 2.")}
      ${callout("meant", "Frozen, the bigger model barely helped (57.1 vs 54.0). Fine-tuned with the full recipe, it does: ViT-L is our best model overall. Most of its gain is in mAP, meaning it ranks <i>all</i> of a person's other tracklets higher, not just the first match.")}` },

    // ------------------------------------------------------------------------------------------------ 5
    { id: 5, short: "Our model, with labels", title: "Giving our model the same chance", kicker: "Temporal LeJEPA with labels, rematched with every improvement", c: "var(--red)",
      body: () => `
      <p>V-JEPA got labels and a long list of improvements, so our own model deserved the same. We gave the Temporal LeJEPA
        encoder the identical recipe: the same labelled people, losses, erasing, camera loss, test extras and re-ranking. And to
        check that our pretraining really helps, we ran it a second time starting from <b>random numbers</b>.</p>
      ${figure("5.1", "Same recipe, different starting point (525 people)", line({ series: [
        { name: "starts from Temporal LeJEPA", points: tinyFromTL }, { name: "starts from random numbers", points: tinyFromRandom }],
        xLabel: "epoch", yLabel: "validation mAP (%)", xMin: 0, xMax: 60, yMin: 0, yMax: 75, xTicks: 6 }),
        "Our pretrained start is useful from the first epochs and finishes higher.")}
      ${figure("5.2", "ViT-Tiny with labels and every improvement", table({ head: ["Training people", "Start", "Rank-1", "mAP", "Extras + re-ranked", "Camera probe"], rows: [
        ["525", "random numbers", "54.1", "40.2", "56.2 / 50.7", "74%"], ["525", "Temporal LeJEPA", "60.0", "45.2", "61.0 / 54.4", "48%"],
        ["625", "random numbers", "55.5", "41.7", "58.6 / 52.6", "75%"], ["625", "<b>Temporal LeJEPA</b>", "<b>62.3</b>", "<b>48.2</b>", "<b>64.0 / 57.7</b>", "<b>44%</b>"]], hi: [3] }))}
      ${callout("meant", "Temporal pretraining beats a random start by 6.8 points with identical training, and the camera probe tells the clearest story: 44% against 75%. Pretraining packed in both identity and camera, and once labels showed which one mattered, the model could let the camera go. The remaining gap to V-JEPA (about 18 points at this stage) is what pretraining on a huge amount of video buys. Chapter 6 narrows it.")}` },

    // ------------------------------------------------------------------------------------------------ 6
    { id: 6, short: "Person cut-outs", title: "People without the background", kicker: "Cut-outs from web video, the silhouette shortcut, and LUPerson", c: "var(--blue)",
      body: () => `
      <p>Our professor's idea: the camera keeps sneaking in through the background, so pretrain on people <b>cut out of their
        background</b>, taken from ordinary walking videos found on the web. No labels needed, and no camera to learn.</p>
      ${figure("6.1", "From a web video to a cut-out tracklet", flow([
        { tag: "1", t: "Detect", d: "Faster R-CNN on every 2nd frame" }, { tag: "2", t: "Track", d: "link boxes by overlap" },
        { tag: "3", t: "Crop", d: "256×128 per person" }, { tag: "4", t: "Mask", d: "DeepLabV3, keep only the target", k: "y" },
        { tag: "5", t: "Filter", d: "drop the blurriest 10%" }, { tag: "OUT", t: "Cut-out tracklet", k: "b" }]),
        "Filters also remove people touching the frame edge, sitting or overlapping, and masks that cover too little or too much.")}
      <p>From 80 Pexels clips plus the MOT17 and MOT20 tracking videos we got <b>2,999 tracklet pieces</b> (119,156 crops).</p>
      <h3>The silhouette shortcut (version 1)</h3>
      <p>We pretrained V-JEPA further by hiding parts of each cut-out and predicting them. Its re-ID readout <i>fell</i>, from
        45.4 / 26.4 to 25.1 / 13.3. On a flat grey background, the <b>outline</b> of the body gives the answer away: the model
        learned the silhouette instead of the person's appearance. A new shortcut, with the same old lesson.</p>
      <h3>Version 2: closing the shortcut</h3>
      <div class="defs defs-3">
        <div><b>Two views</b><span>Predict a second, different view of the person, not the same picture.</span></div>
        <div><b>Same colours</b><span>Both views keep identical colours, so colour stays a real identity cue.</span></div>
        <div><b>Body-part targets</b><span>Predict 4 body regions (head to feet), not a single blob.</span></div>
        <div><b>A frozen teacher</b><span>The original V-JEPA makes the targets, so they can't drift.</span></div>
        <div><b>Messy outlines</b><span>Masks randomly grow or shrink; the background is grey, flat colour or noise.</span></div>
        <div><b>Hide 40–75%</b><span>Large hidden areas, so the outline alone can't solve it.</span></div>
        <div><b>Silhouette adversary</b><span>A helper tries to read the outline; the model is pushed to hide it (like the camera loss).</span></div>
      </div>
      <p>The readout now went <i>up</i> instead of down (47.2 / 28.0). But with labels, V-JEPA tied: validation mAP 86.3
        (v2) and 86.0 (v1) against 86.2 without cut-outs. V-JEPA had already seen millions of videos, so a few thousand cut-outs
        couldn't add much. <b>Our small model is where they paid off:</b></p>
      ${figure("6.2", "Our Temporal LeJEPA, pretrained with and without cut-outs (all 625 people, re-ranked)", bars({
        rows: [{ label: "random start", values: [58.6, 52.6] }, { label: "MARS only", values: [64.0, 57.7] },
          { label: "+ web cut-outs v1", values: [65.9, 59.8] }, { label: "+ web cut-outs v2", values: [67.9, 63.0] },
          { label: "+ body-part prediction (chapter 8)", values: [69.4, 64.5], hi: true }],
        series: ["Rank-1", "mAP"], max: 80 }), "With cut-outs v2: 65.5 / 53.5 plain, 66.0 / 53.8 with extras, 67.9 / 63.0 re-ranked (camera probe 47%). Body-part prediction, the one winner of chapter 8, then lifted it to 69.4 / 64.5.")}
      <h3>More of it? LUPerson</h3>
      <p>Data clearly helped, so we fetched more: 100 street-walking videos from 100 cities (the LUPerson list), 3 minutes each
        (5 hours). Walking-camera footage keeps people in view only briefly, so it gave 2,302 new people: about 1.8× our pool, not
        the 10× we hoped. Result: <b>no gain</b>.</p>
      ${figure("6.3", "Adding LUPerson (validation mAP, 525 people)", bars({ rows: [
        { label: "web cut-outs v2", values: 74.3, hi: true }, { label: "+ LUPerson (web clips ½ of each step)", values: 73.4 },
        { label: "+ LUPerson (web clips ⅓ of each step)", values: 74.4 }], max: 80 }),
        "Keeping MARS's share of each step the same (⅓) ruled out the obvious excuse: the extra people simply didn't add anything at this scale.")}` },

    // ------------------------------------------------------------------------------------------------ 7
    { id: 7, short: "The surprise", title: "One frame beat four", kicker: "Single-frame LeJEPA vs our Temporal LeJEPA, both with labels", c: "var(--mint)",
      body: () => `
      <p>To complete the ablation, we gave plain single-frame LeJEPA the same label training as our temporal model. Same data
        (MARS only), same recipe, a 10-minute run. The result overturned our own hypothesis.</p>
      ${figure("7.1", "What the pretraining is worth after labels (525 people)", bars({ rows: [
        { label: "none (random start)", values: 64.8 }, { label: "Temporal LeJEPA, MARS only", values: 69.5 },
        { label: "Single-frame LeJEPA, MARS only", values: 74.9, hi: true }, { label: "Temporal LeJEPA, MARS + web cut-outs v2", values: 74.3 }],
        max: 80, unit: "" }), "Validation mAP. Test agrees: 64.8 / 50.6 (66.8 / 61.3 re-ranked) for single-frame against 60.0 / 45.2 (61.0 / 54.4) for temporal.")}
      ${figure("7.2", "Before and after labels", table({ head: ["Pretraining (MARS only)", "No labels: val mAP", "No labels: test R1", "With labels: val mAP", "With labels: test R1 / mAP"], rows: [
        ["Single-frame LeJEPA", "27.7", "27.4", "<b>74.9</b>", "<b>64.8 / 50.6</b>"], ["Temporal LeJEPA", "<b>31.4</b>", "<b>33.9</b>", "69.5", "60.0 / 45.2"]] }),
        "Before labels, temporal looks better. After labels, single-frame wins.")}
      <h3>Is it a fair fight?</h3>
      <p>Yes. Both pretrainings ran 30 epochs with the same learning rate, regularisation, colour, background-swap and crop
        settings, the same number of steps, and the same <b>768 images per step</b> (128 pictures × 6 views, against 96 clips ×
        8 frames). The only difference is the task.</p>
      ${callout("key", "Single-frame LeJEPA shows the model 2 big and 4 small crops of one person and makes them all agree: a crop of just the legs must land near the whole person. That is almost exactly the re-ID problem (partial views, different framing, same identity). Temporal prediction spends its effort on how the pose changes, which matters less for telling people apart. Its features <i>look</i> better on their own, but adapt worse once labels arrive.")}
      ${callout("meant", "Pretraining without labels clearly helps (+10 validation points). On MARS, the simpler single-frame task is the better start, and web cut-outs lifted the temporal model to the same level. Asking the temporal model to also predict body parts (chapter 8) later took it past single-frame LeJEPA (75.35 vs 74.9), although single-frame LeJEPA never got the web cut-outs.")}` },

    // ------------------------------------------------------------------------------------------------ 8
    { id: 8, short: "Ten ideas, one winner", title: "Ten ideas, one winner", kicker: "Improving our Temporal LeJEPA, one change at a time", c: "var(--pink)",
      body: () => `
      <p>With four days left before submission we tested ten ideas for our own model. Each changed one thing on top of the
        cut-out v2 Temporal LeJEPA from chapter 6, which scored 74.3 validation mAP with both of two seeds. Repeating a run with
        another seed can move validation mAP by up to 1.7 points, so the rules were fixed before any result came in:</p>
      <div class="defs">
        <div><b>Two seeds</b><span>Every idea runs twice; pretraining ideas are judged by the label stage that follows them.</span></div>
        <div><b>Pass mark 74.8</b><span>The mean must beat the start by half a point, and neither seed may fall below 74.0.</span></div>
        <div><b>Close calls</b><span>A mean within 0.3 of the mark earns a third seed.</span></div>
        <div><b>Test never decides</b><span>Test scores are recorded, but only validation people choose.</span></div>
      </div>
      ${figure("8.1", "Every idea after the label stage (validation mAP, 525 people)", table({ head: ["Idea", "Seeds", "Mean", "Before labels", "Verdict"], rows: [
        ["Start: cut-outs v2<small class=\"tbl-sub\">chapter 6</small>", "74.3, 74.3", "74.30", "39.7", "—"],
        ["E1 Weight the frames<small class=\"tbl-sub\">attention picks sharp, unblocked frames</small>", "74.5, 75.2, 73.5", "74.40", "—", "no gain"],
        ["E2 Other-camera positives<small class=\"tbl-sub\">the triplet's positive comes from another camera</small>", "74.3, 74.8, 74.5", "74.53", "—", "no gain"],
        ["E3 Memory of look-alikes<small class=\"tbl-sub\">2,048 earlier fingerprints as extra negatives</small>", "73.7, 73.7", "73.70", "—", "no gain"],
        ["E4 Learn from V-JEPA<small class=\"tbl-sub\">copy ViT-B's view of who looks like whom</small>", "73.6, 74.3", "73.95", "—", "no gain"],
        ["E5 Agreement across time<small class=\"tbl-sub\">frames must agree with the clip's past</small>", "72.7, 72.8", "72.75", "42.7", "no gain"],
        ["E6 Hide the camera early<small class=\"tbl-sub\">camera loss during pretraining</small>", "74.4, 74.9, 74.2", "74.50", "40.9", "no gain"],
        ["<b>E7 Predict body parts</b><small class=\"tbl-sub\">also predict 4 body bands of the future frames</small>", "<b>75.5, 75.2</b>", "<b>75.35</b>", "36.7", "<b>passes</b>"],
        ["E8 Pseudo-identities<small class=\"tbl-sub\">groups of look-alike clips stand in for names</small>", "72.2, 73.1", "72.65", "55.1", "no gain"],
        ["E9 Bigger, sharper<small class=\"tbl-sub\">ViT-Small (22M) at 256×128</small>", "74.1, 73.8", "73.95", "40.1", "no gain"],
        ["E7 + E1 together<small class=\"tbl-sub\">the two early passes stacked</small>", "73.8, 74.5", "74.15", "—", "below E7"]], hi: [7] }),
        "“Before labels”: validation mAP of the pretrained model on its own. E10 is a test, not a change: see Fig 8.4.")}
      <h3>The winner: predict body parts</h3>
      <p>Temporal LeJEPA predicts one summary per future frame, and a summary can lose small details such as a bag strap or the
        colour of the shoes, which look the same on every camera. E7 also cuts every frame into 4 horizontal bands (head to feet)
        and makes the model predict each band of the future frames as well. Both seeds cleared the mark, and the test set, which
        never decides anything, agrees.</p>
      ${figure("8.2", "Test mAP of the two seeds", bars({ rows: [
        { label: "Start: cut-outs v2", values: [51.2, 49.4] }, { label: "E7: + body-part prediction", values: [54.3, 53.4], hi: true }],
        series: ["seed 0", "seed 1"], max: 60 }), "About 3.5 mAP points on test, on both seeds. E7 is the only idea where both seeds and the test set agree.")}
      ${callout("key", "E7 was the <i>worst</i> idea before labels (36.7) and the best after them. The label-free score only reads the frame's summary, which loses a little to the new task. The body bands force the rest of the model to describe each part of the person, and the label stage can pull that detail into the fingerprint.")}
      <h3>Better without labels, worse with them</h3>
      ${figure("8.3", "Before labels vs after labels (validation mAP)", table({ head: ["Pretraining", "Before labels", "After labels"], rows: [
        ["Start: cut-outs v2", "39.7", "74.30"], ["E5 Agreement across time", "42.7 ↑", "72.75 ↓"], ["E6 Hide the camera from the start", "40.9 ↑", "74.50 ="],
        ["E8 Pseudo-identities", "55.1 ↑", "72.65 ↓"], ["E9 ViT-Small, 256×128", "40.1 =", "73.95 ↓"], ["<b>E7 Predict body parts</b>", "36.7 ↓", "<b>75.35 ↑</b>"]], hi: [5] }),
        "The same pattern as chapter 7's single-frame rematch: the label-free score is a poor guide to how well a model will learn from labels.")}
      <div class="steps">
        <div><b>E5, agreement across time.</b> Every frame of a MARS clip comes from one camera with one background, so asking the frames to agree rewards the camera as much as the person (camera probe 58% against 48%).</div>
        <div><b>E6, the camera loss in pretraining.</b> It did hide the camera (its guesser ended at 18%, below the 23% of always guessing the busiest camera), but the label stage's own camera loss already does that job.</div>
        <div><b>E8, pseudo-identities.</b> Every 5 epochs, all 7,040 training clips are grouped by how alike they look (k-reciprocal distance and DBSCAN), and each group is treated as a person. With no names at all this lifted validation mAP from 39.7 to <b>55.1</b> and test Rank-1 from 29.6 to <b>46.0</b>, our best label-free result. But the groups were only about half pure, so they taught the model to merge people who look alike, which labels then have to undo.</div>
        <div><b>E9, a bigger model.</b> Four times the parameters and four times the pixels matched the small model before labels and fell slightly behind after. It learned the camera more strongly (probe 70%) and, with 525 people, peaked early. Its label stage kept the settings tuned for ViT-Tiny, so a retuned recipe might close the gap.</div>
      </div>
      <h3>Label-stage ideas, and a lucky draw</h3>
      <p>E1 (weighting frames by an attention score) passed on its first two seeds, 74.5 and 75.2, while scoring <i>below</i> the
        start on the test set. A third seed gave 73.5, and stacked on E7 it made things worse (74.15 against 75.35), so it was
        dropped. E2 and E3 changed which examples the triplet loss sees and gained nothing; E4, copying how fine-tuned V-JEPA ViT-B
        arranges people, made the small model more camera-blind (probe 52–53%) without making it better at telling people apart.</p>
      <h3>Does V-JEPA use motion? (E10)</h3>
      ${figure("8.4", "Fine-tuned V-JEPA ViT-L with the frames of each test clip reordered", table({ head: ["Frames", "Rank-1", "mAP"], rows: [
        ["In order", "<b>83.2</b>", "<b>75.0</b>"], ["Played backwards", "82.6", "74.8"], ["Shuffled in pairs", "82.7", "74.2"], ["Fully shuffled", "81.5", "72.8"]], hi: [0] }),
        "A full shuffle also breaks the two-frame blocks V-JEPA reads together, which explains part of its small loss.")}
      <p>Reversing or shuffling the frames costs at most 1.7 Rank-1 points. V-JEPA recognises people almost entirely by how they
        look, and that is where fine detail matters most.</p>
      <h3>The final model</h3>
      <p>With E7 the only winner, the final recipe is Temporal LeJEPA with web cut-outs and body-part prediction, then the unchanged
        label stage, retrained on all 625 people for 42 epochs (the average of the two seeds' best epochs).</p>
      ${figure("8.5", "Our final model vs the previous one (all 625 people, test)", table({ head: ["Model", "Plain", "Extras", "Extras + re-ranked", "Camera probe"], rows: [
        ["Temporal LeJEPA + cut-outs v2", "65.5 / 53.5", "66.0 / 53.8", "67.9 / 63.0", "47%"],
        ["<b>+ body-part prediction (final)</b>", "<b>67.8 / 55.7</b>", "<b>67.7 / 55.8</b>", "<b>69.4 / 64.5</b>", "50%"]], hi: [1] }),
        "Rank-1 / mAP. Counting only matches on other cameras, the final model reaches 73.8 / 60.7.")}
      ${callout("meant", "One idea in ten survived a fair test, and it was the one that asked the model to describe the person in more detail. More size, more camera hiding and better label-free scores did not carry over once labels arrived.")}` },

    // ------------------------------------------------------------------------------------------------ 9
    { id: 9, short: "What we learned", title: "What we take away", kicker: "Lessons, limits and next steps", c: "var(--yellow)",
      body: () => `
      ${figure("9.1", "The final scoreboard", table({ head: ["Model", "Parameters", "Rank-1", "mAP", "Re-ranked"], rows: [
        ["Raw pixels", "—", "8.6", "3.8", "—"], ["LeJEPA, no labels (baseline)", "5.5M", "27.4", "12.8", "—"], ["Temporal LeJEPA, no labels", "5.5M", "33.9", "17.3", "—"],
        ["Temporal LeJEPA + cut-outs + pseudo-identities, no labels", "5.5M", "46.0", "31.2", "45.5 / 36.0"],
        ["Frozen V-JEPA ViT-B + head", "87M", "54.0", "38.5", "59.0 / 51.7"],
        ["Temporal LeJEPA + web cut-outs + labels", "5.5M", "66.0", "53.8", "67.9 / 63.0"],
        ["<b>+ body-part prediction (our final model)</b>", "5.5M", "<b>67.7</b>", "<b>55.8</b>", "<b>69.4 / 64.5</b>"],
        ["V-JEPA ViT-B fine-tuned", "87M", "81.6", "71.9", "83.9 / 81.9"],
        ["Ensemble of 3 V-JEPA ViT-B models", "3 × 87M", "82.0", "73.1", "83.8 / 82.7"],
        ["<b>V-JEPA ViT-L fine-tuned (best)</b>", "300M", "<b>83.2</b>", "<b>76.0</b>", "<b>84.5 / 83.8</b>"]], hi: [6, 9] }),
        "Test-time extras included where the models support them.")}
      <h3>Lessons</h3>
      <ol class="lessons">
        <li><b>Learning without labels keeps whatever is easy to predict, and the camera is easy to predict.</b> We saw it with LeJEPA, Temporal LeJEPA, frozen V-JEPA (97% camera, 4% person), and every label-free goal we put on top.</li>
        <li><b>A better label-free score does not mean a better start.</b> Single-frame vs temporal, agreement across time, pseudo-identities and the bigger model all looked better (or no worse) before labels and lost after them; body-part prediction looked worse and won.</li>
        <li><b>Detail came from the task, not from size.</b> Asking for each body part helped; four times the parameters and pixels did not.</li>
        <li><b>Pretraining is still an excellent foundation.</b> With identical label training, our final pretraining beats a random start by about 11 points (69.4 vs 58.6 Rank-1); V-JEPA's huge pretraining is worth about 15 more.</li>
        <li><b>A falling loss doesn't mean the real task improves.</b> Measure the real task, and use diagnostics like the camera probe.</li>
        <li><b>How you read a model matters.</b> The same frozen V-JEPA scored 4.3% or 27.3% depending only on where we looked.</li>
        <li><b>Letting features adapt beats a bigger model, until both adapt.</b> Fine-tuning 4 layers of ViT-B beat frozen ViT-L (3× larger) by 11 points; with the full recipe on both, ViT-L wins by 4 mAP.</li>
        <li><b>More data helps only if it's the right data.</b> 100 more MARS people helped; iLIDS-VID and LUPerson did not.</li>
        <li><b>One run is not a result.</b> Attention pooling passed on two seeds and failed on three. Rules fixed in advance (seeds, a pass mark, a third seed for close calls) kept a lucky draw out of the final model.</li>
        <li><b>Test your own hypothesis fairly.</b> The single-frame rematch overturned our "temporal is better" story, and that's a result too.</li>
      </ol>
      <h3>Limits</h3>
      <div class="steps">
        <div><b>Seeds.</b> The improvement study used 2–3 seeds per idea, but the V-JEPA runs and both final models were trained once. Repeats moved validation mAP by up to 1.7 points; big steps are far above that, 1-point steps are not.</div>
        <div><b>One main dataset.</b> A cross-dataset test would show how well it travels.</div>
        <div><b>Camera reduced, not removed.</b> The best camera probes are 44–50%, still well above the 23% of always guessing the busiest camera.</div>
        <div><b>Little use of motion.</b> Our ViT-Tiny averages frames, and fine-tuned V-JEPA barely notices shuffled frames. Neither has been pushed to use the way people walk.</div>
      </div>
      <h3>Next steps</h3>
      <div class="steps">
        <div><b>Build on body parts.</b> More or finer body regions, and fingerprints that include the part features as well as the summary.</div>
        <div><b>Pseudo-identities alongside labels.</b> Group unlabelled footage into pseudo-people and train on them together with the labelled people, so they add people instead of replacing names.</div>
        <div><b>A recipe for the bigger model.</b> Give ViT-Small its own learning rate, schedule and regularisation, and more training people.</div>
        <div><b>A second dataset.</b> Check that the conclusions hold beyond MARS.</div>
      </div>
      <div class="end-links">
        <button class="btn btn-yellow btn-sm" type="button" data-paper>${'<svg class="ic"><use href="#i-file"/></svg>'}Read the paper (PDF)</button>
        <a class="btn btn-sm" href="${window.CONTENT.links.repo}" target="_blank" rel="noopener">${'<svg class="ic"><use href="#i-github"/></svg>'}All the code on GitHub</a>
      </div>` },
  ];

  // ---------------------------------------------------------------- overview
  function overview() {
    return `
    <div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--blue)"></span>THE REPORT · 9 SHORT CHAPTERS</span>
      <h1>The whole <mark data-tag="CASE FILE · 2026">story.</mark></h1>
      <p>What we tried, in the order we tried it, failures included. They explain the final design. Every number is on the
        MARS test set; every choice was made on separate validation people.</p>
    </div>
    ${window.PaperCard ? window.PaperCard("report") : ""}
    <div class="rep-stats">
      <div class="card"><span class="label">Best overall</span><b>84.5</b><small>Rank-1 (83.8 mAP), V-JEPA ViT-L fine-tuned + re-ranking</small></div>
      <div class="card"><span class="label">Ours</span><b>69.4</b><small>Rank-1 (64.5 mAP), Temporal LeJEPA + cut-outs + body parts + re-ranking</small></div>
      <div class="card"><span class="label">Without any labels</span><b>46.0</b><small>best Rank-1, from pseudo-identities</small></div>
      <div class="card"><span class="label">Ten ideas</span><b>1</b><small>passed a fair test: predicting body parts</small></div>
    </div>
    <div class="tldr card"><span class="callout-k">IN ONE PARAGRAPH</span>
      <p>We built our own label-free video world model, <b>Temporal LeJEPA</b>, which beat plain LeJEPA but, like every label-free
        idea we tried, kept learning the <i>camera</i> instead of the person. Meta's much bigger <b>V-JEPA 2.1</b> had the same problem
        until we used the person labels. Then, step by step and always checked on validation people, we took ViT-B from 54% to
        <b>83.9%</b> Rank-1, and the same recipe on the bigger ViT-L reached <b>84.5%</b> (83.8% mAP). Our own model, given the same
        labels, the same tricks and person cut-outs from web video, reached <b>67.9%</b>. A rematch showed that plain single-frame
        LeJEPA was an even better starting point on MARS. Finally we tested ten ideas for our model under fixed rules; one passed,
        predicting body parts as well as whole frames, and it lifted our final model to <b>69.4%</b> Rank-1 (64.5% mAP).</p>
    </div>
    ${figure("0.1", "The journey (Rank-1 on MARS test)", bars({ rows: [
      { label: "Raw pixels", values: 8.6, dim: true }, { label: "LeJEPA, no labels", values: 27.4 }, { label: "Temporal LeJEPA (ours), no labels", values: 33.9 },
      { label: "+ guessed same-person pairs", values: 36.1 }, { label: "+ cut-outs, pseudo-identities, no labels", values: 46.0 },
      { label: "Frozen V-JEPA ViT-B + labelled head", values: 54.0 },
      { label: "Frozen V-JEPA ViT-L + labelled head", values: 57.1 }, { label: "Temporal LeJEPA + labels, all improvements", values: 62.3 },
      { label: "… + web cut-outs v2, re-ranked", values: 67.9 }, { label: "… + body-part prediction, re-ranked (ours, final)", values: 69.4, hi: true },
      { label: "V-JEPA ViT-B, 4 layers fine-tuned", values: 68.3 },
      { label: "… 8 layers + erasing", values: 76.8 }, { label: "… + camera loss, all 625 people, extras", values: 80.5 },
      { label: "… + 32 people per step", values: 81.6 }, { label: "… + re-ranking", values: 83.9 },
      { label: "Same recipe on V-JEPA ViT-L, re-ranked (best)", values: 84.5, hi: true }], max: 100, unit: "%" }))}
    <div class="label" style="margin:28px 0 12px">Chapters</div>
    <div class="chap-grid">${CHAPTERS.map((c) => `<a class="card chap" href="#/report/${c.id}" style="--c:${c.c}">
      <span class="chap-n">${String(c.id).padStart(2, "0")}</span><div><div class="label">${c.short}</div><div class="chap-t">${c.title}</div></div>
      <svg class="ic"><use href="#i-arrow"/></svg></a>`).join("")}</div>`;
  }

  function chapter(n) {
    const c = CHAPTERS.find((x) => x.id === n);
    if (!c) return overview();
    const prev = CHAPTERS.find((x) => x.id === n - 1), next = CHAPTERS.find((x) => x.id === n + 1);
    return `
    <article class="chapter" style="--c:${c.c}">
      <a class="back" href="#/report">← Report</a>
      <div class="page-head">
        <span class="eyebrow"><span class="dot" style="--c:${c.c}"></span>CHAPTER ${String(n).padStart(2, "0")} · ${c.kicker.toUpperCase()}</span>
        <h1>${c.title}</h1>
      </div>
      <div class="prose">${c.body()}</div>
      <nav class="chap-nav">
        ${prev ? `<a class="card" href="#/report/${prev.id}"><span class="label">← Previous</span><b>${prev.title}</b></a>` : "<span></span>"}
        ${next ? `<a class="card" href="#/report/${next.id}"><span class="label">Next →</span><b>${next.title}</b></a>` : `<a class="card" href="#/lab"><span class="label">Try it →</span><b>Open the Ablation Lab</b></a>`}
      </nav>
    </article>`;
  }

  return {
    chapters: CHAPTERS.map((c) => ({ id: c.id, short: c.short })),
    render: (sub) => (sub ? chapter(+sub) : overview()),
    mount: async () => { const v = document.getElementById("view"); if (window.bindPaper) window.bindPaper(v); return window.Charts.mount(v); },
  };
})();
