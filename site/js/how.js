/* How it works: the whole pipeline in plain words. */
window.HowPage = (() => {
  const icon = (id) => `<svg class="ic"><use href="#i-${id}"/></svg>`;
  const frames = (n, cls = "") => `<span class="frames ${cls}">${[...Array(n)].map((_, i) => `<i style="--i:${i}"></i>`).join("")}</span>`;

  function render() {
    return `
    <div class="page-head">
      <span class="eyebrow"><span class="dot" style="--c:var(--mint)"></span>HOW IT WORKS · IN PLAIN WORDS</span>
      <h1>Three steps to <mark data-tag="MATCH · RANK 1">find you.</mark></h1>
      <p>Person re-identification: one camera sees someone, and we look for the same person in footage from the other cameras.
        The model never knows names; it turns each person into a <b>fingerprint</b> (192 numbers) so that the same person gives similar numbers on every camera.</p>
    </div>

    <div class="how">
      <div class="card how-step" style="--c:var(--mint)">
        <span class="num">1</span>
        <div>
          <div class="label">Learn without names · pretraining</div>
          <h3>Watch people, guess what comes next.</h3>
          <div class="how-fig">${frames(4)}<span class="arrow">${icon("arrow")}</span><span class="box">ViT-Tiny</span>
            <span class="arrow">${icon("arrow")}</span><span class="box box-y">guess</span><span class="arrow">${icon("arrow")}</span>${frames(4, "ghost")}</div>
          <p><b>Temporal LeJEPA</b> (ours): the model sees 4 frames of a person walking and must predict the <i>fingerprints</i> of the next 4 frames,
            not the pixels. To do that it has to understand the person: their shape, clothes and how they move. A second rule, <b>SIGReg</b>,
            keeps the fingerprints spread out, so the model cannot cheat by giving everyone the same one. Our final version also predicts
            4 body bands (head to feet) of each future frame, which pushes it to describe each part of the person.</p>
          <p class="aside"><b>The single-frame version</b> (classic LeJEPA) instead shows 2 big and 4 small crops of one picture and makes all six agree.
            In the lab this turned out to be the better start on MARS (74.9 vs 69.5 validation mAP): matching partial views is very close to re-identification itself.</p>
        </div>
      </div>

      <div class="card how-step" style="--c:var(--yellow)">
        <span class="num">2</span>
        <div>
          <div class="label">Learn who is who · training with labels</div>
          <h3>625 people with names teach the final touch.</h3>
          <div class="loss-grid">
            <div><b>ID loss</b><span>Guess which of the training people this is. Learns what makes each person unique.</span></div>
            <div><b>Triplet loss</b><span>The same person must be closer than anyone else, by a safety margin. Learns to rank.</span></div>
            <div><b>Camera adversary</b><span>A small helper tries to guess the camera from the fingerprint; the model is rewarded for fooling it. Learns to ignore the camera.</span></div>
            <div><b>Random erasing</b><span>Random blocks of the picture are hidden while training. Learns not to rely on one spot.</span></div>
          </div>
        </div>
      </div>

      <div class="card how-step" style="--c:var(--blue)">
        <span class="num">3</span>
        <div>
          <div class="label">Search · test time</div>
          <h3>Compare fingerprints, sort, done.</h3>
          <div class="how-fig">${frames(4)}<span class="arrow">${icon("arrow")}</span><span class="box">fingerprint</span>
            <span class="arrow">${icon("arrow")}</span><span class="box box-y">compare with 9,330</span><span class="arrow">${icon("arrow")}</span><span class="box box-g">top 10</span></div>
          <p>Each tracklet's fingerprint is the average over its frames (more frames, steadier fingerprint; a mirrored copy can be added too).
            The gallery is sorted by how alike the fingerprints are. <b>Re-ranking</b> then double-checks the list: two people who appear in
            <i>each other's</i> top lists are probably the same person.</p>
        </div>
      </div>

      <div class="card how-step" style="--c:var(--pink)">
        <span class="num">★</span>
        <div>
          <div class="label">The big comparison · V-JEPA 2.1</div>
          <h3>Meta's video model, 55× bigger.</h3>
          <p>V-JEPA 2.1 ViT-L (300M parameters) was pretrained by Meta on millions of videos with the same idea: predict hidden parts of a video
            as fingerprints, not pixels. We trained its last 8 layers plus a small head with our step 2. It reaches <b>84.5 Rank-1 / 83.8 mAP</b>
            (the same recipe on the smaller ViT-B: 83.9 / 81.9);
            our 5.5M-parameter model reaches <b>${window.CONTENT.ours.reranked.join(" / ")}</b>, and it runs in this page.</p>
        </div>
      </div>

      <div class="card how-step" style="--c:var(--red)">
        <span class="num">%</span>
        <div>
          <div class="label">The two scores</div>
          <h3>Rank-1 and mAP.</h3>
          <div class="loss-grid two">
            <div><b>Rank-1</b><span>How often the very first result is the right person.</span></div>
            <div><b>mAP</b><span>Whether <i>all</i> the right tracklets are near the top, not only the first. Harder, and the fairer score.</span></div>
          </div>
        </div>
      </div>
    </div>`;
  }
  return { render };
})();
