/* Headline numbers shown on the home page (MARS test set, all 625 training people).
   Rank-1 / mAP in %. These are the final results recorded in our runs. */
window.CONTENT = {
  ours: {                     // Temporal LeJEPA (ViT-Tiny), web cut-outs v2 + body-part prediction, all 625 people
    plain: [67.8, 55.7],
    extras: [67.7, 55.8],     // 32 frames + mirrored
    reranked: [69.4, 64.5],   // + k-reciprocal re-ranking
  },
  previous: { plain: [65.5, 53.5], extras: [66.0, 53.8], reranked: [67.9, 63.0] },   // before body-part prediction
  vjepa: {                    // V-JEPA 2.1 ViT-L, last 8 layers + head, camera loss, 32 people per step
    plain: [83.2, 75.0],
    extras: [83.2, 76.0],     // 2 clips + mirrored
    reranked: [84.5, 83.8],
  },
  vjepaB: { plain: [80.9, 70.7], extras: [81.6, 71.9], reranked: [83.9, 81.9] },   // same recipe on ViT-B
  random: { reranked: [58.6, 52.6] },     // same ViT-Tiny and recipe, random start (no pretraining)
  marsOnly: { reranked: [64.0, 57.7] },   // temporal pretraining on MARS only
  labelFree: { temporal: [33.9, 17.3], pseudo: [46.0, 31.2] },
  // validation mAP (525 training people, 100 validation people): the ablation numbers
  val: { random: 64.8, temporalMars: 69.5, singleMars: 74.9, temporalWebV2: 74.3, parts: 75.35, lup: 73.4, lup34: 74.4 },
  test: { tracklets: 11310, queries: 1980, gallery: 9330, cameras: 6 },
  links: {
    repo: "https://github.com/mahimshahriarreza/jepa-reid",
    paper: "paper.pdf",       // site_data/paper.pdf, encrypted with the rest of the data
  },
};
