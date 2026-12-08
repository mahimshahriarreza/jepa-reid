"""
Export everything the website needs, computed once on this PC (GPU), so the site itself only looks things up.

The site is static (no server): the heavy work happens here, and the only "live" model use on the site is
ViT-Tiny running in the visitor's browser (blackout / heat map). What this writes to site_data/:

  meta.json              test set (person id, camera, query or gallery per tracklet), the runs with their
                         settings (read from each run's config.json, nothing typed by hand), the test-time
                         settings, and the numbers each run reported when it was trained (final.json, val mAP)
  metrics.json           Rank-1 / Rank-5 / mAP for every run x test-time setting, computed here on the full
                         MARS test set (1,980 queries vs 9,330 gallery tracklets)
  (V-JEPA runs: every vjepa_* run that saved test fingerprints; scores and search strips only)
  top10/<run>.bin        for every run x setting x query: the 10 closest gallery tracklets and the rank of the
                         first correct match (uint16)  -> the search strips on the site, instantly
  gallery/<run>.bin      gallery fingerprints (32 frames, unit length, int8) -> live blackout / heat map search
  models/<run>.onnx      the ViT-Tiny model (encoder + BNNeck) in browser format (needs: python -m pip install onnx)
  thumbs/<i>.jpg         one 64x128 picture per test tracklet
  queries/<i>.jpg        the 4 model-input frames (128x64 each, side by side) of every query tracklet

Test-time settings (each one a switch on the site):
  frames   1, 4 or all 32 stored frames per tracklet are averaged
  mirror   also add the fingerprint of the mirrored frames
  camnorm  subtract each camera's average fingerprint (the label-free trick)
  rerank   k-reciprocal re-ranking (k1=20, lam=0.1); only for label-trained runs (about a minute each)

Run from the project root (jepa-reid):
    python scripts/export_site_data.py --list      # show which runs are used and what they are (no GPU)
    python scripts/export_site_data.py             # everything (about 1.5-2 hours, mostly re-ranking)
It can be stopped and re-run: finished pieces (fingerprints, per-run results) are kept in site_data/_work.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

RUNS = Path("outputs/runs")

# Pretraining-only runs (no labels) and label runs used on the site. Everything about them is read from
# their config.json; this list only says which folders to use.
PRETRAIN_RUNS = ["mars_lejepa_tiny", "mars_temporal_tiny", "mars_temporal_tiny_web", "mars_temporal_tiny_web_v2",
                 "mars_temporal_tiny_lup_v2", "mars_temporal_tiny_lup_v2_f34", "mars_temporal_tiny_web_v2_parts"]
LABEL_PREFIX = "tiny_"                        # every tiny_* run with best_val.pt and config.json
VJEPA_FINALS = ["vjepa_L_ft8_hr_cam_p32_all", "vjepa_ft8_hr_cam_p32_all"]   # our best V-JEPA model (first that exists)
# V-JEPA runs: every vjepa_* run that saved its test fingerprints when it finished (no GPU needed here; V-JEPA is
# far too big for a browser, so its runs get scores and search strips but no live blackout / heat map).
CUTOUT_NAMES = {"vjepa_cutout_pretrain": "cut_v1", "vjepa_cutout_v2_shape": "cut_v2", "vjepa_tlejepa_adapt": "tlejepa"}

FRAMES = [1, 4, 32]


# ----------------------------------------------------------------------------------------------- runs
def read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def best_val(run_dir):
    """Best validation mAP (and its epoch) from log.csv, as the run itself chose."""
    p = run_dir / "log.csv"
    if not p.exists():
        return None
    best = None
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            v = row.get("val_mAP")
            if v not in (None, ""):
                v = float(v)
                if best is None or v > best[0]:
                    best = (v, int(float(row["epoch"])))
    return None if best is None else {"val_mAP": best[0], "epoch": best[1]}


def pretrain_info(name):
    """What a pretraining run was: objective and data."""
    cfg = read_json(RUNS / name / "config.json") or {}
    objective = "temporal" if "n_ctx" in cfg else "lejepa"
    if cfg.get("part_pred"):
        objective = "temporal_parts"                     # E7: also predicts body bands of the future frames
    web = cfg.get("web", "") or ""
    if not web:
        data = "mars"
    elif "web_mevid" in web:
        data = "mevid"
    elif "web_lup" in web:
        data = "lup"
    elif cfg.get("recipe", "v1") == "v2":
        data = "web_v2"
    else:
        data = "web_v1"
    return {"objective": objective, "data": data, "web_max_frac": cfg.get("web_max_frac")}


def discover_runs():
    runs = []
    for name in PRETRAIN_RUNS:
        d = RUNS / name
        if (d / "best_val.pt").exists():
            runs.append({"name": name, "kind": "pretrain", "labels": False, "ckpt": str(d / "best_val.pt"),
                         **pretrain_info(name), "train_all": False,
                         "reported": read_json(d / "final.json"), "val": best_val(d)})
    for d in sorted(RUNS.glob(LABEL_PREFIX + "*")):
        cfg = read_json(d / "config.json")
        if not cfg or "smoke" in d.name or not (d / "best_val.pt").exists():
            continue
        init = cfg.get("init", "none").replace("\\", "/")
        # left out of the site: the Dec 2026 improvement study except its winner (E7, body-part prediction). Those runs
        # change switches the lab does not have; their results are in the report (chapter 8) and docs/experiments.md
        if (cfg.get("pool", "mean") != "mean" or cfg.get("pos_other_cam") or cfg.get("neg_memory") or cfg.get("distill")
                or cfg.get("pseudo") or cfg.get("hr")):
            continue
        if init.lower() != "none":
            icfg = read_json(Path(init).parent / "config.json") or {}
            if (Path(init).parent.name.startswith("tiny_") or float(icfg.get("xframe_weight", 0) or 0) > 0
                    or float(icfg.get("cam_adv", 0) or 0) > 0 or icfg.get("model", "tiny") != "tiny"):
                continue
        if init.lower() == "none":
            pre = {"objective": "none", "data": "none", "web_max_frac": None, "init_run": None}
        else:
            init_run = Path(init).parent.name
            pre = {**pretrain_info(init_run), "init_run": init_run}
        # left out of the site: the MEVID side experiment, repeats with another seed, and the triplet fix
        if pre["data"] == "mevid" or int(cfg.get("seed", 0)) != 0 or (cfg.get("triplet_center") or "none") != "none":
            continue
        runs.append({"name": d.name, "kind": "label", "labels": True, "ckpt": str(d / "best_val.pt"), **pre,
                     "erase": float(cfg.get("erase_p", 0.0)) > 0, "cam_adv": float(cfg.get("cam_adv", 0.0)) > 0,
                     "P": int(cfg.get("P", 32)), "train_all": bool(cfg.get("train_all", False)),
                     "seed": int(cfg.get("seed", 0)),
                     "tc": (cfg.get("triplet_center") or "none") != "none",
                     "reported": read_json(d / "final.json"), "val": best_val(d)})
    return runs


def discover_vjepa():
    runs = []
    for d in sorted(RUNS.glob("vjepa_*")):
        cfg = read_json(d / "config.json")
        if not cfg or "smoke" in d.name or not (d / "test_fingerprints.npy").exists():
            continue
        init = cfg.get("init_encoder") or ""
        runs.append({"name": d.name, "kind": "vjepa", "labels": True,
                     "size": cfg.get("size", "base"),
                     "blocks": int(cfg["train_blocks"]) if "train_blocks" in cfg else 0,     # 0 = frozen + head
                     "hr": cfg.get("cache", "cache") == "cache_hr",
                     "cam_adv": float(cfg.get("cam_adv", 0.0)) > 0, "erase": float(cfg.get("erase_p", 0.0)) > 0,
                     "P": int(cfg.get("P", 8)), "train_all": bool(cfg.get("train_all", False)),
                     "pretrain": CUTOUT_NAMES.get(Path(init).parent.name, Path(init).parent.name) if init else "none",
                     "extra": cfg.get("extra_train") or "", "jepa_weight": float(cfg.get("jepa_weight", 0.0)),
                     "seed": int(cfg.get("seed", 0)),
                     "has_2clips": (d / "test_fingerprints_2clips_flip.npy").exists(),
                     "reported": read_json(d / "final.json"), "val": best_val(d)})
    return runs


def describe_run(r):
    if r["kind"] == "vjepa":
        tuned = "frozen + head" if r["blocks"] == 0 else f"last {r['blocks']} layers"
        bits = [f"ViT-{r['size'][0].upper()}", tuned, "256x128" if r["hr"] else "128x64", f"P{r['P']}",
                "camera loss" if r["cam_adv"] else "", f"from {r['pretrain']}" if r["pretrain"] != "none" else "",
                f"+{r['extra']}" if r["extra"] else "", f"jepa {r['jepa_weight']}" if r["jepa_weight"] else "",
                f"seed {r['seed']}" if r["seed"] else "", "625 people" if r["train_all"] else "525 people",
                "" if r["has_2clips"] else "(1 clip only)"]
        return "V-JEPA: " + ", ".join(b for b in bits if b)
    if r["kind"] == "pretrain":
        return f"{r['objective']:8s} pretraining on {r['data']:6s}, no labels"
    pre = "random start" if r["objective"] == "none" else f"{r['objective']} pretraining on {r['data']}"
    tricks = "+".join(t for t, on in (("erasing", r["erase"]), ("camera-adversary", r["cam_adv"])) if on) or "no tricks"
    more = (f", seed {r['seed']}" if r["seed"] else "") + (", triplet per-camera fix" if r["tc"] else "")
    return f"labels ({'625' if r['train_all'] else '525'} people, P{r['P']}, {tricks}{more}) from {pre}"


# ----------------------------------------------------------------------------------------------- scoring
def rank_all(dist, qp, gp, qc, gc, gidx, k=10):
    """Same rules as jepa_reid.eval.metrics.evaluate (same person + same camera skipped), plus, per query,
    the 10 closest gallery tracklets (as test-set tracklet numbers) and the rank of the first correct one."""
    nq = len(qp)
    top = np.zeros((nq, k), np.uint16)
    first = np.zeros(nq, np.uint16)                     # 0 = this person is not in the gallery
    cmcs, aps = [], []
    for i in range(nq):
        order = np.argsort(dist[i], kind="stable")
        keep = ~((gp[order] == qp[i]) & (gc[order] == qc[i]))
        order = order[keep]
        matches = gp[order] == qp[i]
        top[i] = gidx[order[:k]]
        if not matches.any():
            continue
        hit = int(np.flatnonzero(matches)[0])
        first[i] = min(hit + 1, 65535)
        cmc = np.zeros(20)
        cmc[hit:] = 1
        cmcs.append(cmc)
        hits = matches.cumsum()
        aps.append((hits[matches] / (np.flatnonzero(matches) + 1)).mean())
    cmc = np.mean(cmcs, axis=0)
    return {"rank1": float(cmc[0]), "rank5": float(cmc[4]), "mAP": float(np.mean(aps))}, top, first


def setting_key(f, m, c, r):
    return f"f{f}_m{int(m)}_c{int(c)}_r{int(r)}"


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="only show the runs and what they are")
    p.add_argument("--out", default="site_data")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--no-rerank", action="store_true", help="skip re-ranking (saves about an hour)")
    p.add_argument("--no-onnx", action="store_true")
    args = p.parse_args()

    runs = discover_runs()
    print(f"{len(runs)} runs:")
    for r in runs:
        rep = ""
        if r["val"]:
            rep = f"   val mAP {r['val']['val_mAP']:.1%} (epoch {r['val']['epoch']})"
        print(f"  {r['name']:34s} {describe_run(r)}{rep}")
    vruns = discover_vjepa()
    print(f"{len(vruns)} V-JEPA runs (saved fingerprints):")
    for r in vruns:
        rep = f"   val mAP {r['val']['val_mAP']:.1%}" if r["val"] else ""
        print(f"  {r['name']:34s} {describe_run(r)}{rep}")
    if args.list:
        return

    import cv2
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from jepa_reid.data.gpu_augment import normalise
    from jepa_reid.data.mars import load_cache
    from jepa_reid.eval.metrics import camera_normalise, cosine_distance
    from jepa_reid.eval.rerank import k_reciprocal_rerank
    from jepa_reid.models import vit_tiny

    out, work = Path(args.out), Path(args.out) / "_work"
    for sub in ("top10", "gallery", "models", "thumbs", "queries"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    t_all = time.time()

    test = load_cache(args.root, "test")
    hr = load_cache(args.root, "test", "cache_hr")
    if not np.array_equal(hr["pid"], test["pid"]):
        raise RuntimeError("full-resolution test cache is in a different order")
    pid, cam, isq = test["pid"].astype(np.int64), test["cam"].astype(np.int64), test["is_query"].astype(bool)
    N, T = len(pid), hr["frames_per_tracklet"]
    qidx, gidx = np.flatnonzero(isq), np.flatnonzero(~isq)
    print(f"\nMARS test: {N} tracklets ({len(qidx)} queries, {len(gidx)} gallery), {T} stored frames each")
    q_frames = [int((k + 0.5) * T / 4) for k in range(4)]            # the 4 frames shown/used on the site

    # ---- models
    class Net(nn.Module):
        def __init__(self, r):
            super().__init__()
            ck = torch.load(r["ckpt"], map_location="cpu", weights_only=False)
            self.encoder = vit_tiny()
            if r["kind"] == "label":
                self.encoder.load_state_dict(ck["encoder"])
                self.bnneck = nn.BatchNorm1d(self.encoder.dim)
                self.bnneck.load_state_dict(ck["bnneck"])
            else:
                self.encoder.load_state_dict({k[8:]: v for k, v in ck["model"].items() if k.startswith("encoder.")})
                self.bnneck = nn.Identity()

        def forward(self, x):                      # normalised frames [B, 3, 128, 64] -> fingerprint [B, D]
            return self.bnneck(self.encoder(x))

    # ---- pass 1: per-frame fingerprints of every run (+ mirrored), thumbnails, query pictures
    todo = [r for r in runs if not (work / f"{r['name']}.npy").exists()]
    if todo:
        print(f"\nPass 1: fingerprints for {len(todo)} runs (one read of the test set)...")
        nets = [Net(r).to(device).eval() for r in todo]
        feats = {r["name"]: np.zeros((N, T, 2, 192), np.float16) for r in todo}
        qpos = {int(t): k for k, t in enumerate(qidx)}
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, N, 64):
                j = min(N, i + 64)
                fr = torch.from_numpy(np.array(hr["frames"][i * T:j * T])).to(device)          # uint8 HR
                small = F.interpolate(fr.float() / 255, size=(128, 64), mode="area")          # model input size
                x = normalise(small)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for r, net in zip(todo, nets):
                        a = net(x).float()
                        b = net(torch.flip(x, dims=[-1])).float()
                        feats[r["name"]][i:j] = torch.stack([a, b], 1).view(j - i, T, 2, -1).cpu().numpy()
                # pictures (written once, any run)
                sm = (small * 255).round().byte().view(j - i, T, 3, 128, 64).permute(0, 1, 3, 4, 2).cpu().numpy()
                big = fr.view(j - i, T, 3, *fr.shape[-2:]).permute(0, 1, 3, 4, 2).cpu().numpy()
                for k in range(j - i):
                    t = i + k
                    th = out / "thumbs" / f"{t}.jpg"
                    if not th.exists():
                        img = cv2.resize(big[k, T // 2], (64, 128), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(th), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if t in qpos:
                        qp = out / "queries" / f"{qpos[t]}.jpg"
                        if not qp.exists():
                            strip = np.concatenate([sm[k, f] for f in q_frames], axis=1)      # 128 x 256
                            cv2.imwrite(str(qp), strip[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                if (i // 64) % 20 == 0:
                    print(f"  {j}/{N} tracklets ({time.time() - t0:.0f} s)", flush=True)
        for r in todo:
            np.save(work / f"{r['name']}.npy", feats[r["name"]])
        del feats, nets
        torch.cuda.empty_cache()

    # ---- pass 2: every test-time setting for every run
    metrics = read_json(out / "metrics.json") or {}
    settings = {}
    qp_, gp_, qc_, gc_ = pid[qidx], pid[gidx], cam[qidx], cam[gidx]
    for r in runs:
        name = r["name"]
        keys = [setting_key(f, m, c, rr) for f in FRAMES for m in (0, 1) for c in (0, 1)
                for rr in ((0, 1) if (r["labels"] and not c and not args.no_rerank) else (0,))]
        settings[name] = keys
        if name in metrics and set(metrics[name]) == set(keys) and (out / "top10" / f"{name}.bin").exists():
            print(f"{name}: already done")
            continue
        print(f"\n{name}: {len(keys)} settings", flush=True)
        pf = np.load(work / f"{name}.npy").astype(np.float32)                 # [N, T, 2, D]
        tops, res = [], {}
        for key in keys:
            t0 = time.time()
            f, m, c, rr = (int(s[1:]) for s in key.split("_"))
            sel = [int((k + 0.5) * T / f) for k in range(f)]
            x = pf[:, sel, 0].mean(1) + (pf[:, sel, 1].mean(1) if m else 0)
            if c:
                x = camera_normalise(x, cam)
            if rr:
                d = k_reciprocal_rerank(x, qidx, gidx, k1=20, k2=6, lam=0.1)
            else:
                d = cosine_distance(x[qidx], x[gidx])
            res[key], top, first = rank_all(d, qp_, gp_, qc_, gc_, gidx)
            tops.append(np.concatenate([top, first[:, None]], 1))
            print(f"  {key}: Rank-1 {res[key]['rank1']:.1%}  mAP {res[key]['mAP']:.1%}  ({time.time() - t0:.0f} s)",
                  flush=True)
            if key == "f32_m0_c0_r0":                                         # gallery for the live tools
                g = x[gidx] / (np.linalg.norm(x[gidx], axis=1, keepdims=True) + 1e-12)
                np.save(work / f"{name}_gal.npy", g.astype(np.float32))
                (np.clip(np.round(g * 127), -127, 127).astype(np.int8)).tofile(out / "gallery" / f"{name}.bin")
        np.stack(tops).astype(np.uint16).tofile(out / "top10" / f"{name}.bin")       # [S, Q, 11]
        metrics[name] = res
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))

    # ---- V-JEPA runs: their own saved test fingerprints (1 clip; 2 clips + mirrored where saved)
    for r in vruns:
        name = r["name"]
        files = {"c1": RUNS / name / "test_fingerprints.npy"}
        if r["has_2clips"]:
            files["c2m"] = RUNS / name / "test_fingerprints_2clips_flip.npy"
        keys = [f"{c}_r{rr}" for c in files for rr in ((0,) if args.no_rerank else (0, 1))]
        settings[name] = keys
        if name in metrics and set(metrics[name]) == set(keys) and (out / "top10" / f"{name}.bin").exists():
            print(f"{name}: already done")
            continue
        loaded = {c: np.load(f).astype(np.float32) for c, f in files.items()}
        if any(len(v) != N for v in loaded.values()):
            print(f"\n{name}: fingerprints do not match the {N} test tracklets -- skipped")
            settings.pop(name)
            continue
        print(f"\n{name}: {len(keys)} settings", flush=True)
        tops, res = [], {}
        for key in keys:
            t0 = time.time()
            c, rr = key.split("_")
            fv = loaded[c]
            d = (k_reciprocal_rerank(fv, qidx, gidx, k1=20, k2=6, lam=0.1) if rr == "r1"
                 else cosine_distance(fv[qidx], fv[gidx]))
            res[key], top, first = rank_all(d, qp_, gp_, qc_, gc_, gidx)
            tops.append(np.concatenate([top, first[:, None]], 1))
            print(f"  {key}: Rank-1 {res[key]['rank1']:.1%}  mAP {res[key]['mAP']:.1%}  ({time.time() - t0:.0f} s)",
                  flush=True)
        np.stack(tops).astype(np.uint16).tofile(out / "top10" / f"{name}.bin")
        metrics[name] = res
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))

    # ---- browser models
    onnx_ok = []
    if not args.no_onnx:
        try:
            import onnx  # noqa: F401
            for r in runs:
                path = out / "models" / f"{r['name']}.onnx"
                if not path.exists():
                    net = Net(r).eval()
                    kw = dict(input_names=["frames"], output_names=["fingerprint"], opset_version=17,
                              dynamic_axes={"frames": {0: "n"}, "fingerprint": {0: "n"}})
                    try:
                        torch.onnx.export(net, torch.zeros(4, 3, 128, 64), str(path), dynamo=False, **kw)
                    except TypeError:                                          # older torch: no dynamo argument
                        torch.onnx.export(net, torch.zeros(4, 3, 128, 64), str(path), **kw)
                onnx_ok.append(r["name"])
            print(f"\nBrowser models: {len(onnx_ok)} written to {out / 'models'}")
        except ImportError:
            print("\nBrowser models skipped: run  python -m pip install onnx  and re-run this script "
                  "(everything else is kept).")

    # ---- check one browser model against PyTorch (if onnxruntime is installed)
    try:
        import onnxruntime as ort
        r = next(r for r in runs if r["name"] in onnx_ok)
        x = torch.randn(3, 3, 128, 64)
        ref = Net(r).eval()(x).detach().numpy()
        got = ort.InferenceSession(str(out / "models" / f"{r['name']}.onnx")).run(None, {"frames": x.numpy()})[0]
        print(f"Browser-model check ({r['name']}): largest difference {np.abs(ref - got).max():.2e}")
    except Exception:
        pass

    # ---- meta
    meta = {
        "n_tracklets": int(N), "frames_per_tracklet": int(T), "query_frames": q_frames,
        "pid": pid.tolist(), "cam": cam.tolist(), "query": qidx.tolist(), "gallery": gidx.tolist(),
        "frames_options": FRAMES, "settings": settings, "onnx": onnx_ok,
        "runs": [{k: v for k, v in r.items() if k != "ckpt"} for r in runs],
        "vjepa_runs": [r for r in vruns if r["name"] in settings], "vjepa_best": next((n for n in VJEPA_FINALS if n in settings), None),
        "final_runs": {n: read_json(RUNS / n / "final.json") for n in
                       ("tiny_sup_e7_parts_all", "tiny_sup_web_v2_p32_all", "vjepa_ft8_hr_cam_p32_all",
                        "vjepa_L_ft8_hr_cam_p32_all")},
    }
    (out / "meta.json").write_text(json.dumps(meta))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and "_work" not in f.parts)
    print(f"\nDone in {(time.time() - t_all) / 60:.0f} min. Site data: {size / 1e6:.0f} MB in {out} "
          f"(site_data/_work holds the full fingerprints; it is not part of the site).")


if __name__ == "__main__":
    main()
