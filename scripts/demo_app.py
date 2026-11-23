"""
Interactive re-ID demo (opens in the browser). Three tabs:

  1. MARS search    pick a test person; see the top-10 matches from OTHER cameras, marked right/wrong
  2. Your videos    video A: who to look for (click the person); video(s) B: where to look
  3. Live camera    register the person in front of the camera; the model highlights them when they come back

Model: fine-tuned V-JEPA 2.1 ViT-B + head (outputs/runs/vjepa_ft4). People are found with a COCO-pretrained
person detector (torchvision Faster R-CNN), linked over frames into tracklets, and each tracklet becomes one
fingerprint -- exactly the input the model was trained and tested on.

One-time install (in the jepa-reid env):
    python -m pip install "gradio>=5,<6" opencv-python
Run from the project root (jepa-reid):
    python scripts/demo_app.py
"""

import argparse
import threading
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from jepa_reid.demo.mars_index import MarsIndex
from jepa_reid.demo.model import PersonDetector, ReIDModel
from jepa_reid.demo.tracking import IoUTracker, draw_box, strip

GREEN, GREY, RED, BLUE = (0, 160, 60), (130, 130, 130), (210, 50, 50), (40, 110, 210)
GPU = threading.Lock()                     # one model call at a time (the tabs can run at the same time)


def border(img, colour, w=6):
    return cv2.copyMakeBorder(img, w, w, w, w, cv2.BORDER_CONSTANT, value=colour)


# ------------------------------------------------------------------------------------------------
# video -> tracklets
# ------------------------------------------------------------------------------------------------
def video_tracks(path, det, max_seconds, label, progress, target_fps=8, min_hits=6):
    """Find and track people in a video file. Returns tracks with at least min_hits detections."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise gr.Error(f"Could not open the video {Path(path).name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    stride = max(1, int(round(fps / target_fps)))                 # ~8 frames per second are enough
    last = int(min(total if total > 0 else 10 ** 9, fps * max_seconds))
    tracker = IoUTracker(iou_thr=0.3, max_age=6)
    batch, state = [], {"step": 0}

    def flush():
        with GPU:
            all_boxes = det.detect(batch)
        for frame, boxes in zip(batch, all_boxes):
            tracker.update(boxes, frame, state["step"])
            state["step"] += 1
        batch.clear()

    i = 0
    while i < last:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            batch.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if len(batch) == 4:
                flush()
                if total:
                    progress(min(1.0, i / last), desc=f"Finding people in {label}")
        i += 1
    if batch:
        flush()
    cap.release()
    return [t for t in tracker.tracks if t.hits >= min_hits]


def add_fingerprints(tracks, model):
    if tracks:
        with GPU:
            fps = model.fingerprints([t.crop_array() for t in tracks])
        for t, f in zip(tracks, fps):
            t.fingerprint = f
    return tracks


# ------------------------------------------------------------------------------------------------
# live camera
# ------------------------------------------------------------------------------------------------
class LiveSession:
    """Detect + track people frame by frame; refresh each track's fingerprint every few detections."""

    def __init__(self, model, det):
        self.model, self.det, self.lock = model, det, threading.Lock()
        self.target, self.target_name, self.target_img = None, None, None
        self.reset_tracks()

    def reset_tracks(self):
        self.tracker = IoUTracker(iou_thr=0.3, max_age=10, max_crops=32, keep_frames=False)
        self.step = 0

    def frame(self, frame, thr):
        with self.lock:
            with GPU:
                boxes = self.det.detect([frame], max_side=640)[0]
            tracks = self.tracker.update(boxes, frame, self.step)
            self.step += 1
            due = [t for t in tracks if len(t.crops) >= 8 and (t.fingerprint is None or t.hits - t.crops_at_fp >= 4)]
            if due:
                with GPU:
                    fps = self.model.fingerprints([t.crop_array() for t in due])
                for t, f in zip(due, fps):
                    t.fingerprint, t.crops_at_fp = f, t.hits
            out = np.ascontiguousarray(frame.copy())
            for t in tracks:
                if t.fingerprint is None:
                    draw_box(out, t.box, "looking...", GREY, 2)
                elif self.target is None:
                    draw_box(out, t.box, f"person {t.id}", BLUE, 2)
                else:
                    s = float(t.fingerprint @ self.target)
                    if s >= thr:
                        draw_box(out, t.box, f"{self.target_name}  {s:.2f}", GREEN, 4)
                    else:
                        draw_box(out, t.box, f"someone else  {s:.2f}", GREY, 2)
            return out

    def register_biggest(self, name):
        with self.lock:
            ready = [t for t in self.tracker.active(self.step - 1) if t.fingerprint is not None]
            if not ready:
                return False
            t = max(ready, key=lambda t: (t.box[2] - t.box[0]) * (t.box[3] - t.box[1]))
            self.set_target(t.fingerprint, name, strip(t.crops))
            return True

    def set_target(self, fp, name, img):
        self.target, self.target_name, self.target_img = fp.copy(), (name or "target").strip(), img


# ------------------------------------------------------------------------------------------------
# UI
# ------------------------------------------------------------------------------------------------
def build_ui(model, det, index, args):
    live = LiveSession(model, det)
    default_thr = index.threshold if index is not None else 0.5
    thr_help = (f"Calibrated on MARS test: {index.calib}." if index is not None else "")

    with gr.Blocks(title="JEPA re-ID demo") as demo:
        gr.Markdown("# Person re-identification demo\n"
                    "Fine-tuned **V-JEPA 2.1 ViT-B** (MARS test: 68.3% Rank-1, 71.8% with re-ranking). "
                    "Every person is turned into one fingerprint from a short clip of them; the same person "
                    "should get a similar fingerprint on a different camera.")

        # ---------------- tab 1: MARS -----------------
        with gr.Tab("1 · MARS search"):
            if index is None:
                gr.Markdown("MARS search is off (no test fingerprints found). Run with `--no-mars` removed after "
                            "`train_vjepa_finetune.py` has saved `test_fingerprints.npy`.")
            else:
                gr.Markdown("Pick a person seen by one camera. The model searches **9,330 clips** for them. "
                            "Clips of the same person from the *same* camera are skipped, as in the official "
                            "test, so every match shown is from another camera. Green = right person, red = wrong.")
                with gr.Row():
                    qnum = gr.Slider(0, len(index.q) - 1, value=0, step=1, label="Query number")
                    mode = gr.Radio(["With re-ranking", "Plain search"], value="With re-ranking", label="Search")
                with gr.Row():
                    rand_btn = gr.Button("Random person")
                    miss_btn = gr.Button("Random mistake (Rank-1 wrong)")
                with gr.Row():
                    q_img = gr.Image(label="Query: who we are looking for", height=290)
                    q_info = gr.Markdown()
                results = gr.Gallery(label="Top 10 matches from other cameras", columns=5, height=640,
                                     object_fit="contain")
                overall = gr.Markdown()

                def show(a, m):
                    a = int(a)
                    key = "rerank" if m == "With re-ranking" else "plain"
                    qi = index.q[a]
                    top, st = index.search(a, key)
                    who = lambda p: "distractor (nobody)" if p <= 0 else f"person {p}"
                    items = []
                    for r, t in enumerate(top, 1):
                        fr = index.frames(t["index"])[8]
                        img = border(cv2.resize(fr, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
                                     GREEN if t["correct"] else RED)
                        items.append((img, f"#{r} {'right' if t['correct'] else 'wrong'} · {who(t['pid'])} · "
                                           f"cam {t['cam']} · similarity {t['sim']:.2f}"))
                    first = ", ".join(str(r) for r in st["ranks"]) or "none in the gallery"
                    info = (f"### {who(int(index.pid[qi]))}, camera {int(index.cam[qi])}\n"
                            f"- First result is **{'right' if top and top[0]['correct'] else 'wrong'}**\n"
                            f"- This person has **{st['n_true']}** clips on other cameras; they appear at "
                            f"positions: {first}\n- Average precision for this query: **{st['ap']:.0%}**")
                    ov = (f"Across all {len(index.q):,} queries in this mode: Rank-1 "
                          f"**{index.correct[key].mean():.1%}**.")
                    return strip(index.frames(qi), n=4), info, items, ov

                qnum.change(show, [qnum, mode], [q_img, q_info, results, overall])
                mode.change(show, [qnum, mode], [q_img, q_info, results, overall])
                rand_btn.click(lambda: int(np.random.randint(len(index.q))), None, qnum)
                miss_btn.click(lambda m: int(np.random.choice(np.flatnonzero(
                    ~index.correct["rerank" if m == "With re-ranking" else "plain"]))), mode, qnum)
                demo.load(show, [qnum, mode], [q_img, q_info, results, overall])

        # ---------------- tab 2: your videos -----------------
        with gr.Tab("2 · Your videos"):
            gr.Markdown("**Step 1.** Upload video A, a clip where the person you want is visible, and click *Find "
                        "people*. **Step 2.** Click that person in the list. **Step 3.** Upload one or more videos "
                        "B (ideally another camera or place) and click *Search*. Videos are read up to "
                        f"{args.max_seconds} s each, about 8 frames per second.")
            a_people, a_pick, b_found = gr.State([]), gr.State(None), gr.State([])
            with gr.Row():
                with gr.Column():
                    vid_a = gr.Video(label="Video A: who to look for", sources=["upload"])
                    find_btn = gr.Button("1 · Find people in video A", variant="primary")
                with gr.Column():
                    gal_a = gr.Gallery(label="People found in A (click the one to search for)", columns=4,
                                       height=330, object_fit="contain", allow_preview=False)
                    pick_md = gr.Markdown("No person picked yet.")
            with gr.Row():
                with gr.Column():
                    vids_b = gr.File(label="Video(s) B: where to look", file_count="multiple", file_types=["video"])
                    thr2 = gr.Slider(-0.2, 1.0, value=default_thr, step=0.01,
                                     label="Match threshold (similarity)", info=thr_help)
                    search_btn = gr.Button("2 · Search video(s) B", variant="primary")
                with gr.Column():
                    best_img = gr.Image(label="Best match, in its video")
                    best_md = gr.Markdown()
            gal_b = gr.Gallery(label="Everyone found in B, most similar first", columns=5, height=380,
                               object_fit="contain")

            def find_a(path, progress=gr.Progress()):
                if not path:
                    raise gr.Error("Upload video A first.")
                tracks = add_fingerprints(video_tracks(path, det, args.max_seconds, "video A", progress), model)
                if not tracks:
                    raise gr.Error("No person was found in video A (people need to be visible for about a second).")
                people = [dict(name=f"A{k + 1}", fp=t.fingerprint, img=strip(t.crops), n=t.hits)
                          for k, t in enumerate(tracks)]
                return ([(p["img"], f"{p['name']} · seen in {p['n']} frames") for p in people], people, None,
                        f"Found {len(people)} people. Click the one to search for.")

            def pick(people, evt: gr.SelectData):
                p = people[evt.index]
                return evt.index, f"Searching for **{p['name']}** ({p['n']} frames)."

            def search_b(files, people, k, thr, progress=gr.Progress()):
                if k is None or not people:
                    raise gr.Error("Find people in video A and click one first.")
                if not files:
                    raise gr.Error("Upload at least one video B.")
                target = people[k]
                found = []
                for f in files:
                    path = f if isinstance(f, str) else f.name
                    for t in add_fingerprints(video_tracks(path, det, args.max_seconds, Path(path).name, progress),
                                              model):
                        found.append((float(t.fingerprint @ target["fp"]), Path(path).name, t))
                if not found:
                    raise gr.Error("No person was found in the B video(s).")
                found.sort(key=lambda x: -x[0])
                items = [(border(strip(t.crops), GREEN if s >= thr else GREY),
                          f"{'MATCH' if s >= thr else 'no match'} · similarity {s:.2f} · {name}")
                         for s, name, t in found]
                s, name, t = found[0]
                frame = np.ascontiguousarray(t.best_frame.copy())
                draw_box(frame, t.best_box, f"{target['name']}? {s:.2f}", GREEN if s >= thr else RED, 4)
                n_match = sum(x[0] >= thr for x in found)
                md = (f"Searched {len(found)} people in {len(files)} video(s). **{n_match}** above the threshold "
                      f"({thr:.2f}). Best: similarity **{s:.2f}** in *{name}* "
                      f"({'match' if s >= thr else 'below threshold: probably not in these videos'}).")
                return frame, md, items

            find_btn.click(find_a, vid_a, [gal_a, a_people, a_pick, pick_md])
            gal_a.select(pick, a_people, [a_pick, pick_md])
            search_btn.click(search_b, [vids_b, a_people, a_pick, thr2], [best_img, best_md, gal_b])

        # ---------------- tab 3: live camera -----------------
        with gr.Tab("3 · Live camera"):
            gr.Markdown("1. Click the camera picture and allow the browser to use the camera (pick your iPhone camera "
                        "in the camera list if you use it as a webcam), then start it.\n"
                        "2. Stand in view for about 2 seconds until your box turns blue, type a name and click "
                        "**Register the person in view**.\n"
                        "3. Leave, change place or bring someone else in. Green = the model thinks it's the "
                        "registered person, grey = someone else. The number is the similarity.")
            with gr.Row():
                cam = gr.Image(label="Camera", sources=["webcam"], streaming=True, type="numpy")
                view = gr.Image(label="What the model sees", type="numpy")
            with gr.Row():
                name = gr.Textbox(value="target", label="Name for the registered person", scale=1)
                thr3 = gr.Slider(-0.2, 1.0, value=default_thr, step=0.01, label="Match threshold", info=thr_help,
                                 scale=2)
            with gr.Row():
                reg_btn = gr.Button("Register the person in view", variant="primary")
                use_btn = gr.Button("Use the person picked in tab 2")
                clr_btn = gr.Button("Clear")
            with gr.Row():
                t_img = gr.Image(label="Registered person", height=200)
                t_md = gr.Markdown("Nobody registered yet.")

            def step(frame, thr):
                return None if frame is None else live.frame(frame, thr)

            def register(n):
                if not live.register_biggest(n):
                    raise gr.Error("Nobody is ready yet: stay in view until your box turns blue.")
                return live.target_img, f"Registered **{live.target_name}**."

            def use_tab2(people, k, n):
                if k is None or not people:
                    raise gr.Error("Pick a person in tab 2 first.")
                p = people[k]
                live.set_target(p["fp"], n if n and n != "target" else p["name"], p["img"])
                return live.target_img, f"Registered **{live.target_name}** from video A."

            def clear():
                live.target = None
                live.reset_tracks()
                return None, "Nobody registered yet."

            cam.stream(step, [cam, thr3], view, stream_every=0.15, time_limit=3600, concurrency_limit=1)
            reg_btn.click(register, name, [t_img, t_md])
            use_btn.click(use_tab2, [a_people, a_pick, name], [t_img, t_md])
            clr_btn.click(clear, None, [t_img, t_md])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/runs/vjepa_ft4")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--no-mars", action="store_true", help="skip tab 1 (no MARS data needed)")
    p.add_argument("--max-seconds", type=int, default=120)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="also make a temporary public link")
    args = p.parse_args()

    print("Loading the re-ID model...")
    model = ReIDModel(args.run)
    print("Loading the person detector (downloads ~170 MB the first time)...")
    det = PersonDetector()
    index = None if args.no_mars else MarsIndex(args.root, args.run)
    demo = build_ui(model, det, index, args)
    demo.queue().launch(server_name="127.0.0.1", server_port=args.port, share=args.share, inbrowser=True)


if __name__ == "__main__":
    main()
