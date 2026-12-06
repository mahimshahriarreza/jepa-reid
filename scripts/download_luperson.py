"""
Download a small, varied slice of the LUPerson video list, as raw material for more person cut-outs.

LUPerson (Fu et al., CVPR 2021) is not shipped as images: the authors give a list of YouTube keys
(vname.txt, one "country+city+youtubeID" per line, about 46K street-walking videos) and you download
the videos yourself. We only need a slice, and we only need a few minutes of each video, so:

  * Videos are picked round-robin over cities (one video per city first, then a second per city, ...),
    so the slice covers as many places, people and clothing styles as possible.
  * Each video (5-40 minutes long) is downloaded whole, and 3 one-minute pieces are cut out of it, spread
    over the video (around 1/4, 1/2 and 3/4 of the way through). These "walking" videos also show
    restaurants, buildings and close-ups; spreading the pieces means one such stretch can't take a whole
    video's share. Shots with no usable full-body person simply give no tracklets in the cut-out step.
    The full video is deleted after cutting.
  * Video only (no audio), at most 720p and at most 30 fps. Our cut-out builder samples every 2nd
    frame, so 30 fps becomes 15 fps, close to MARS (25 fps every 2nd frame = 12.5 fps).
  * H.264 (avc1) is preferred because OpenCV on Windows always decodes it.
  * Many old YouTube videos are gone. Those are logged as failed and skipped on the next run, and
    the script keeps going until it has --n good videos.
  * Every downloaded file is opened with OpenCV once; unreadable files are deleted and marked failed.

The log (<out>/download_log.csv) makes the script safe to stop and restart: finished and failed
videos are never tried again.

Needs: yt-dlp with its YouTube helper (pip install -U "yt-dlp[default]"), the Deno JavaScript runtime
(YouTube now needs it), and ffmpeg (for downloading a section only).

Run from the project root (jepa-reid):
    python scripts/download_luperson.py --list data/web/luperson_vnames.txt --dry-run   # show the pick
    python scripts/download_luperson.py --list data/web/luperson_vnames.txt --n 3       # quick test
    python scripts/download_luperson.py --list data/web/luperson_vnames.txt --n 100     # the real slice
"""

import argparse
import csv
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

# Reasons that mean "this video will never work" (safe to skip on every later run).
PERMANENT = ("unavailable", "unreadable", "private", "removed", "terminated", "too short", "not available",
             "sign in to confirm your age", "members", "copyright", "no file", "live event", "premieres")

FORMAT = ("bv*[height<=720][height>=480][fps<=30][vcodec^=avc1]"
          "/bv*[height<=720][height>=480][fps<=30]"
          "/bv*[height<=720][fps<=30]"
          "/bv*[height<=720]")


def read_list(path):
    """Lines 'country+city+id' -> list of (country, city, id). Tolerates a trailing .mp4."""
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith(".mp4"):
            line = line[:-4]
        parts = line.split("+")
        if len(parts) < 3:
            continue
        country, city, vid = "+".join(parts[:-2]), parts[-2], parts[-1]
        out.append((country, city, vid))
    return out


def round_robin(entries, seed):
    """Shuffle within each city, then take one per city per round, cities in shuffled order."""
    rng = random.Random(seed)
    by_city = defaultdict(list)
    for e in entries:
        by_city[(e[0], e[1])].append(e)
    cities = list(by_city)
    rng.shuffle(cities)
    for c in cities:
        rng.shuffle(by_city[c])
    order, r = [], 0
    while True:
        added = False
        for c in cities:
            if r < len(by_city[c]):
                order.append(by_city[c][r])
                added = True
        if not added:
            return order
        r += 1


def read_log(log_path):
    done, failed = set(), set()
    if log_path.exists():
        with open(log_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                (done if row["status"] == "ok" else failed).add(row["id"])
    return done, failed


def readable(path):
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    return ok and frame is not None, n, fps, (frame.shape[:2] if ok else None)


def find_ffmpeg():
    """A working ffmpeg: the one on PATH if it actually runs, else the self-contained copy from the
    imageio-ffmpeg package (python -m pip install imageio-ffmpeg). Some conda ffmpeg builds on Windows
    exist but crash silently because of a missing DLL, so we test by running it."""
    cands = []
    if shutil.which("ffmpeg"):
        cands.append(shutil.which("ffmpeg"))
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for exe in cands:
        try:
            r = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and "ffmpeg version" in r.stdout:
                return exe
        except Exception:
            pass
    return None


def window_starts(length, n, dur):
    """n windows of dur seconds, centred at 1/(n+1), 2/(n+1), ... of the video: spread over the whole video,
    away from the intro and the ending, so one indoor or close-up stretch can't fill a whole video's share."""
    return [max(0.0, length * (k + 1) / (n + 1) - dur / 2) for k in range(n)]


def cut_locally(full, out_dir, stem, args):
    """Copy --windows pieces of --dur seconds out of a downloaded full video, without re-encoding."""
    cap = cv2.VideoCapture(str(full))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    length = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    cap.release()
    outs = []
    for k, st in enumerate(window_starts(length, args.windows, args.dur)):
        out_path = out_dir / f"{stem}_w{k}.mp4"
        cmd = [args.ffmpeg, "-y", "-loglevel", "error", "-ss", f"{st:.1f}", "-i", str(full),
               "-t", str(args.dur), "-c", "copy", "-an", str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and out_path.exists():
            outs.append(out_path)
    return outs


def download_one(vid, stem, out_dir, args):
    url = f"https://www.youtube.com/watch?v={vid}"
    lo, hi = args.min_minutes * 60, args.max_minutes * 60
    if args.mode == "section":
        # ffmpeg streams only the section from YouTube (small download, but YouTube often throttles it)
        target = out_dir / f"{stem}.%(ext)s"
        how = ["--download-sections", f"*{args.start}-{args.start + args.dur}",
               "--match-filter", f"duration >= {args.start + args.dur}"]
    else:
        # yt-dlp's own fast downloader gets the whole (video-only) file into _full/, then we cut locally
        target = out_dir / "_full" / f"{stem}.%(ext)s"
        how = ["--match-filter", f"duration >= {lo} & duration <= {hi}", "--http-chunk-size", "10M"]
    cmd = [sys.executable, "-m", "yt_dlp", url,
           "-f", FORMAT, *how,
           "-o", str(target),
           "--ffmpeg-location", args.ffmpeg,
           "--no-playlist", "--no-part", "--retries", "3", "--socket-timeout", "30",
           "--no-warnings", "--no-progress"]
    if args.cookies_browser:
        cmd += ["--cookies-from-browser", args.cookies_browser]
    if args.cookies_file:
        cmd += ["--cookies", args.cookies_file]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="ignore")
        try:
            so, se = proc.communicate(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            # kill yt-dlp AND the ffmpeg it started (on Windows killing the parent alone leaves ffmpeg running)
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.kill()
            proc.communicate()
            raise
        out = (so or "") + "\n" + (se or "")
        if "does not pass filter" in out:
            msg = f"too short or too long (need {lo // 60}-{hi // 60} minutes)"
        else:
            errs = [l for l in out.splitlines() if l.startswith("ERROR")]
            msg = errs[-1][:200] if errs else ""
    except subprocess.TimeoutExpired:
        for d in (out_dir, out_dir / "_full"):        # half-written file: throw away
            for f in d.glob(f"{stem}*"):
                f.unlink(missing_ok=True)
        return [], "timeout"
    if args.mode == "full":
        fulls = list((out_dir / "_full").glob(f"{stem}.*"))
        if fulls:
            ok = cut_locally(fulls[0], out_dir, stem, args)
            for f in fulls:
                f.unlink(missing_ok=True)                # the full video is not kept
            if not ok:
                msg = "unreadable: local cut failed"
    files = sorted(f for f in out_dir.glob(f"{stem}*") if f.suffix.lower() in {".mp4", ".webm", ".mkv"})
    return files, msg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True, help="LUPerson vname.txt (country+city+youtubeID per line)")
    p.add_argument("--out", default="data/web/luperson")
    p.add_argument("--n", type=int, default=100, help="stop after this many good videos")
    p.add_argument("--windows", type=int, default=3, help="full mode: pieces cut from each video, spread over it")
    p.add_argument("--dur", type=int, default=60, help="length of each piece, seconds")
    p.add_argument("--start", type=int, default=120, help="section mode only: where the one piece starts")
    p.add_argument("--min-minutes", type=int, default=5, help="full mode: skip videos shorter than this")
    p.add_argument("--mode", default="full", choices=["full", "section"],
                   help="full: download the whole video fast, cut 3 minutes locally, delete the rest. "
                        "section: let ffmpeg stream only the 3 minutes (often throttled by YouTube)")
    p.add_argument("--max-minutes", type=int, default=40,
                   help="full mode: skip videos longer than this (keeps each download under ~0.5 GB)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=600, help="give up on one video after this many seconds")
    p.add_argument("--pause", type=float, default=6.0, help="seconds to wait between videos (be polite)")
    p.add_argument("--cookies-browser", default="", help="e.g. chrome or firefox, only if YouTube asks "
                                                         "'confirm you're not a bot'")
    p.add_argument("--cookies-file", default="", help="a cookies.txt exported from your browser (Netscape format)")
    p.add_argument("--dry-run", action="store_true", help="only print which videos would be tried")
    args = p.parse_args()

    if not args.dry_run:
        args.ffmpeg = find_ffmpeg()
        if args.ffmpeg is None:
            sys.exit("No working ffmpeg found. Install one with:  python -m pip install imageio-ffmpeg")
        print(f"ffmpeg: {args.ffmpeg}")
        if shutil.which("deno") is None:
            sys.exit("Deno not found on PATH. Install it with:  conda install -c conda-forge deno -y")

    entries = read_list(args.list)
    order = round_robin(entries, args.seed)
    n_cities = len({(c, t) for c, t, _ in entries})
    print(f"list: {len(entries)} videos from {n_cities} cities")

    if args.dry_run:
        for c, t, v in order[: max(args.n, 20)]:
            print(f"  {c:>15} | {t:<20} | {v}")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "download_log.csv"
    done, failed = read_log(log_path)
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["id", "country", "city", "status", "frames", "fps", "size", "seconds", "message"])

    good, tried, t0 = len(done), 0, time.time()
    print(f"already have {good} good videos, {len(failed)} known failures; target {args.n}")
    for country, city, vid in order:
        if good >= args.n:
            break
        if vid in done or vid in failed:
            continue
        stem = f"{country}+{city}+{vid}".replace(" ", "_")
        tried += 1
        for d in (out_dir, out_dir / "_full"):      # leftovers from a run that was stopped mid-download
            for f in d.glob(f"{stem}*"):
                f.unlink(missing_ok=True)
        print(f"      trying {country}/{city} {vid} ...", flush=True)
        t1 = time.time()
        files, msg = download_one(vid, stem, out_dir, args)
        secs = time.time() - t1
        kept, n, fps, size = [], 0, 0, None
        for f in files:
            ok_f, n_f, fps_f, size_f = readable(f)
            if ok_f and n_f >= 100:
                kept.append(f)
                n, fps, size = n + n_f, fps_f, size_f
            else:
                f.unlink(missing_ok=True)
        files = kept
        if files:
            good += 1
            log.writerow([vid, country, city, "ok", n, f"{fps:.1f}", f"{size[1]}x{size[0]}", f"{secs:.0f}", ""])
            print(f"[{good:3d}/{args.n}] ok    {country}/{city} {vid}: {len(files)} pieces, {n} frames, "
                  f"{fps:.0f} fps, {size[1]}x{size[0]}, {secs:.0f}s")
        else:
            reason = msg or "no file (removed, private, too short or no suitable format)"
            low = reason.lower()
            if reason == "timeout":
                # Too slow this time (busy server or slow connection): skip it for now, but don't mark it
                # failed for good -- a later run may get it.
                print(f"           skipped {vid}: no result after {args.timeout}s")
                time.sleep(args.pause)
                continue
            if not any(k in low for k in PERMANENT):
                # Not the video's fault (our setup, the network, or YouTube blocking us): don't mark it
                # failed for good, stop so the problem can be fixed, and re-run later (it resumes).
                print(f"\nStopped on a problem that is not about this video:\n  {reason}")
                if "not a bot" in low:
                    print("Wait 30-60 minutes and re-run (it resumes), or pass your browser's YouTube sign-in with "
                          "--cookies-browser brave (browser fully closed) or --cookies-file cookies.txt.")
                break
            log.writerow([vid, country, city, "failed", "", "", "", f"{secs:.0f}", reason])
            print(f"           failed {vid}: {reason[:120]}")
        log_f.flush()
        time.sleep(args.pause)

    log_f.close()
    mins = (time.time() - t0) / 60
    print(f"\ndone: {good} good videos (tried {tried} this run) in {mins:.0f} min -> {out_dir}")


if __name__ == "__main__":
    main()
