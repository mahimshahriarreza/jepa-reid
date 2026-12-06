# Dataset notes

## iLIDS-VID
- 300 people, 2 cameras, 600 clips, all frames 64x128
- Clip length: cam1 median 62 (22–192), cam2 median 72 (23–172)
- ID numbers 1–319 with 19 gaps; split file uses sorted positions, not IDs
- One stray .DS_Store file; loader reads only .png
- Protocol: 10 splits, 150 train / 150 test people, query=cam1, gallery=cam2, average Rank-1 over splits
- Decisions: 16-frame window fits all clips; small images → consider 8x8 patches (128 tokens)
- Limitation: 150 training people is too small for pretraining from scratch → MARS for pretraining
- Citation: Li, Zhu & Gong, PAMI 2019 (research use only)

### Decisions
- ViT-Tiny trains on about 5,800 frames per second, but loading PNGs only managed about 185 per second. Left like this, the GPU would sit idle 97% of the time. **Decision**: in the training script, we’ll load all of iLIDS-VID into memory once (about 1 GB).

## Extra unlabelled person footage (pretraining only, labels never used)
- **Web cut-outs:** 80 Pexels walking clips + MOT17 + MOT20 tracking videos -> 2,999 tracklet pieces (119,156 crops);
  Faster R-CNN + IoU tracker + DeepLabV3 person masks + blur filter (scripts/build_web_cutouts.py). Cache: data/mars/cache_hr/web_cutouts
- **LUPerson:** 100 YouTube street-walking videos from 100 cities (LUPerson vname list), 3 one-minute pieces each -> 2,404 pieces (86,667 crops).
  Downloaded with scripts/download_luperson.py (yt-dlp; whole video, then cut locally). Research use only; videos not redistributed
- **MEVID:** surveillance video re-ID set (CC BY 4.0), training tracklets only, labels unused -> 9,085 pieces (431,106 crops, 45.9 GB cache);
  scripts/build_mevid_cutouts.py. track_train_info.txt is written in float scientific notation -> read as float, then round
- **Website data:** scripts/export_site_data.py -> site_data/ (unencrypted, contains MARS crops: never commit);
  scripts/pack_site.py -> encrypted build; the public site lives in its own repo (jepa-reid-site)
