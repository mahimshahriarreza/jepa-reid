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