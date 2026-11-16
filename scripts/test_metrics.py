"""
Test the scoring code on tiny made-up examples where we know the right answer.

Run from the project root (jepa-reid):
    python scripts/test_metrics.py
"""

import numpy as np

from jepa_reid.eval import cosine_distance, evaluate


def check(name, got, expected):
    ok = np.allclose(got, expected)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got {np.round(got, 4)}, expected {expected}")
    return ok


results = []

# 3 people. Query = camera 0, gallery = camera 1.
q_pids, g_pids = [1, 2, 3], [1, 2, 3]
q_cams, g_cams = [0, 0, 0], [1, 1, 1]

# Case 1: perfect model -- each person's closest gallery clip is themselves.
perfect = np.array([[0.0, 0.9, 0.9],
                    [0.9, 0.0, 0.9],
                    [0.9, 0.9, 0.0]])
cmc, mAP = evaluate(perfect, q_pids, g_pids, q_cams, g_cams)
results += [check("perfect: Rank-1", cmc[0], 1.0), check("perfect: mAP", mAP, 1.0)]

# Case 2: every correct match lands in 2nd place.
#   Rank-1 = 0, Rank-2 = 1, average precision = 1/2 for each query -> mAP = 0.5
second = np.array([[0.5, 0.0, 0.9],
                   [0.9, 0.5, 0.0],
                   [0.0, 0.9, 0.5]])
cmc, mAP = evaluate(second, q_pids, g_pids, q_cams, g_cams)
results += [check("2nd place: Rank-1", cmc[0], 0.0),
            check("2nd place: Rank-2", cmc[1], 1.0),
            check("2nd place: mAP", mAP, 0.5)]

# Case 3: same-camera duplicates must be ignored.
# Gallery gets an extra clip of person 1 from camera 0 (same camera as the query) placed closest.
# It should be skipped, so person 1's true match (camera 1) still counts as Rank-1.
g_pids3, g_cams3 = [1, 2, 3, 1], [1, 1, 1, 0]
dist3 = np.array([[0.1, 0.9, 0.9, 0.0],
                  [0.9, 0.0, 0.9, 0.9],
                  [0.9, 0.9, 0.0, 0.9]])
cmc, mAP = evaluate(dist3, q_pids, g_pids3, q_cams, g_cams3)
results += [check("same-camera skipped: Rank-1", cmc[0], 1.0)]

# Case 4: cosine distance basics.
a = np.array([[1.0, 0.0], [0.0, 2.0]])
results += [check("cosine: same direction = 0, perpendicular = 1",
                  cosine_distance(a, a), [[0.0, 1.0], [1.0, 0.0]])]

print("\nALL TESTS PASSED" if all(results) else "\nSOME TESTS FAILED")
