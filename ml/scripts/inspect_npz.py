import argparse

import numpy as np


def dim_to_group(dim: int) -> tuple[str, int, str, int]:
    landmark = int(dim) // 3
    coord_i = int(dim) % 3
    coord = "xyz"[coord_i]

    if 0 <= landmark <= 32:
        return "pose", landmark, coord, coord_i
    if 33 <= landmark <= 53:
        return "left_hand", landmark - 33, coord, coord_i
    if 54 <= landmark <= 74:
        return "right_hand", landmark - 54, coord, coord_i
    return "unknown", landmark, coord, coord_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=r"data/final/0/label_final.npz")
    ap.add_argument("--top", type=int, default=15, help="Show top-N selected dims by score")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    dims = d["dims"].astype(int)
    score = d["score"].astype(float)
    within = d["within"].astype(float)
    motion = d["motion"].astype(float)

    group_counts = {"pose": 0, "left_hand": 0, "right_hand": 0, "unknown": 0}
    coord_counts = {"x": 0, "y": 0, "z": 0}

    group_counts_un = {"pose": 0, "left_hand": 0, "right_hand": 0, "unknown": 0}
    coord_counts_un = {"x": 0, "y": 0, "z": 0}

    per_group_scores = {"pose": [], "left_hand": [], "right_hand": [], "unknown": []}
    per_group_within = {"pose": [], "left_hand": [], "right_hand": [], "unknown": []}
    per_group_motion = {"pose": [], "left_hand": [], "right_hand": [], "unknown": []}

    for dim in dims:
        g, _, c, _ = dim_to_group(int(dim))
        group_counts[g] = group_counts.get(g, 0) + 1
        coord_counts[c] += 1
        per_group_scores[g].append(float(score[dim]))
        per_group_within[g].append(float(within[dim]))
        per_group_motion[g].append(float(motion[dim]))

    selected_set = set(int(x) for x in dims.tolist())
    all_dims = np.arange(int(score.shape[0]), dtype=int)
    unselected = np.array([d for d in all_dims.tolist() if d not in selected_set], dtype=int)

    for dim in unselected:
        g, _, c, _ = dim_to_group(int(dim))
        group_counts_un[g] = group_counts_un.get(g, 0) + 1
        coord_counts_un[c] += 1

    coord_all_idx = {"x": [], "y": [], "z": []}
    coord_sel_idx = {"x": [], "y": [], "z": []}
    coord_un_idx = {"x": [], "y": [], "z": []}

    for dim in all_dims:
        _, _, c, _ = dim_to_group(int(dim))
        coord_all_idx[c].append(int(dim))
        if int(dim) in selected_set:
            coord_sel_idx[c].append(int(dim))
        else:
            coord_un_idx[c].append(int(dim))

    print(f"npz: {args.npz}")
    print(
        f"dims: {len(dims)} | unique: {len(np.unique(dims))} | min: {int(dims.min())} | max: {int(dims.max())}"
    )
    print("\nGroup counts:")
    for k in ["pose", "left_hand", "right_hand", "unknown"]:
        print(f"  {k}: {group_counts.get(k, 0)}")

    print("\nCoord counts:")
    for k in ["x", "y", "z"]:
        print(f"  {k}: {coord_counts[k]}")

    print("\nUnselected group counts:")
    for k in ["pose", "left_hand", "right_hand", "unknown"]:
        print(f"  {k}: {group_counts_un.get(k, 0)}")

    print("\nUnselected coord counts:")
    for k in ["x", "y", "z"]:
        print(f"  {k}: {coord_counts_un[k]}")

    def _stats(vals: list[float]) -> str:
        if not vals:
            return "n=0"
        a = np.array(vals, dtype=float)
        return f"n={len(a)} mean={float(a.mean()):.6f} min={float(a.min()):.6f} max={float(a.max()):.6f}"

    print("\nSelected-dims stats by group:")
    for g in ["pose", "left_hand", "right_hand", "unknown"]:
        print(f"  {g} score:  {_stats(per_group_scores[g])}")
        print(f"  {g} within: {_stats(per_group_within[g])}")
        print(f"  {g} motion: {_stats(per_group_motion[g])}")

    def _stats_arr(a: np.ndarray) -> str:
        if a.size == 0:
            return "n=0"
        return f"n={int(a.size)} mean={float(a.mean()):.6f} min={float(a.min()):.6f} max={float(a.max()):.6f}"

    print("\nOverall stats on all dims (D):")
    print(f"  score_all:  {_stats_arr(score)}")
    print(f"  within_all: {_stats_arr(within)}")
    print(f"  motion_all: {_stats_arr(motion)}")

    print("\nSelected vs Unselected stats:")
    print(f"  score_sel:  {_stats_arr(score[dims])}")
    print(f"  score_un:   {_stats_arr(score[unselected])}")
    print(f"  within_sel: {_stats_arr(within[dims])}")
    print(f"  within_un:  {_stats_arr(within[unselected])}")
    print(f"  motion_sel: {_stats_arr(motion[dims])}")
    print(f"  motion_un:  {_stats_arr(motion[unselected])}")

    print("\nCoord-wise stats (all dims):")
    for c in ["x", "y", "z"]:
        idx = np.array(coord_all_idx[c], dtype=int)
        print(f"  {c} score:  {_stats_arr(score[idx])}")
        print(f"  {c} within: {_stats_arr(within[idx])}")
        print(f"  {c} motion: {_stats_arr(motion[idx])}")

    print("\nCoord-wise stats (selected dims):")
    for c in ["x", "y", "z"]:
        idx = np.array(coord_sel_idx[c], dtype=int)
        print(f"  {c} score:  {_stats_arr(score[idx])}")
        print(f"  {c} within: {_stats_arr(within[idx])}")
        print(f"  {c} motion: {_stats_arr(motion[idx])}")

    print("\nCoord-wise stats (unselected dims):")
    for c in ["x", "y", "z"]:
        idx = np.array(coord_un_idx[c], dtype=int)
        print(f"  {c} score:  {_stats_arr(score[idx])}")
        print(f"  {c} within: {_stats_arr(within[idx])}")
        print(f"  {c} motion: {_stats_arr(motion[idx])}")

    order = dims[np.argsort(-score[dims])]
    topn = int(args.top)
    print(f"\nTop {topn} selected dims by score:")
    for i, dim in enumerate(order[:topn], start=1):
        g, li, c, _ = dim_to_group(int(dim))
        print(
            f"  {i:02d}) dim={int(dim):3d} group={g:10s} landmark={li:2d} coord={c} "
            f"score={float(score[dim]):.6f} within={float(within[dim]):.6f} motion={float(motion[dim]):.6f}"
        )


if __name__ == "__main__":
    main()
