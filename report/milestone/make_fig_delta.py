"""Forest plot for the milestone report: paired dWER vs uniform (same schedule), R=0.5, with 95% speaker-bootstrap CIs.

Run from the repo root: .venv/bin/python report/milestone/make_fig_delta.py [results_dir]
Reads the per-utterance jsonl files written by scripts/eval_and_bootstrap.py; writes report/milestone/fig_delta.pdf.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from scripts.eval_and_bootstrap import paired_bootstrap_wer, read_jsonl  # noqa: E402

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(__file__).with_name("fig_delta.pdf")
A, B = "#257de0", "#f47230"  # validated categorical slots 1-2 (dataviz default palette)
ROWS = [  # (label, schedule colour, marker, reference uniform tag, candidate tag)
    ("Silence-first (A)", A, "o", "L1_level1_uniform_mean_r050_4ep_seed0", "L1_level1_silence_first_r050_4ep_seed0"),
    ("info-IF (A)", A, "o", "L1_level1_uniform_mean_r050_4ep_seed0", "L1_level1_info_if_r050_4ep_seed0"),
    ("Random-adjacent (A)", A, "o", "L1_level1_uniform_mean_r050_4ep_seed0", "L1_level1_random_adjacent_r050_4ep_seed0"),
    ("Silence-first (B)", B, "s", "L1_level1_uniform_mean_r050_warm1ep_seed0", "L1_level1_silence_first_r050_warm1ep_seed0"),
    ("Affinity (B)", B, "s", "L1_level1_uniform_mean_r050_warm1ep_seed0", "L1_level1_affinity_cos_r050_warm1ep_seed0"),
    ("CIF + duration (B)", B, "s", "L1_level1_uniform_mean_r050_warm1ep_seed0", "L2_level2_cif_dur_r050_warm1ep_seed0"),
]
SETS = [("librispeech_clean", "test-clean"), ("librispeech_other", "test-other")]

fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.1), sharey=True)
for ax, (s, title) in zip(axes, SETS):
    for y, (label, col, mk, ref, cand) in enumerate(ROWS):
        r = paired_bootstrap_wer(read_jsonl(RES / ref / f"{s}.jsonl"), read_jsonl(RES / cand / f"{s}.jsonl"))
        lo, hi = r["ci_95"]
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(r["delta_wer"], y, mk, color=col, ms=6, mec="white", mew=1.2)
    ax.axvline(0, color="#6b6b6b", lw=1)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"$\Delta$WER vs uniform, same schedule", fontsize=8)
    ax.tick_params(labelsize=8, length=0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9c9c9c")
axes[0].set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
axes[0].invert_yaxis()
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
