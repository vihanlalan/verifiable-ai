"""
scripts/generate_figures.py

Generates publication-quality, light/white-themed result figures for
FedVerify 2.0 Sections 8.3 (pipeline convergence, BMLP commits, DW-SVD
scores) and the Table 4 grid (Section 8.2). White background chosen
deliberately -- these figures are embedded in a printed paper on a white
page, where a dark-themed figure reads poorly.

IMPORTANT: every number plotted here is read directly from the real JSON
artifacts produced by `python -m fedverify.experiments.run_full_pipeline`
(checkpoints/full_pipeline/lineage.json and run_telemetry.json) -- nothing
is hand-transcribed or hardcoded. Re-running the pipeline and re-running
this script keeps the figures and the paper's prose (which cites the same
JSON files) permanently in sync; this replaces an earlier version of this
script that used hand-typed illustrative arrays, which was the root cause
of a figure/caption/text mismatch found during pre-submission review.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
CHECKPOINT_DIR = os.path.join(REPO_ROOT, "checkpoints", "full_pipeline")
OUT_DIR = os.path.join(REPO_ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Common style constants -- light/white theme for print. Accent colors are
# darkened/saturated versions of the original dark-theme palette so they
# stay legible against a white background (a raw neon gold or light green
# that read fine on near-black fails on white).
BG_COLOR = "#ffffff"
CARD_COLOR = "#f3f4f6"
GRID_COLOR = "#d1d5db"
TEXT_COLOR = "#111827"
MUTED_TEXT = "#4b5563"
GREEN_COLOR = "#15803d"
RED_COLOR = "#dc2626"
BLUE_COLOR = "#2563eb"
GOLD_COLOR = "#b45309"
PURPLE_COLOR = "#7c3aed"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = GRID_COLOR
plt.rcParams["axes.linewidth"] = 0.8


def apply_dark_theme(fig, ax):
    """Name kept for backward compatibility with the functions below;
    applies the light/white print theme (see module docstring)."""
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=11)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.grid(True, linestyle="--", alpha=0.6, color=GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
        spine.set_alpha(1.0)


def load_lineage():
    with open(os.path.join(CHECKPOINT_DIR, "lineage.json")) as f:
        return json.load(f)


def load_telemetry():
    with open(os.path.join(CHECKPOINT_DIR, "run_telemetry.json")) as f:
        return json.load(f)


def generate_fig1(lineage):
    """Fig 1 -- FedVerify convergence, read from the real BMLP lineage."""
    fig, ax = plt.subplots(figsize=(8.88, 4.87), dpi=150)
    apply_dark_theme(fig, ax)

    rounds = np.array([entry["round"] for entry in lineage])
    accs = np.array([entry["accuracy"] * 100 for entry in lineage])

    ax.plot(rounds, accs, color=GREEN_COLOR, linewidth=3, marker="o", markersize=8,
            label="Real LEAF-style writer-partitioned EMNIST-digits (5 clients)")

    ax.annotate(f"{accs[-1]:.2f}%", (rounds[-1], accs[-1]),
                textcoords="offset points", xytext=(-15, 12),
                color=GREEN_COLOR, fontweight="bold", fontsize=12)

    ax.set_xlabel("Federated Round", fontsize=11, labelpad=8)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_ylim(min(accs) - 3, 100)
    ax.set_xticks(rounds)

    legend = ax.legend(loc="lower right", facecolor=CARD_COLOR, edgecolor=GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig1_femnist_convergence.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved {out_path} (from real lineage.json: {list(zip(rounds.tolist(), accs.tolist()))})")


def generate_fig4(lineage):
    """Fig 4 -- BMLP committed model accuracy per round, from real lineage.json."""
    fig, ax = plt.subplots(figsize=(8.88, 4.87), dpi=150)
    apply_dark_theme(fig, ax)

    rounds = [str(entry["round"]) for entry in lineage]
    accs = [entry["accuracy"] * 100 for entry in lineage]
    palette = [BLUE_COLOR, GREEN_COLOR, PURPLE_COLOR, GOLD_COLOR, GREEN_COLOR]
    colors = [palette[i % len(palette)] for i in range(len(accs))]

    bars = ax.bar(rounds, accs, width=0.55, color=colors, alpha=0.85)

    for bar, acc in zip(bars, accs):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.25, f"{acc:.2f}%",
                ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=10.5)

    ax.set_xlabel("FL Round (BMLP Commit)", fontsize=11, labelpad=8)
    ax.set_ylabel("Committed Accuracy (%)", fontsize=11, labelpad=8)
    ax.set_ylim(min(accs) - 5, 100)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig4_bmlp_lineage.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved {out_path}")


def generate_fig6(telemetry):
    """Fig 6 -- Final-round DW-SVD client scores, from real run_telemetry.json."""
    final_round = telemetry[-1]
    scores_by_client = final_round["tier2_scores_by_client"]
    threshold = final_round["tier2_threshold"]
    mal_id = str(final_round["malicious_client_id"])
    flagged = set(str(c) for c in final_round["tier2_flagged_ids"])

    client_ids = sorted(scores_by_client.keys(), key=int)
    scores = [scores_by_client[c] for c in client_ids]
    labels = [f"Client {c}\n(Malicious)" if c == mal_id else f"Client {c}" for c in client_ids]
    colors = [RED_COLOR if c in flagged else GREEN_COLOR for c in client_ids]

    fig, ax = plt.subplots(figsize=(8.88, 4.87), dpi=150)
    apply_dark_theme(fig, ax)

    bars = ax.bar(labels, scores, width=0.55, color=colors, alpha=0.9)

    # Push a bar's value label above the threshold line (not just above its
    # own bar) whenever the bar is short enough that the default offset
    # would land the label on top of the dashed threshold line.
    label_span = max(scores) * 0.02
    for bar, score in zip(bars, scores):
        yval = bar.get_height()
        base_y = yval + label_span
        if base_y < threshold + label_span * 2.5:
            base_y = threshold + label_span * 2.5
        ax.text(bar.get_x() + bar.get_width() / 2.0, base_y, f"{score:.2f}",
                ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=10.5)

    ax.axhline(y=threshold, color=GOLD_COLOR, linestyle="--", linewidth=2,
               label=f"Threshold ({threshold:.2f})")

    ax.set_xlabel("Client ID", fontsize=11, labelpad=8)
    ax.set_ylabel("Spectral Anomaly Score", fontsize=11, labelpad=8)
    ax.set_ylim(0, max(scores) * 1.25)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=GREEN_COLOR, label="Passed (below threshold)"),
        Patch(facecolor=RED_COLOR, label="Dropped by DW-SVD (Tier 2)"),
        plt.Line2D([0], [0], color=GOLD_COLOR, linestyle="--", linewidth=2, label=f"Threshold ({threshold:.2f})")
    ]
    legend = ax.legend(handles=legend_elements, loc="upper left", facecolor=CARD_COLOR, edgecolor=GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig6_spectral_scores.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"Saved {out_path} (round {final_round['round']}, scores={scores_by_client}, threshold={threshold})")


def generate_fig2_grid(results_path):
    """Fig 2 -- Table 4's real 150-run grid (MTA and ASR), grouped by defense
    and attack, read directly from results/baseline_comparison_results.json.
    Replaces two earlier figures (fig2_mta_comparison, fig3_asr_comparison)
    that had no traceable generation script and could not be verified or
    regenerated -- this pair visualizes the paper's actual quantitative
    evidence (Table 4) instead."""
    with open(results_path) as f:
        data = json.load(f)
    rows = data["results"]

    defenses = []
    for r in rows:
        if r["defense"] not in defenses:
            defenses.append(r["defense"])
    attacks = []
    for r in rows:
        if r["attack"] not in attacks:
            attacks.append(r["attack"])

    by_key = {(r["defense"], r["attack"]): r for r in rows}
    attack_colors = {
        "targeted_label_flip": BLUE_COLOR,
        "gradient_boosting": GOLD_COLOR,
        "targeted_backdoor": RED_COLOR,
        "adaptive_norm_backdoor": PURPLE_COLOR,
    }

    for metric, ylabel, fname, fig_num in [
        ("mta_mean", "Main Task Accuracy (%)", "fig2_mta_comparison.png", "2"),
        ("asr_mean", "Attack Success Rate (%)", "fig3_asr_comparison.png", "3"),
    ]:
        fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=150)
        apply_dark_theme(fig, ax)

        n_def = len(defenses)
        n_atk = len(attacks)
        width = 0.8 / n_atk
        x = np.arange(n_def)

        for j, atk in enumerate(attacks):
            vals = [by_key[(d, atk)][metric] * 100 for d in defenses]
            errs = [by_key[(d, atk)][metric.replace("_mean", "_std")] * 100 for d in defenses]
            ax.bar(x + j * width - 0.4 + width / 2, vals, width=width * 0.9,
                   yerr=errs, capsize=2, color=attack_colors.get(atk, MUTED_TEXT),
                   alpha=0.9, label=atk.replace("_", " ").capitalize())

        defense_labels = {
            "standard_svd": "Standard SVD", "dw_svd": "DW-SVD (ours)", "krum": "Krum",
            "trimmed_mean": "Trimmed Mean", "bulyan": "Bulyan",
            "cos_defense": "Mean-Dir. Cosine", "fltrust": "FLTrust",
        }
        ax.set_xticks(x)
        ax.set_xticklabels([defense_labels.get(d, d) for d in defenses],
                           rotation=20, ha="right", fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylabel(ylabel, fontsize=13, labelpad=8)
        ax.set_ylim(0, 105)

        legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2,
                            facecolor=CARD_COLOR, edgecolor=GRID_COLOR, fontsize=9)
        for text in legend.get_texts():
            text.set_color(TEXT_COLOR)

        plt.tight_layout()
        out_path = os.path.join(OUT_DIR, fname)
        plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path}")


if __name__ == "__main__":
    lineage = load_lineage()
    telemetry = load_telemetry()
    generate_fig1(lineage)
    generate_fig4(lineage)
    generate_fig6(telemetry)
    generate_fig2_grid(os.path.join(REPO_ROOT, "results", "baseline_comparison_results.json"))
    print("All target figures regenerated from real checkpoint/results JSON.")
