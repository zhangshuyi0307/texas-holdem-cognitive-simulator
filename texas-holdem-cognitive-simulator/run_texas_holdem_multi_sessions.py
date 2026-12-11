"""Run repeated 300-game Texas Hold'em sessions and aggregate results.

Each session is one continuous 300-game experiment.  The eight players are
reset at the beginning of every session, while the random seed changes.

Run from the Texas Hold'em project directory:
    python run_texas_holdem_multi_sessions.py --sessions 2
    python run_texas_holdem_multi_sessions.py --sessions 30
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs_multi_session"
BASE_SEED = 20260801
N_GAMES = 300


def run_one_session(session_number: int, seed: int, output_dir: Path):
    """Run one 300-game session in its own directory."""
    # Import the existing simulator from the same project folder.
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    import simulate_texas_holdem_300_repetitions as simulator

    session_dir = output_dir / f"session_{session_number:03d}"
    session_dir.mkdir(parents=True, exist_ok=True)
    previous_dir = Path.cwd()
    try:
        # The original simulator writes relative to its current directory.
        # Changing directory keeps every session's raw CSV files separate.
        os.chdir(session_dir)
        result = simulator.run_continuous_session(
            n_games=N_GAMES,
            seed=seed,
            show_plots=False,
        )
    finally:
        os.chdir(previous_dir)

    financials = result["financials"].copy()
    financials["session"] = session_number
    financials["seed"] = seed

    games = result["games"].copy()
    games["session"] = session_number
    games["seed"] = seed

    winner_row = financials.loc[financials["final_chips"].idxmax()]
    session_summary = {
        "session": session_number,
        "seed": seed,
        "winner": winner_row["player"],
        "winner_label": winner_row["player_label"],
        "winner_chips": winner_row["final_chips"],
        "winner_net_income": winner_row["net_income"],
        "total_chips": financials["final_chips"].sum(),
        "total_buyin_cost": financials["total_buyin_cost"].sum(),
    }
    return financials, games, session_summary


def aggregate(financials: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Calculate player-level performance across independent sessions."""
    early_games = games[games["game"].astype(int) <= 290]
    leader_counts = (
        early_games.groupby("chip_leader")
        .size()
        .rename("early_leader_games")
    )
    n_sessions = financials["session"].nunique()
    early_total = n_sessions * 290

    summary = (
        financials.groupby(["player", "player_label", "plot_label"])
        .agg(
            sessions=("session", "nunique"),
            final_wins=("final_chips", lambda values: int((values == values.max()).sum())),
            mean_final_chips=("final_chips", "mean"),
            mean_net_income=("net_income", "mean"),
            std_net_income=("net_income", "std"),
            mean_total_buyin_cost=("total_buyin_cost", "mean"),
            mean_buyin_count=("buyin_count", "mean"),
            mean_rebuy_count=("rebuy_count", "mean"),
        )
        .reset_index()
    )

    # Count the winner once per session, rather than once per player row.
    winners = (
        financials.sort_values(["session", "final_chips"], ascending=[True, False])
        .groupby("session", as_index=False)
        .first()
    )
    winner_counts = winners.groupby("player").size().rename("final_wins").reset_index()
    summary = summary.drop(columns=["final_wins"]).merge(winner_counts, on="player", how="left")
    summary["final_wins"] = summary["final_wins"].fillna(0).astype(int)
    summary["final_win_rate"] = summary["final_wins"] / n_sessions

    summary = summary.merge(
        leader_counts.rename_axis("player").reset_index(),
        on="player",
        how="left",
    )
    summary["early_leader_games"] = summary["early_leader_games"].fillna(0).astype(int)
    summary["early_chip_leader_rate"] = summary["early_leader_games"] / early_total
    return summary.sort_values(["final_win_rate", "mean_net_income"], ascending=False)


def make_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_data = summary.sort_values("final_win_rate", ascending=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    axes[0, 0].barh(plot_data["plot_label"], plot_data["final_win_rate"])
    axes[0, 0].set_title("Final win rate")
    axes[0, 0].set_xlabel("Proportion of 300-game sessions won")
    axes[0, 0].set_xlim(0, 1)

    axes[0, 1].barh(
        plot_data["plot_label"],
        plot_data["mean_net_income"],
        xerr=plot_data["std_net_income"],
    )
    axes[0, 1].axvline(0, color="black", linewidth=1)
    axes[0, 1].set_title("Mean net income with standard deviation")
    axes[0, 1].set_xlabel("Mean final chips - mean buy-in cost")

    axes[1, 0].barh(plot_data["plot_label"], plot_data["mean_rebuy_count"])
    axes[1, 0].set_title("Mean rebuy count")
    axes[1, 0].set_xlabel("Rebuys after initial buy-in")

    leader_data = summary.sort_values("early_chip_leader_rate", ascending=True)
    axes[1, 1].barh(leader_data["plot_label"], leader_data["early_chip_leader_rate"])
    axes[1, 1].set_title("Early chip-leader rate")
    axes[1, 1].set_xlabel("Proportion of games 1-290 led")
    axes[1, 1].set_xlim(0, 1)

    fig.suptitle("Repeated continuous Texas Hold'em sessions")
    fig.savefig(output_dir / "multi_session_summary.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Repeat 300-game Texas Hold'em sessions with different seeds."
    )
    parser.add_argument("--sessions", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=BASE_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.sessions < 1:
        raise SystemExit("--sessions must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_financials = []
    all_games = []
    session_summaries = []

    for session in range(1, args.sessions + 1):
        seed = args.base_seed + session - 1
        print(f"\n=== session {session}/{args.sessions}, seed={seed} ===", flush=True)
        financials, games, session_summary = run_one_session(
            session, seed, args.output_dir
        )
        all_financials.append(financials)
        all_games.append(games)
        session_summaries.append(session_summary)
        print(
            f"winner: {session_summary['winner_label']}; "
            f"chips={session_summary['winner_chips']}; "
            f"net={session_summary['winner_net_income']}",
            flush=True,
        )

    financials_df = pd.concat(all_financials, ignore_index=True)
    games_df = pd.concat(all_games, ignore_index=True)
    sessions_df = pd.DataFrame(session_summaries)
    player_summary = aggregate(financials_df, games_df)

    financials_df.to_csv(args.output_dir / "player_session_results.csv", index=False)
    games_df.to_csv(args.output_dir / "game_session_results.csv", index=False)
    sessions_df.to_csv(args.output_dir / "session_summary.csv", index=False)
    player_summary.to_csv(args.output_dir / "player_aggregate_summary.csv", index=False)
    player_summary[["player_label", "final_wins", "final_win_rate"]].to_csv(
        args.output_dir / "winner_counts.csv", index=False
    )
    make_plot(player_summary, args.output_dir)

    print("\n=== aggregate summary ===")
    print(
        player_summary[
            [
                "player_label",
                "final_wins",
                "final_win_rate",
                "mean_net_income",
                "std_net_income",
                "mean_rebuy_count",
                "early_chip_leader_rate",
            ]
        ].to_string(index=False)
    )
    print(f"\noutputs: {args.output_dir}")


if __name__ == "__main__":
    main()
