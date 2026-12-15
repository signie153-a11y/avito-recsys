"""Optional, expensive training and backtest in a separate clean checkout."""

from predict import ROOT, run, verify

if __name__ == "__main__":
    verify("inputs")
    if (ROOT / "work").exists():
        raise SystemExit("Training requires an isolated copy without work/.")
    for folder in ("shared", "history", "retrieval", "fitted"):
        (ROOT / "work" / folder).mkdir(parents=True)
    # First three cutoffs supply the training window for the first i2i ranker.
    for day in range(21, 29):
        run("history", day)
        if day >= 24:
            run("shared", day)
            run("fit_i2i", day)
            run("retrieval", "all", day)
            run("features", day)
    run("fit_i2i", 29)
    run("funnel")
