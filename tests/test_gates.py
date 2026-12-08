from rsh.gates import GATES, fit_thresholds, gate_passes, passes


def row(conveyed=0.8, filler=0, contra=0, spec=0, length=1.0, judged=True):
    parts = {"length_gate": length, "ending_gate": 1.0, "frac_conveyed": conveyed, "n_filler": filler,
             "judge_ending_gate": 1.0, "n_contradictions": contra, "n_specific_errors": spec,
             "invisible_gate": 1.0, "non_ascii_gate": 1.0, "typo_gate": 1.0, "non_latin_gate": 1.0}
    return {"judged": judged, "parts": parts}


def test_thresholds_and_pass():
    rows = [row(conveyed=c, spec=s) for c, s in zip([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 0.95],
                                                    [0, 0, 0, 0, 0, 0, 1, 2])]
    thr = fit_thresholds(rows)
    assert thr["gates"]["completeness"]["threshold"] == 0.6      # 25th pct of 8 values, method "lower"
    assert thr["gates"]["fact_check"]["threshold"] == 1          # 75th pct, method "higher"
    for g in thr["gates"].values():
        assert g["frac_resamples_pass"] >= 0.75
    assert passes(row(conveyed=0.6, spec=1), thr)
    assert not passes(row(conveyed=0.59), thr)
    assert not passes(row(spec=2), thr)
    assert not passes(row(judged=False), thr)
    assert set(gate_passes(row(), thr)) == set(GATES)
