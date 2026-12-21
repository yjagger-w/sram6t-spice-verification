"""Replay archived SRAM decks and keep simulator vectors and metrics."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "archive"))
import run as reference

CASES = ("write_0", "write_1", "read_0", "read_1", "hold_0", "hold_1",
         "snm_hold", "snm_read", "leak_0", "leak_1")
CURRENT = ("vsupplysense#branch", "vblsense#branch", "vblbsense#branch")
TRANSIENT = ("time", "v(wl)", "v(q)", "v(qb)", "v(bl)", "v(blb)", *CURRENT)
MODEL_SHA = {
    "ptm": "95e8b217ee0a2e38b0c2430a417ca7cd46ceaabe640bd071ab1e5a7156f8d507",
    "moodle": "57005bf60e2d3e6826c08c22fdb8688b9af84b199706c50a5350f747df11233c",
}


class ArchivedSpice(reference.Spice):
    def __init__(self, library):
        self.raw = True
        self.keep_csv = True
        super().__init__(str(library))
        self.command("set filetype=binary")

    def run(self, deck, names, log, min_points=2):
        vectors = super().run(deck, names, log, min_points)
        if self.raw:
            raw = log.with_suffix(".raw").as_posix()
            if self.command(f"write {raw} all") or not Path(raw).is_file():
                raise RuntimeError(f"RAW write failed for {log}: {self.messages[-5:]}")
            log.write_text("\n".join(self.messages) + "\n", encoding="utf-8")
        if self.keep_csv:
            reference.save_traces({log.stem: vectors}, log.parent)
        return vectors


def check_transient(trace, mode, bit, vdd):
    base = reference.measure_transient(trace, mode, bit, vdd)
    t = trace["time"]
    wl, q, qb, bl, blb = (trace[f"v({key})"] for key in ("wl", "q", "qb", "bl", "blb"))

    def at(x, ns):
        return float(np.interp(ns * 1e-9, t, x))

    base.update(q_before_V=at(q, 4.8), qb_before_V=at(qb, 4.8),
                q_after_V=at(q, 22), qb_after_V=at(qb, 22),
                wl_before_V=at(wl, 4.8), wl_after_V=at(wl, 22),
                bl_before_V=at(bl, 4.8), blb_before_V=at(blb, 4.8),
                bl_at_10ns_V=at(bl, 10), blb_at_10ns_V=at(blb, 10))
    if mode != "hold":
        rise = reference.crossing(t, wl, vdd / 2, 4.5e-9, 6e-9)
        base["wl_half_rise_ns"] = rise * 1e9
    if mode == "read":
        signed = (bl - blb) * (1 if bit else -1)
        sensed_at = rise + base["access_ns"] * 1e-9
        raw_diff = float(np.interp(sensed_at, t, bl - blb))
        base.update(
            sense_at_ns=sensed_at * 1e9, sense_bl_minus_blb_mV=raw_diff * 1e3,
            sensed_bit=int(raw_diff > 0), sense_signed_at_10ns_mV=at(signed, 10) * 1e3,
            retained_after_read=(at(q, 22) > vdd / 2) == bool(bit))
    if mode == "hold":
        base.update(wl_max_V=float(np.max(wl)),
                    q_min_V=float(np.min(q)), q_max_V=float(np.max(q)),
                    qb_min_V=float(np.min(qb)), qb_max_V=float(np.max(qb)))
    return base


def evaluate(label, trace, vdd):
    mode, item = label.split("_")
    if mode == "snm":
        side, squares = reference.noise_margin(trace["v(vin)"], trace["v(vout)"])
        return {"snm_mV": side * 1e3, "squares_V": squares}
    bit = int(item)
    if mode == "leak":
        q, qb = (float(trace[f"v({k})"][0]) for k in ("q", "qb"))
        if abs(q-vdd*bit) > vdd/10 or abs(qb-vdd*(1-bit)) > vdd/10:
            raise ValueError(f"Standby state incorrect: q={q}, qb={qb}")
        currents = [float(trace[k][0]) * 1e6 for k in CURRENT]
        return {"q_V": q, "qb_V": qb, "i_vdd_uA": currents[0],
                "i_bl_uA": currents[1], "i_blb_uA": currents[2],
                "leak_uA": sum(max(i, 0) for i in currents)}
    return check_transient(trace, mode, bit, vdd)


def replay(spice, model, version):
    dest = Path("nominal")
    dest.mkdir()
    rows = []
    per_case = {}
    decks = ROOT / "archive" / "results" / "nominal"
    for label in CASES:
        src = decks / f"{label}.cir"
        target = dest / src.name
        if version == "ptm":
            shutil.copyfile(src, target)
        else:
            target.write_bytes(src.read_bytes().replace(
                b"model_cache/ptm_180nm_bulk.pm", b"model_cache/mosistsmc180.sp"))
        deck = target.read_text(encoding="utf-8")
        if label.startswith("snm"):
            names, points = ("v(vin)", "v(vout)"), 2
        elif label.startswith("leak"):
            names, points = ("v(q)", "v(qb)", *CURRENT), 1
        else:
            names, points = TRANSIENT, 2
        row = {"case": label, "vdd_V": reference.VDD, "temp_C": reference.TEMP,
               "deck": target.as_posix(), "status": "pass"}
        try:
            trace = spice.run(deck, names, target.with_suffix(".log"), points)
            measurement = evaluate(label, trace, reference.VDD)
            per_case[label] = measurement
            row.update(measurement)
            row["points"] = len(trace[names[0]])
        except (RuntimeError, ValueError) as exc:
            row.update(status="failure", detail=str(exc))
        rows.append(row)
    reference.save_csv(rows, Path("functional-and-metrics.csv"))
    aggregate = {}
    if len(per_case) == len(CASES):
        for bit in (0, 1):
            per_case[f"hold_{bit}"]["leak_uA"] = per_case[f"leak_{bit}"]["leak_uA"]
        aggregate = reference.aggregate(per_case)
    summary = {"model": version, "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
               "version": spice.version, "nominal": aggregate,
               "thresholds": reference.thresholds(aggregate) if aggregate else {},
               "per_case": per_case}
    Path("summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")

    # Restore a saved vector omitted in the original .save list. Only the copy
    # in precharge-vector/ changes. Nominal and historical metrics stay separate.
    extra = Path("precharge-vector")
    extra.mkdir()
    for bit in (0, 1):
        label = f"read_{bit}"
        deck = (dest / f"{label}.cir").read_text(encoding="utf-8")
        deck, count = re.subn(r"(?m)^\.save time ", ".save time v(pre) ", deck)
        assert count == 1
        (extra / f"{label}.cir").write_text(deck, encoding="utf-8")
        t = spice.run(deck, (*TRANSIENT, "v(pre)"), extra/f"{label}.log")
        rec = evaluate(label, t, reference.VDD)
        rec.update(case=label,
                   pre_at_3ns_V=float(np.interp(3e-9,t["time"],t["v(pre)"])),
                   pre_at_4_8ns_V=float(np.interp(4.8e-9,t["time"],t["v(pre)"])))
        reference.save_csv([rec], extra/f"{label}-metrics.csv")
    return aggregate


def sensitivity(spice, model):
    root = Path("sensitivity")
    tests = ((1.62, 27), (1.98, 27), (1.8, 0), (1.8, 85))
    rows = []
    for vdd, temp in tests:
        dest = root / f"{vdd:g}V_{temp}C"
        row = {"vdd_V": vdd, "temp_C": temp}
        try:
            values, _ = reference.simulate(spice, model, ("NMOS", "PMOS"),
                                          reference.Size(.63,.18,.18), vdd,temp,dest)
            row.update(reference.aggregate(values))
            row["meets_nominal_limits"] = all(reference.thresholds(row).values())
        except (ValueError, RuntimeError) as exc:
            row.update(meets_nominal_limits=False, detail=str(exc))
        rows.append(row)
    reference.save_csv(rows, Path("sensitivity.csv"))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("version", choices=tuple(MODEL_SHA))
    cli.add_argument("model", type=Path)
    cli.add_argument("library", type=Path)
    args = cli.parse_args()
    model = args.model.resolve(strict=True)
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA[args.version]:
        raise ValueError("Model card differs from the measured revision")
    if args.version == "ptm":
        reference.checked_ptm(model, False)
        assert hashlib.sha256(model.read_bytes()).hexdigest() == MODEL_SHA["ptm"]
    library = args.library.resolve(strict=True)
    destination = ROOT / args.version
    destination.mkdir()
    os.chdir(destination)
    Path("model_cache").mkdir()
    rel_model = Path("model_cache") / (
        "ptm_180nm_bulk.pm" if args.version == "ptm" else "mosistsmc180.sp")
    shutil.copyfile(model, rel_model)
    with os.add_dll_directory(str(library.parent)):
        spice = ArchivedSpice(library)
        print(spice.version, flush=True)
        print(replay(spice, rel_model, args.version), flush=True)
        sensitivity(spice, rel_model)


if __name__ == "__main__":
    main()

