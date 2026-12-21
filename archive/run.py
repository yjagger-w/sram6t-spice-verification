#!/usr/bin/env python3
"""Reproduce nominal 6T SRAM sizing and test results with native ngspice."""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
import ctypes.util
import hashlib
import json
import platform
import re
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PTM_URL = "https://raw.githubusercontent.com/SJTU-YONGFU-RESEARCH-GRP/spice_model_collections/main/ptm/180nm_bulk.pm"
PTM_BLOB_SHA = "6f9ef9ae008b8b4078db7ccbd2940c19cc396d61"
SENSE_V = 0.050
BITLINE_F = 100e-15
STORAGE_F = 2e-15
VDD = 1.8
TEMP = 27.0
CROSS_CHECK_STEP = 0.5e-3


@dataclass(frozen=True)
class Size:
    pd_um: float
    access_um: float
    pu_um: float


class Vector(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p), ("type", ct.c_int), ("flags", ct.c_short),
        ("realdata", ct.POINTER(ct.c_double)), ("compdata", ct.c_void_p),
        ("length", ct.c_int),
    ]


class Spice:
    def __init__(self, library: str | None) -> None:
        self.messages: list[str] = []
        dll = library or ctypes.util.find_library("ngspice") or "libngspice.so.0"
        self.lib = ct.CDLL(dll)
        output = ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ct.c_int, ct.c_void_p)
        controlled_exit = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_bool, ct.c_bool, ct.c_int, ct.c_void_p)

        def on_output(line, _identity, _user):
            self.messages.append(line.decode("utf-8", "replace"))
            return 0

        def on_exit(status, _is_immediate, _is_quit, _identity, _user):
            self.messages.append(f"controlled exit {status}")
            return 0

        self.output = output(on_output)
        self.controlled_exit = controlled_exit(on_exit)
        self.lib.ngSpice_Init.argtypes = [ct.c_void_p] * 7
        self.lib.ngSpice_Init.restype = ct.c_int
        self.lib.ngSpice_Circ.argtypes = [ct.POINTER(ct.c_char_p)]
        self.lib.ngSpice_Circ.restype = ct.c_int
        self.lib.ngSpice_Command.argtypes = [ct.c_char_p]
        self.lib.ngSpice_Command.restype = ct.c_int
        self.lib.ngGet_Vec_Info.argtypes = [ct.c_char_p]
        self.lib.ngGet_Vec_Info.restype = ct.POINTER(Vector)
        if self.lib.ngSpice_Init(self.output, None, self.controlled_exit, None, None, None, None):
            raise RuntimeError("Cannot initialize the ngspice shared library.")
        self.command("version")
        self.version = "\n".join(self.messages)

    def command(self, command: str) -> int:
        return self.lib.ngSpice_Command(command.encode("utf-8"))

    def run(self, deck: str, names: list[str], log: Path, min_points=2) -> dict[str, np.ndarray]:
        self.command("destroy all")
        self.messages.clear()
        lines = deck.splitlines()
        spice_lines = (ct.c_char_p * (len(lines) + 1))(*[line.encode("utf-8") for line in lines], None)
        load_status = self.lib.ngSpice_Circ(spice_lines)
        run_status = self.command("run") if load_status == 0 else -1
        log.write_text("\n".join(self.messages) + "\n", encoding="utf-8")
        if load_status or run_status or any(
            re.search(r"\b(error|aborted|controlled exit)\b", msg, re.I) for msg in self.messages
        ):
            raise RuntimeError(f"ngspice failed; see {log}")
        result = {}
        for name in names:
            entry = self.lib.ngGet_Vec_Info(name.encode("utf-8"))
            if not entry or not entry.contents.realdata or entry.contents.length < min_points:
                raise RuntimeError(f"Missing ngspice vector {name!r}; see {log}")
            vec = entry.contents
            result[name] = np.ctypeslib.as_array(vec.realdata, (vec.length,)).copy()
        if len({len(a) for a in result.values()}) != 1 or not all(np.isfinite(a).all() for a in result.values()):
            raise RuntimeError(f"Inconsistent or nonfinite vectors; see {log}")
        return result


def checked_ptm(path: Path, download: bool) -> Path:
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        with urllib.request.urlopen(PTM_URL, timeout=25) as response:
            data = response.read(100_000)
        blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob_id != PTM_BLOB_SHA:
            raise ValueError(f"Public PTM card has unexpected Git blob digest {blob_id}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != PTM_BLOB_SHA:
        raise ValueError("Public PTM card differs from the reference Git blob.")
    return path


def header(title, model_path, model_names, vdd, temp):
    cell = (ROOT / "cell.cir").read_text(encoding="utf-8")
    cell = cell.replace("NDEV", model_names[0]).replace("PDEV", model_names[1])
    return (
        f"{title}\n"
        f'.include "{model_path}"\n'
        f".param VSUP={vdd:.9g}\n.temp {temp:.9g}\n"
        ".options reltol=1e-5 abstol=1e-13 vntol=1e-8\n"
        f"{cell}\n"
    )


def transistor_args(size: Size) -> str:
    return f"WPD={size.pd_um:g}u WAX={size.access_um:g}u WPU={size.pu_um:g}u"


def transient(size, head, mode, target, vdd, max_step_ps):
    """Create a selected-cell transient bench with zero-volt port current probes."""
    args = transistor_args(size)
    initial_q = 1 - target if mode == "write" else target
    wl = "0" if mode == "hold" else "PWL(0 0 5n 0 5.2n {VSUP} 15n {VSUP} 15.2n 0)"
    if mode == "read":
        driver = f"""Vpre pre 0 PWL(0 {{VSUP}} 3.5n {{VSUP}} 3.7n 0)
Spre0 sb0 vdd pre 0 PRE
Spre1 sb1 vdd pre 0 PRE
.model PRE SW(Ron=25 Roff=1e12 Vt=0.9 Vh=0.05)
Cbl0 sb0 0 {BITLINE_F:.12g}
Cbl1 sb1 0 {BITLINE_F:.12g}
"""
        bit_init = f" v(sb0)={vdd} v(sb1)={vdd}"
    elif mode == "write":
        volts = (vdd * target, vdd * (1 - target))
        driver = f"""Vdrive0 drive0 0 {volts[0]:g}
Vdrive1 drive1 0 {volts[1]:g}
Rdrive0 drive0 sb0 50
Rdrive1 drive1 sb1 50
Cbl0 sb0 0 {BITLINE_F:.12g}
Cbl1 sb1 0 {BITLINE_F:.12g}
"""
        bit_init = f" v(sb0)={volts[0]} v(sb1)={volts[1]}"
    else:
        driver = "Vhold0 sb0 0 {VSUP}\nVhold1 sb1 0 {VSUP}\n"
        bit_init = ""

    return head + f"""Vrail vdd 0 {{VSUP}}
Vword wl 0 {wl}
VsupplySense vdd cvdd 0
VblSense sb0 bl 0
VblbSense sb1 blb 0
{driver}Xcell q qb bl blb wl cvdd 0 SRAM6T {args}
Cq q 0 {STORAGE_F:.12g}
Cqb qb 0 {STORAGE_F:.12g}
.ic v(q)={vdd * initial_q} v(qb)={vdd * (1 - initial_q)}{bit_init}
.save time v(wl) v(q) v(qb) v(bl) v(blb) i(vsupplysense) i(vblsense) i(vblbsense)
.tran {max_step_ps:g}p 25n 0 {max_step_ps:g}p uic
.end
"""


def dc_snm(size, head, read, vdd, step):
    wl = "{VSUP}" if read else "0"
    return head + f"""Vcell vdd 0 {{VSUP}}
Vbit bl 0 {{VSUP}}
Vword wl 0 {wl}
Vinput vin 0 0
Xhalf vout vin bl wl vdd 0 SRAM_HALF {transistor_args(size)}
.save v(vin) v(vout)
.dc Vinput 0 {vdd:.9g} {step:.9g}
.end
"""


def dc_hold(size, head, target, vdd):
    return head + f"""Vrail vdd 0 {{VSUP}}
Vword wl 0 0
VsupplySense vdd cvdd 0
VblSense vdd bl 0
VblbSense vdd blb 0
Xcell q qb bl blb wl cvdd 0 SRAM6T {transistor_args(size)}
.nodeset v(q)={vdd*target:g} v(qb)={vdd*(1-target):g}
.save v(q) v(qb) i(vsupplysense) i(vblsense) i(vblbsense)
.op
.end
"""


def crossing(x, y, level, start, stop):
    left = np.flatnonzero((x[:-1] >= start) & (x[1:] <= stop) & (y[:-1] < level) & (y[1:] >= level))
    if not len(left):
        raise ValueError(f"No upward crossing at {level:g} in {start:g}..{stop:g}")
    i = left[0]
    return float(x[i] + (x[i+1] - x[i]) * (level - y[i]) / (y[i+1] - y[i]))


def noise_margin(vin, vout):
    """Find each lobe's largest axis-aligned square using its rotated diagonal."""
    r = np.sqrt(2.0)
    u = (vin - vout) / r
    v = (vin + vout) / r
    if not (np.diff(u) > 0).all():
        raise ValueError("Expected a strictly increasing rotated voltage coordinate.")
    extent = min(float(u[-1]), float(-u[0]))
    t = np.linspace(-extent, extent, 16001)
    a = np.interp(t, u, v)
    b = np.interp(-t, u, v)
    delta = np.abs(a - b)
    negative = int(np.argmax(delta[:8000]))
    positive = int(np.argmax(delta[8001:]) + 8001)
    chosen = (negative, positive)
    squares = []
    for i in chosen:
        lo = min(a[i], b[i])
        hi = max(a[i], b[i])
        x = (t[i] + lo) / r
        y = (lo - t[i]) / r
        squares.append((float(x), float(y), float((hi - lo) / r)))
    return min(box[2] for box in squares), squares


def measure_transient(vec, mode, target, vdd):
    t, q, qb = (vec[key] for key in ("time", "v(q)", "v(qb)"))
    w = vec["v(wl)"]
    port_p = [np.maximum(vec[key], 0.0) for key in ("vsupplysense#branch", "vblsense#branch", "vblbsense#branch")]
    supplied = sum(port_p)
    expected = (q, qb) if target == 1 else (qb, q)
    earlier = float(np.interp(4.8e-9, t, q))
    init_expected = (1 - target if mode == "write" else target) * vdd
    if abs(earlier - init_expected) > 0.10 * vdd:
        raise ValueError(f"{mode} target {target}: wrong pre-operation storage state.")
    if not (float(np.interp(22e-9, t, expected[0])) > 0.8 * vdd and
            float(np.interp(22e-9, t, expected[1])) < 0.2 * vdd):
        raise ValueError(f"{mode} target {target}: wrong settled storage state.")
    if mode == "hold":
        held = (t >= 18e-9) & (t <= 23e-9)
        return {"hold_transient_peak_uA": 1e6 * float(supplied[held].max())}
    start = crossing(t, w, vdd / 2, 4.5e-9, 6e-9)
    on = (t >= 5e-9) & (t <= 15.2e-9)
    active = 1e6 * float(supplied[on].max())
    cell = 1e6 * float(port_p[0][on].max())
    if mode == "read":
        signed_bl = vec["v(bl)"] - vec["v(blb)"]
        if target == 0:
            signed_bl = -signed_bl
        done = crossing(t, signed_bl, SENSE_V, start, 14.9e-9)
        if np.min(expected[0][on]) < 0.5*vdd or np.max(expected[1][on]) > 0.5*vdd:
            raise ValueError(f"Read {target} disturbed the stored state.")
        return {"access_ns": 1e9*(done-start), "peak_uA": active,
                "vdd_peak_uA": cell, "disturb_mV": 1e3*float(expected[1][on].max())}

    done_high = crossing(t, expected[0], vdd / 2, start, 14.9e-9)
    done_low = crossing(t, vdd - expected[1], vdd / 2, start, 14.9e-9)
    return {"write_flip_ns": 1e9 * (max(done_high, done_low) - start),
            "peak_uA": active, "vdd_peak_uA": cell}


def simulate(spice, model_path, names, size, vdd, temp, work, *, fine=False):
    work.mkdir(parents=True, exist_ok=True)
    cell_args = transistor_args(size)
    prefix = lambda n: header(f"6T SRAM: {n}; {cell_args}", model_path, names, vdd, temp)
    traces, results = {}, {}
    transient_vectors = ["time", "v(wl)", "v(q)", "v(qb)", "v(bl)", "v(blb)",
                         "vsupplysense#branch", "vblsense#branch", "vblbsense#branch"]

    def run_case(label, deck, names, min_points=2):
        (work / f"{label}.cir").write_text(deck, encoding="utf-8")
        trace = spice.run(deck, names, work / f"{label}.log", min_points)
        traces[label] = trace
        return trace

    for mode in ("hold", "read"):
        tag = f"snm_{mode}"
        dc = dc_snm(size, prefix(tag), mode == "read", vdd, CROSS_CHECK_STEP if fine else 1e-3)
        vec = run_case(tag, dc, ["v(vin)", "v(vout)"])
        margin, squares = noise_margin(vec["v(vin)"], vec["v(vout)"])
        results[tag] = {"snm_mV": 1e3 * margin, "squares_V": squares}

    for mode in ("hold", "read", "write"):
        for target in (0, 1):
            label = f"{mode}_{target}"
            vec = run_case(label, transient(size, prefix(label), mode, target, vdd, 2.5 if fine else 5),
                           transient_vectors)
            results[label] = measure_transient(vec, mode, target, vdd)
            if mode == "hold":
                op = run_case(f"leak_{target}", dc_hold(size, prefix(f"leak_{target}"), target, vdd),
                              ["v(q)", "v(qb)", *transient_vectors[-3:]], min_points=1)
                if abs(op["v(q)"][0] - target * vdd) > 0.1 * vdd or abs(op["v(qb)"][0] - (1-target) * vdd) > 0.1 * vdd:
                    raise ValueError(f"Hold operating point resolved to the wrong state for stored bit {target}.")
                results[label]["leak_uA"] = 1e6 * sum(max(float(op[key][0]), 0) for key in transient_vectors[-3:])
    return results, traces


def aggregate(r):
    return {
        "read_snm_mV": r["snm_read"]["snm_mV"],
        "hold_snm_mV": r["snm_hold"]["snm_mV"],
        "worst_access_ns": max(r[k]["access_ns"] for k in ("read_0", "read_1")),
        "worst_write_flip_ns": max(r[k]["write_flip_ns"] for k in ("write_0", "write_1")),
        "worst_read_peak_uA": max(r[k]["peak_uA"] for k in ("read_0", "read_1")),
        "worst_write_peak_uA": max(r[k]["peak_uA"] for k in ("write_0", "write_1")),
        "worst_hold_leak_uA": max(r[k]["leak_uA"] for k in ("hold_0", "hold_1")),
    }


def thresholds(a):
    return {"access_under_200_ns": a["worst_access_ns"] < 200,
            "hold_and_read_snm_over_30_mV": min(a["read_snm_mV"], a["hold_snm_mV"]) > 30,
            "read_and_write_peak_at_most_200_uA": max(a["worst_read_peak_uA"], a["worst_write_peak_uA"]) <= 200,
            "standby_leak_under_1_uA": a["worst_hold_leak_uA"] < 1}


def save_traces(traces, out):
    for tag, columns in traces.items():
        np.savetxt(out / f"{tag}.csv", np.column_stack(list(columns.values())), delimiter=",",
                   header=",".join(columns), comments="")


def save_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as dest:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="External SPICE model file. For the Moodle file, set --nmos/--pmos as needed.")
    parser.add_argument("--nmos", default="NMOS")
    parser.add_argument("--pmos", default="PMOS")
    parser.add_argument("--model-label", help="Provenance label. Mandatory for an external model.")
    parser.add_argument("--ngspice-library", help="Override the path to libngspice or ngspice.dll.")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.model is None:
        model = checked_ptm(ROOT / "model_cache" / "ptm_180nm_bulk.pm", True)
        label = "Public PTM 180 nm bulk CMOS BSIM3 (not the Moodle course model)"
    else:
        if not args.model_label:
            parser.error("--model-label is required when using an external model.")
        model, label = args.model.resolve(), args.model_label
    model_text = model.read_text(encoding="utf-8-sig", errors="replace")
    names = (args.nmos, args.pmos)
    for name, kind in zip(names, ("NMOS", "PMOS")):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.$-]*", name) or not re.search(
            rf"^\s*\.model\s+{re.escape(name)}\s+{kind}\b", model_text, re.I | re.M
        ):
            parser.error(f"{kind} model {name!r} was not found in the model file.")
    spice = Spice(args.ngspice_library)
    candidates = [Size(pd, ax, pu) for pd, ax, pu in [
        (0.54, 0.36, 0.36), (0.72, 0.36, 0.36), (0.90, 0.36, 0.36),
        (0.54, 0.27, 0.27), (0.72, 0.27, 0.27), (0.90, 0.27, 0.27),
        (0.54, 0.27, 0.36), (0.72, 0.27, 0.36), (0.90, 0.27, 0.36),
        (0.36, 0.18, 0.18), (0.45, 0.18, 0.18), (0.54, 0.18, 0.18), (0.63, 0.18, 0.18),
        (0.36, 0.20, 0.20), (0.45, 0.20, 0.20), (0.54, 0.20, 0.20), (0.63, 0.20, 0.20),
    ]]
    explored, choices = [], []
    for i, size in enumerate(candidates, 1):
        row = {"candidate": i, **asdict(size)}
        try:
            result, _ = simulate(spice, model, names, size, VDD, TEMP, out / "sweep" / str(i))
            values = aggregate(result)
            passed = all(thresholds(values).values())
            row.update(values, meets_nominal_targets=passed)
            choices.append((passed, values["read_snm_mV"], -i, size))
        except ValueError as exc:
            row.update(meets_nominal_targets=False, failure=str(exc))
        explored.append(row)
    save_csv(explored, out / "sizing_sweep.csv")
    if not choices:
        raise RuntimeError("No candidate completed all functional analyses.")
    _, _, _, best = max(choices, key=lambda v: v[:3])
    nominal, traces = simulate(spice, model, names, best, VDD, TEMP, out / "nominal", fine=True)
    save_traces(traces, out / "nominal")
    checks = []
    for supply, temp in ((1.62, 27), (1.98, 27), (1.80, 0), (1.80, 85)):
        row = {"vdd_V": supply, "temp_C": temp}
        try:
            result, _ = simulate(spice, model, names, best, supply, temp, out / "sensitivity" / f"{supply:g}V_{temp}C")
            row.update(aggregate(result), arithmetic_targets_met=all(thresholds(aggregate(result)).values()))
        except ValueError as exc:
            row.update(arithmetic_targets_met=False, failure=str(exc))
        checks.append(row)
    save_csv(checks, out / "sensitivity.csv")
    a = aggregate(nominal)
    summary = {
        "model": label, "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "model_names": names, "ngspice_version": spice.version, "platform": platform.platform(),
        "vdd_V": VDD, "temperature_C": TEMP, "length_um": 0.18, "bitline_load_fF_each": BITLINE_F*1e15,
        "storage_load_fF_each": STORAGE_F*1e15, "read_threshold_mV": SENSE_V*1e3,
        "selected_dimensions": asdict(best), "nominal": a, "nominal_thresholds": thresholds(a),
        "per_case": nominal, "sensitivity": checks,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dimensions": asdict(best), "nominal": a, "checks": thresholds(a)}, indent=2))
    return 0 if all(thresholds(a).values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
