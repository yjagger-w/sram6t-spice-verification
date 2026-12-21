"""Replay archived widths and exercise a supplementary write-to-read sequence."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from replay import ArchivedSpice, ROOT, CURRENT, reference

SEQUENCE = """Vrail vdd 0 {VSUP}
VsupplySense vdd cvdd 0
VblSense sb0 bl 0
VblbSense sb1 blb 0
Vpre pre 0 PWL(0 0 13n 0 13.2n {VSUP} 17n {VSUP} 17.2n 0 30n 0 30.2n {VSUP} 34n {VSUP} 34.2n 0)
Vwr wr 0 PWL(0 {VSUP} 11n {VSUP} 11.2n 0 23n 0 23.2n {VSUP} 28n {VSUP} 28.2n 0)
Vword wl 0 PWL(0 0 5n 0 5.2n {VSUP} 10n {VSUP} 10.2n 0 19n 0 19.2n {VSUP} 22n {VSUP} 22.2n 0 24n 0 24.2n {VSUP} 27n {VSUP} 27.2n 0 36n 0 36.2n {VSUP} 39n {VSUP} 39.2n 0)
Vdrive0 drive0 0 PWL(0 0 12n 0 12.2n {VSUP})
Vdrive1 drive1 0 PWL(0 {VSUP} 12n {VSUP} 12.2n 0)
Sdrive0 drive0 sb0 wr 0 DRIVER
Sdrive1 drive1 sb1 wr 0 DRIVER
Spre0 sb0 vdd pre 0 PRE
Spre1 sb1 vdd pre 0 PRE
.model PRE SW(Ron=25 Roff=1e12 Vt=0.9 Vh=0.05)
.model DRIVER SW(Ron=50 Roff=1e12 Vt=0.9 Vh=0.05)
Cbl0 sb0 0 100f
Cbl1 sb1 0 100f
Xcell q qb bl blb wl cvdd 0 SRAM6T WPD=0.63u WAX=0.18u WPU=0.18u
Cq q 0 2f
Cqb qb 0 2f
.ic v(q)=1.8 v(qb)=0 v(sb0)=0 v(sb1)=1.8
.save time v(wl) v(pre) v(wr) v(bl) v(blb) v(q) v(qb) i(vsupplysense) i(vblsense) i(vblbsense)
.tran 2.5p 45n 0 2.5p uic
.end
"""


def sequential(spice, model):
    dest = Path("sequence")
    dest.mkdir()
    deck = reference.header("6T SRAM supplemental write-hold-read sequence",
                            model, ("NMOS", "PMOS"), 1.8, 27) + SEQUENCE
    (dest/"sequence.cir").write_text(deck, encoding="utf-8")
    vector_names = ("time", "v(wl)", "v(pre)", "v(wr)", "v(bl)", "v(blb)", "v(q)", "v(qb)", *CURRENT)
    trace = spice.run(deck, vector_names, dest/"sequence.log")
    t = trace["time"]
    wl, pre, wr, bl, blb, q, qb = (trace[f"v({key})"]
                                  for key in ("wl","pre","wr","bl","blb","q","qb"))
    rows = []
    for bit, launch, read, hold, end in [(0,5,19,18,22.8),(1,24,36,35,42)]:
        def sample(val, ns):
            return float(np.interp(ns*1e-9,t,val))

        compare = 1 if bit else -1
        launch_at = reference.crossing(t,wl,.9,(launch-.1)*1e-9,(launch+.3)*1e-9)
        read_at = reference.crossing(t,wl,.9,(read-.1)*1e-9,(read+.3)*1e-9)
        sensed = reference.crossing(t,(bl-blb)*compare,.050,read_at,(read+2)*1e-9)

        def stored(at):
            return sample(q,at) > 1.44 and sample(qb,at) < .36 if bit else sample(q,at) < .36 and sample(qb,at) > 1.44

        active_read = (t >= read_at) & (t <= (read+3)*1e-9)
        high_node = q if bit else qb
        low_node = qb if bit else q
        raw_diff = float(np.interp(sensed,t,bl-blb))
        ok = (not stored(launch-.2) and stored(hold) and stored(end)
              and int(raw_diff>0)==bit and sample(pre,read-.3)<.1 and sample(wr,read-.3)<.1
              and float(low_node[active_read].max())<.9 and float(high_node[active_read].min())>.9)
        rows.append(dict(bit=bit, write_wl_half_ns=launch_at*1e9, q_before_write_V=sample(q,launch-.2),
                         qb_before_write_V=sample(qb,launch-.2), hold_sample_ns=hold,
                         q_hold_V=sample(q,hold), qb_hold_V=sample(qb,hold),
                         read_wl_half_ns=read_at*1e9, sensed_at_ns=sensed*1e9,
                         access_ns=(sensed-read_at)*1e9, bl_minus_blb_mV=raw_diff*1e3,
                         bit_decoded=int(raw_diff>0), pre_before_read_V=sample(pre,read-.3),
                         write_enable_before_read_V=sample(wr,read-.3),
                         low_node_peak_V=float(low_node[active_read].max()), after_read_ns=end,
                         q_after_read_V=sample(q,end), qb_after_read_V=sample(qb,end), passed=ok))
    reference.save_csv(rows,dest/"sequence-metrics.csv")


def sizing(spice, model):
    spice.raw = False
    spice.keep_csv = False
    cases = ROOT/"archive/results/sizing_sweep.csv"
    with cases.open(encoding="utf-8") as file:
        designs = list(csv.DictReader(file))
    rows = []
    for old in designs:
        size = reference.Size(*(float(old[k]) for k in ("pd_um","access_um","pu_um")))
        row = {k: old[k] for k in ("candidate","pd_um","access_um","pu_um")}
        try:
            values,_ = reference.simulate(spice,model,("NMOS","PMOS"),
                                          size,1.8,27,Path("sizing")/old["candidate"])
            metrics = reference.aggregate(values)
            row.update(metrics, passed=all(reference.thresholds(metrics).values()))
        except (ValueError,RuntimeError) as exc:
            row.update(passed=False,detail=str(exc))
        rows.append(row)
    reference.save_csv(rows,Path("sizing-sweep.csv"))


def main():
    model_name, library = sys.argv[1:3]
    library = Path(library).resolve(strict=True)
    os.chdir(ROOT/model_name)
    filename = "ptm_180nm_bulk.pm" if model_name=="ptm" else "mosistsmc180.sp"
    model = Path("model_cache")/filename
    with os.add_dll_directory(str(library.parent)):
        spice = ArchivedSpice(library)
        sequential(spice,model)
        sizing(spice,model)


if __name__ == "__main__":
    main()

