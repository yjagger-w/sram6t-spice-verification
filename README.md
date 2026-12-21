# 180 nm 6T SRAM verification

The [MOSIS replay](results/mosis) measures the stability and transient response of a single six-transistor SRAM cell in ngspice. The two cross-coupled inverters use 0.63 µm pull-downs, 0.18 µm access devices and 0.18 µm pull-ups. All channel lengths are 0.18 µm.

## Nominal results

At 1.8 V and 27 °C, both stored values survived the read. The [write, hold and read sequence](results/mosis/sequence/sequence-metrics.csv) also passed for both polarities.

| Model and run | Hold SNM | Read SNM | Slowest read to 50 mV |
| --- | ---: | ---: | ---: |
| [MOSIS verification](results/mosis/summary.json) | 590.23 mV | 359.42 mV | 67.44 ps |
| [Original PTM baseline](results/ptm-original.csv) | 463.09 mV | 279.84 mV | 62.00 ps |

- **Read timing** starts when the rising word line crosses 0.9 V and ends when the correctly signed bitline difference reaches 50 mV. Each precharged bitline has 100 fF, each storage node has 2 fF, and the word line rises in 200 ps. The transient step limit is 2.5 ps. The delay excludes decoder and sense amplifier latency.
- **Static noise margin** uses the mirrored half-cell transfer curve sampled every 0.5 mV. The algorithm takes the smaller of the two largest inscribed square sides. The bitline is tied high, with the word line low for hold and high for read.
- **Scope** covers schematic-level simulation. [Voltage and temperature checks](results/mosis/sensitivity.csv) and the [17 sizing candidates](results/mosis/sizing-sweep.csv) are separate from the nominal comparison.

## Reproduce the MOSIS run

Use 64-bit Windows, Python 3.11 or newer, NumPy and the 64-bit ngspice 44.2 shared library. Keep the DLL's companion files together. Supply your own authorized `mosistsmc180.sp` with `NMOS` and `PMOS` models. The model card and course materials are excluded. The expected SHA-256 is `57005bf60e2d3e6826c08c22fdb8688b9af84b199706c50a5350f747df11233c`.

Run in PowerShell from a fresh checkout, substituting your local paths.

```powershell
python -m pip install numpy==2.3.5
$dll = 'C:\tools\ngspice\dll-vs\ngspice.dll'
$model = 'C:\models\mosistsmc180.sp'
python replay.py moodle $model $dll
python supplemental.py moodle $dll
```

`moodle` is the original script's selector for MOSIS. The replay checks the model hash, creates a new `moodle/` directory, substitutes the model include in the ten original decks and runs nominal, precharge and sensitivity tests. The second command adds sequence and sizing tests. Use a fresh checkout for each run so earlier results stay intact.

Compare `moodle/summary.json` and `moodle/functional-and-metrics.csv` with [the recorded results](results/mosis). The matching [MOSIS netlists and traces](results/mosis/nominal) are included. To remeasure the saved traces without a simulator or model card, install NumPy and run `python verify.py`.

## Original PTM run

[archive](archive) contains the original cell, measurement functions, PTM deck templates and sizing inputs. The optional command `python replay.py ptm C:\models\ptm_180nm_bulk.pm $dll` runs the PTM comparison in `ptm/` using a separately obtained card with SHA-256 `95e8b217ee0a2e38b0c2430a417ca7cd46ceaabe640bd071ab1e5a7156f8d507`. The PTM row above comes from the original archive.
