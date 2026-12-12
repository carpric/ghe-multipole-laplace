"""Calculate the step, frequency, spatial and verification studies by topic."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference"
TOPICS = ("response", "operating-cycle", "ground-fields", "wall-temperature",
          "steady-wall", "refinement", "finite-elements", "startup", "domain-check",
          "radial-impedance", "moving-cylinder", "translation", "heat-transfer", "parallel")
VERIFICATION = ("response", "translation", "heat-transfer", "parallel")
sys.path.insert(0, str(STUDIES))


def run(script, *args, cwd=RESULTS):
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    command = [sys.executable, str(STUDIES/script), *args]
    cwd.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def profiles():
    import ref
    scale = 40*ref.H/ref.MCP
    source = json.loads((RESULTS/"lap_profile.json").read_text())
    cols = [source[x] for x in ("B_1","B_16","B_100","C0_16")]
    np.savetxt(RESULTS/"wallprofile_lap.dat",np.column_stack((source["angle"],np.array(cols).T*scale)),
               header="ang B1 B16 B100 C16",comments="",fmt=["%.3f"]+["%.5f"]*4)
    fe = json.loads((RESULTS/"fe_profile.json").read_text())
    # Sample the triangular mesh at the exact wall angles in the reported series.
    angles = np.asarray(fe["angle"])
    target = -180 + (1+4*np.arange(len(angles)//4))*360/len(angles)
    indices = np.abs((angles[None,:]-target[:,None]+180)%360-180).argmin(axis=1)
    np.testing.assert_allclose(angles[indices],target,atol=0.001)
    vals = np.column_stack([np.asarray(fe[k])[indices] for k in ("1","16","100")])
    np.savetxt(RESULTS/"wallprofile_fe.dat",np.column_stack((target,vals*scale)),
               header="ang B1 B16 B100",comments="",fmt=["%.3f"]+["%.5f"]*3)


def check_files(patterns, folder=RESULTS):
    for pattern in patterns:
        matches = sorted(REFERENCE.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No reference data matching {pattern}")
        for expected in matches:
            actual = folder/expected.name
            np.testing.assert_allclose(np.loadtxt(actual,skiprows=1),np.loadtxt(expected,skiprows=1),
                                       rtol=7e-5,atol=1.2e-4,err_msg=actual.name)


def check_csv(name, *, atol=1e-9):
    with (RESULTS/name).open() as a, (REFERENCE/name).open() as b:
        fresh,stored=list(csv.DictReader(a)),list(csv.DictReader(b))
    if len(fresh)!=len(stored) or not fresh or fresh[0].keys()!=stored[0].keys():
        raise ValueError(f"Inconsistent columns or row count in {name}")
    for x,y in zip(fresh,stored):
        for key in y:
            try: num = float(y[key])
            except ValueError:
                if x[key]!=y[key]: raise ValueError(f"Unexpected {key} in {name}")
            else:
                np.testing.assert_allclose(float(x[key]), num, rtol=1e-6, atol=atol,
                                           err_msg=f"{name}, column {key}")


def harmonic_check():
    run("harmonics.py")
    check_csv("harmonics.csv")
    check_csv("periodic.csv")


def check():
    import ref
    from lapmodel import build
    from prod import talbot, tf
    scale = ref.H/ref.MCP
    for case,speed in (("C0",0),("A",.1),("B",1.)):
        op = build(ref.pe_of(speed))
        for i in (6,35,60):
            hour,supply,ret,mean,wall,_ = np.loadtxt(REFERENCE/f"step_{case}.dat",skiprows=1)[i]
            actual = talbot(op,hour*3600/ref.T0S)*scale
            np.testing.assert_allclose(actual,[supply,ret,wall],rtol=3e-5)
        row = np.loadtxt(REFERENCE/f"imp_{case}.dat",skiprows=1)[45]
        f = tf(op,2j*np.pi*ref.T0S/(row[0]*3600))
        np.testing.assert_allclose([abs(f[:2].mean())*scale,abs(f[2])*scale],row[[1,3]],rtol=2e-5)
    harmonic_check()
    calculate("translation")
    # Check the common supply and both branch returns for the parallel circuit.
    from run_case import solve
    case = json.loads((ROOT/"examples"/"parallel-verification.json").read_text())
    with TemporaryDirectory(dir=RESULTS) as tmp:
        solve(case, Path(tmp))
        actual = np.loadtxt(Path(tmp)/"unit-step.csv", delimiter=",", skiprows=1)
    expected = np.loadtxt(REFERENCE/"parallel.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(actual[:, [0, 1, 3, 4]], expected[:, :4], rtol=1e-8)
    np.testing.assert_allclose(actual[:, 1], actual[:, 2], rtol=0, atol=1e-10)
    print("Verified single-U responses, harmonic amplitudes and both parallel returns.")


def calculate(topic):
    if topic=="response":
        run("prod.py","step")
        run("prod.py","freq")
        run("impt.py")
        harmonic_check()
        run("figdata.py")
        check_csv("contours.csv", atol=1e-8)
        check_files(["step_*.dat","imp_*.dat"])
    elif topic=="operating-cycle":
        if not (RESULTS/"lap_step.json").is_file():
            run("prod.py","step")
        run("operating.py")
        harmonic_check()
        check_files(["operating.dat"])
    elif topic=="ground-fields":
        run("fields.py")
        run("fieldsdat.py")
        check_files(["field_*.dat"])
    elif topic=="wall-temperature":
        run("lap_profile.py")
        run("fe_profile.py")
        profiles()
        check_files(["wallprofile_*.dat"])
    elif topic=="steady-wall":
        run("factorfig.py")
        check_files(["steady_*.dat"])
        np.testing.assert_allclose(np.loadtxt(RESULTS/"bearings.dat",skiprows=1),
                                   np.loadtxt(REFERENCE/"bearings.dat",skiprows=1),
                                   rtol=1e-6,atol=1e-8)
    elif topic=="refinement":
        run("trunc.py")
    elif topic=="finite-elements":
        run("fe_lap.py")
        run("exact_fegrid.py")
        run("verif_lap.py")
        check_csv("response-errors.csv", atol=1e-8)
        check_files(["fe_step_*.dat"])
    elif topic=="radial-impedance":
        run("radial_modes/check_wall.py")
        run("radial_modes/check_profiles.py")
        for output, saved, keys in [
            ("wall","radial-wall",("Pe","s_real","s_imag","mode_index","Z_real","Z_imag")),
            ("profiles","radial-profiles",("Pe","s_real","s_imag","r","R_real","R_imag")),
        ]:
            actual = np.genfromtxt(RESULTS/"radial_modes"/(output+".csv"),names=True,delimiter=",")
            expected = np.genfromtxt(REFERENCE/(saved+".csv"),names=True,delimiter=",")
            for key in keys:
                np.testing.assert_allclose(actual[key],expected[key],rtol=2e-8,atol=1e-10)
    elif topic=="moving-cylinder":
        out=RESULTS/"moving_cylinder"
        run("moving_cylinder/benchmark.py",cwd=out)
        run("moving_cylinder/plot.py",cwd=out)
        check_files(["flux_*.dat"], out)
        for name in ("flux","daily_wall","steady","effects","steady_periods"):
            check_csv(f"moving_cylinder/{name}.csv")
    elif topic=="translation":
        run("translation.py")
        check_csv("translation.csv", atol=1e-11)
    elif topic=="heat-transfer":
        run("heat_transfer.py")
        check_csv("heat-transfer.csv")
    elif topic=="parallel":
        run("parallel.py")
        check_csv("parallel.csv")
        check_csv("parallel-errors.csv")
    elif topic=="startup":
        run("fe_checks.py", "startup")
        check_csv("startup.csv")
    elif topic=="domain-check":
        run("fe_checks.py", "domain")
    print("Completed",topic,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["check", "all", "verification", *TOPICS],
                        help="check runs without FE, verification includes the wall heat "
                             "balance and parallel circuit, all runs every study")
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.study=="check":
        check()
    else:
        groups = {"all": TOPICS, "verification": VERIFICATION}
        for topic in groups.get(args.study, [args.study]):
            calculate(topic)
