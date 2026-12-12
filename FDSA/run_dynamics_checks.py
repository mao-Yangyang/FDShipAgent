#!/usr/bin/env python3
"""Generate repeatable physical checks; --plot optionally uses matplotlib."""
import argparse
import json
from pathlib import Path
from fdsa.experiments import run_physical_checks

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="三自由度动力学、执行器与闭环控制检查")
    p.add_argument("--output",type=Path,default=ROOT/"outputs/dynamics_validation")
    p.add_argument("--plot",action="store_true",help="额外生成图表，需要 matplotlib")
    args = p.parse_args()
    scene = json.loads((ROOT/"configs/scene.json").read_text())
    result = run_physical_checks(scene)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    metrics = {name:case["metrics"] for name,case in result["cases"].items()}
    (args.output/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(2,3,figsize=(15,8))
        for ax,(name,case) in zip(axes.flat,result["cases"].items()):
            s=case["samples"];t=[x["time"] for x in s]
            if name == "unforced_dissipation":
                ax.plot(t,[x["kinetic_energy_j"] for x in s]);ax.set(xlabel="Time [s]",ylabel="Kinetic energy [J]")
            elif name == "acceleration_braking":
                ax.plot(t,[x["speed"] for x in s],label="actual SOG");ax.plot(t,[x["target_speed"] for x in s],"--",label="request");ax.legend();ax.set(xlabel="Time [s]",ylabel="Speed [m/s]")
            elif name == "steady_turn":
                ax.plot([x["position"][0] for x in s],[x["position"][1] for x in s]);ax.set_aspect("equal");ax.set(xlabel="x [m]",ylabel="y [m]")
            elif name == "zigzag":
                import math
                ax.plot(t,[math.degrees(x["heading"]) for x in s]);ax.axhline(10,ls="--",color="gray");ax.axhline(-10,ls="--",color="gray");ax.set(xlabel="Time [s]",ylabel="Heading [deg]")
            elif name == "cross_current_reentry":
                ax.plot(t,[x["position"][1] for x in s]);ax.axvspan(50,60,color="orange",alpha=.2);ax.set(xlabel="Time [s]",ylabel="Cross-track error [m]")
            else:
                import math
                ax.plot(t,[math.hypot(*x["position"]) for x in s]);ax.set(xlabel="Time [s]",ylabel="Position error [m]")
            ax.set_title(name.replace("_"," "));ax.grid(alpha=.25)
        fig.suptitle("FDSA 3-DOF physical sanity checks — nominal parameters, not real-vessel calibration")
        fig.tight_layout();fig.savefig(args.output/"dynamics_checks.png",dpi=150);fig.savefig(args.output/"dynamics_checks.svg");plt.close(fig)
    print("Output:",args.output.resolve())


if __name__ == "__main__":
    main()
