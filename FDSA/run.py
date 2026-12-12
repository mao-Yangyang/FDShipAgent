#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from fdsa.client import APIError, Client
from fdsa.evaluation import evaluate
from fdsa.knowledge import retriever
from fdsa.language import Judge, parse_mission
from fdsa.policy import Policies
from fdsa.simulation import ROOT, Simulation, load_scene
from fdsa.training import episode, rollout

DEFAULT_POLICY = ROOT/"models/default.json"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")


def save_replay(env, summary, output):
    output.mkdir(parents=True, exist_ok=True)
    data = {"chart":env.chart, "facilities":env.facilities,"segments":env.scene["survey_segments"],
            "frames":env.frames, "decisions":env.action_log, "events":env.c.events, "stops":env.c.stops, "summary":summary}
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    html = (ROOT/"visualization/replay.html").read_text()
    (output/"replay.html").write_text(html.replace("__DATA__",encoded.replace("<","\\u003c")))
    write_json(output/"summary.json",summary)
    (output/"replay.json").write_text(encoded)


def main():
    p = argparse.ArgumentParser(description="风电场船端 Agent · 双技能强化学习")
    p.add_argument("mode",choices=("run","train","evaluate"),default="run",nargs="?")
    p.add_argument("--scene",type=Path,default=ROOT/"configs/scene.json")
    p.add_argument("--stops",type=int,choices=(1,2,3))
    p.add_argument("--seed",type=int,help="训练随机种子或评估时初始位姿扰动种子")
    p.add_argument("--policy",type=Path,help="评估或继续训练使用的策略文件")
    p.add_argument("--output",type=Path)
    p.add_argument("--instruction",help="可选，调用任务解析 LLM 输入文字航次指令")
    p.add_argument("--model",help="兼容服务上的模型名称")
    p.add_argument("--episodes",type=int,help="训练回合数（默认 12），或评价时每种任务的航次数（默认 72）")
    p.add_argument("--feedback",choices=("numeric","judge","rag"),default="numeric")
    p.add_argument("--retriever",help="实验室检索函数 module:function")
    p.add_argument("--corpus",type=Path,default=ROOT/"knowledge/static_rules.json")
    p.add_argument("--reviews",type=int,default=1,help="每航次最多比较多少组候选")
    args = p.parse_args()
    if args.episodes is None:
        args.episodes = 72 if args.mode == "evaluate" else 12
    scene = load_scene(args.scene)
    if args.stops and args.stops>len(scene["mission"]):
        p.error("场景中没有足够的站点")
    if args.episodes<1 or args.reviews<1:
        p.error("训练回合和评审批次必须为正")
    if args.feedback!="numeric" and args.mode!="train":
        p.error("评委用于训练")
    if args.instruction and args.stops:
        p.error("文字任务和固定站数只能选择一种")
    if args.retriever and args.feedback!="rag":
        p.error("--retriever 需要 --feedback rag")
    client = Client(ROOT/"API-Key.txt",args.model) if args.instruction or args.feedback!="numeric" else None
    manifest = scene["mission"][:args.stops]
    if args.instruction:
        manifest = parse_mission(client,args.instruction,{t["id"]:t["center"] for t in scene["turbines"]},scene["mission"])
    if args.mode == "evaluate":
        policy_path = args.policy or DEFAULT_POLICY
        policies = Policies.load(policy_path)
        start = 101 if args.seed is None else args.seed
        missions = [manifest] if args.stops or args.instruction else [manifest[:n] for n in range(1, len(manifest)+1)]
        report = evaluate(scene, policies, missions, range(start, start + args.episodes))
        report.update(policy=str(policy_path.resolve()), scene=str(args.scene.resolve()))
        out = args.output or ROOT/"outputs/evaluation"
        out.mkdir(parents=True, exist_ok=True)
        write_json(out/"metrics.json", report)
        print("航次 | 成功/总数 | 成功率 | 2 米净距违规率 | 平均最小净距 | 成功航次 C 平均用时")
        for group in report["by_mission"]:
            duration = group["mean_successful_c_voyage_time_s"]
            time_label = "无成功样本" if duration is None else f"{duration:.1f} s"
            print(f"{' → '.join(group['sites'])} | {group['successful_voyages']}/{group['voyages']} | "
                  f"{group['mission_success_pct']:.1f}% | {group['hull_clearance_violation_pct']:.1f}% | "
                  f"{group['mean_min_hull_gap_m']:.2f} m | {time_label}")
        print(out/"metrics.json")
        return 0
    if args.mode=="run":
        policies = Policies.load(args.policy or DEFAULT_POLICY)
        env = Simulation(scene,manifest,seed=args.seed)
        result = rollout(env,policies)
        result.update(policy=str(args.policy or DEFAULT_POLICY), updates=policies.updates, seed=args.seed)
        out = args.output or ROOT/"outputs/latest"
        save_replay(env,result,out)
        print(f"任务完成 {result['completed']}，船体最小净距 {env.min_gap:.2f} m，C 完成 {len(env.c.records)} 站。")
        print(out/"replay.html")
        return 0 if result["completed"] else 2

    policies = Policies.load(args.policy) if args.policy else Policies()
    retrieve = retriever(args.retriever,args.corpus) if args.feedback=="rag" else None
    judge = Judge(client,retrieve) if client else None
    if args.feedback=="numeric":
        judge = None
    out = args.output or ROOT/"outputs"/("training-"+args.feedback)
    out.mkdir(parents=True,exist_ok=True)
    history = []
    with (out/"reviews.jsonl").open("w",encoding="utf8") as log:
        def audit(row):
            log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            log.flush()
        for i in range(args.episodes):
            stops = manifest if args.stops or args.instruction else manifest[:1+i%len(manifest)]
            seed = (args.seed if args.seed is not None else 17)+i
            res, reviews = episode(scene,stops,policies,seed,.15/(1+i/args.episodes),judge,audit,args.reviews)
            history.append({"seed":seed,"feedback":args.feedback,"stops":[s["site"] for s in stops],
                            "completed":res["completed"],"failure":res["failure"],"time_s":res["time_s"],
                            "hull_clearance_violation":res["hull_clearance_violation"],
                            "observed_ship_contact":res["observed_ship_contact"],
                            "min_hull_gap_m":res["min_hull_gap_m"],"c_voyage_time_s":res["c_voyage_time_s"],
                            "reviews":len(reviews),"queries":sum(r["verdict"]["queried"] for r in reviews)})
            policies.save(out/"policy.json")
            write_json(out/"training.json",history)
            print(f"回合 {i+1}/{args.episodes}，完成 {res['completed']}，评委调用 {history[-1]['queries']}",flush=True)
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (APIError, ValueError, OSError, ImportError) as exc:
        sys.exit(str(exc))
