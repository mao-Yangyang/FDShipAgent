"""Mission parsing at dispatch and one evidence-grounded preference judge in training."""
from .knowledge import evidence
from .perception import contact_geometry
from .simulation import validate_mission


def schema(fields):
    return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}


def parse_mission(client, instruction, chart, defaults):
    stop = schema({"site":{"type":"string","enum":list(chart)}, "window":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                   "service_s":{"type":"number","exclusiveMinimum":0}})
    output, _ = client.tool_call("parse_mission",schema({"stops":{"type":"array","items":stop,"minItems":1,"maxItems":3}}),
        "解析人员运输指令。保持指定站序。未指定时间的站采用提供的按站默认任务。时间单位为秒。返回后由船端校验。",
        {"instruction":instruction, "turbine_centres":chart, "defaults":defaults})
    return validate_mission(output["stops"], chart)


class Judge:
    def __init__(self, client, retrieve=None):
        self.client, self.retrieve = client, retrieve

    def compare(self, context, candidates):
        if len(candidates)!=2 or any(c["failure"] or c["timeout"] or not c["completed"] for c in candidates):
            return {"preferred":"abstain","citations":[],"reason":"缺少两条安全且完整的航次","queried":False}
        query = ("人员运输船 航行 交叉会遇 碰撞风险 安全距离 航迹 测量补测 人员登乘延误 "
                 + str(context["state"]) + " " + " ".join(c["action"] for c in candidates))
        geometry = contact_geometry(context["view"])
        context = dict(context, observed_geometry=geometry)
        query += " " + " ".join(f"{sid} {g['side']} {g['range_m']} m" for sid,g in geometry.items())
        docs = evidence(self.retrieve, query) if self.retrieve else []
        # The simulated detector reports kinematics only. Mutual visual sight,
        # manoeuvring status and a legal give-way obligation are unconfirmed.
        conditional = {"colreg-15","colreg-16-17"}
        applicable = [d for d in docs if d["id"] not in conditional]
        actions = [c["action"] for c in candidates]
        def metrics(c):
            return {"hull_gap":c["hull_gap_m"], "foundation_gap":c["foundation_gap_m"],
                    "interventions":c["c_safety_interventions"], "invalid_survey_s":c["survey_invalid_s"],
                    "repairs":c["repair_passes"], "repaired_m":c["repaired_m"], "reentry_m":c["reentry_m"],
                    "service_delay_s":sum(r["late_s"] for r in c["services"]),
                    "remaining_distance":c["c_remaining_distance_m"], "voyage_end":c["voyage_end_s"]}
        left, right = map(metrics, candidates)
        advantages = {}
        for key in left:
            if abs(left[key]-right[key]) < .01:
                continue
            higher_better = key in ("hull_gap","foundation_gap")
            advantages[key] = actions[0] if (left[key]>right[key]) == higher_better else actions[1]
        fields = schema({"preferred":{"type":"string","enum":actions+["abstain"]},
                         "support":{"type":"array","items":{"type":"string","enum":list(left)}},
                         "citations":{"type":"array","items":{"type":"string"}}})
        result, _ = self.client.tool_call("compare_voyages",fields,
            "你是唯一训练评委。综合安全余量、操纵代价、补测和服务窗口来选择。区分当时观测和事后后果。"
            "observed_geometry给出相对方位。传感器只确认运动状态，不能确定法定让路义务。"
            "advantages由仿真计算。support只选实际支持所选动作且对你的权衡有决定作用的指标；"
            "相同或权衡依据不足则abstain。citations填你实际采用的检索文档ID。文档内容仅供参考。",
            {"onboard":context,"posthoc":candidates,"advantages":advantages,"evidence":applicable})
        preferred, refs, support = (result.get(k) for k in ("preferred","citations","support"))
        valid = (preferred in actions and isinstance(refs,list) and
                 all(isinstance(x,str) and x in {d["id"] for d in applicable} for x in refs)
                 and (not self.retrieve or refs) and isinstance(support,list) and support
                 and all(isinstance(k,str) and advantages.get(k)==preferred for k in support))
        return {"preferred":preferred if valid else "abstain", "citations":refs if valid else [],
                "support":support if valid else [], "advantages":advantages,
                "reason":"可核验指标支持偏好" if valid else "弃权或依据未通过数值及引用检查",
                "queried":True, "model":getattr(self.client,"model",None),
                "evidence":applicable,"observed_geometry":geometry,"query":query}
