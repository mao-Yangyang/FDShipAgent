"""Effective survey coverage. Position progress never substitutes valid data."""
import math
from .control import angle_delta
from math import dist as distance


class CoverageLedger:
    def __init__(self, segments, quality, owner):
        self.owner, self.version = owner,1
        self.quality = quality
        self.segments = {}
        for segment in segments:
            item = dict(segment)
            item["length"] = distance(item["start"],item["end"])
            if item["length"] <= 0:
                raise ValueError("测段长度必须为正数。")
            item["covered"] = []
            self.segments[item["id"]] = item
        self.invalid_seconds = {}

    def projection(self, segment_id, position):
        s = self.segments[segment_id]
        a,b,length = s["start"],s["end"],s["length"]
        along = ((position[0]-a[0])*(b[0]-a[0])+(position[1]-a[1])*(b[1]-a[1]))/length
        cross = abs((position[0]-a[0])*(b[1]-a[1])-(position[1]-a[1])*(b[0]-a[0]))/length
        return along,cross

    def record(self, segment_id, before, after, sensor_active, dt):
        segment = self.segments[segment_id]
        p0,c0 = self.projection(segment_id,before["position"])
        p1,c1 = self.projection(segment_id,after["position"])
        if p1 <= 0 or p0 >= segment["length"] or p1 <= p0:
            return False
        desired_heading = math.atan2(segment["end"][1]-segment["start"][1],
                                     segment["end"][0]-segment["start"][0])
        q = self.quality
        reason = None
        if not sensor_active:
            reason = "sensor_inactive"
        elif min(before["speed"],after["speed"]) < q["min_speed"] or max(before["speed"],after["speed"]) > q["max_speed"]:
            reason = "speed_out_of_range"
        elif max(c0,c1) > q["cross_track_tolerance"]:
            reason = "cross_track_error"
        elif max(abs(angle_delta(state["heading"],desired_heading)) for state in (before,after)) > math.radians(q["heading_tolerance_deg"]):
            reason = "heading_error"
        if reason:
            self.invalid_seconds[reason] = self.invalid_seconds.get(reason,0)+dt
            return False
        begin,end = max(0,p0),min(segment["length"],p1)
        intervals = sorted(segment["covered"]+[[begin,end]])
        merged = []
        for start,finish in intervals:
            if merged and start <= merged[-1][1]+1e-7:
                merged[-1][1] = max(merged[-1][1],finish)
            else:
                merged.append([start,finish])
        segment["covered"] = merged
        return True

    def gaps(self, segment_id):
        segment = self.segments[segment_id]
        gaps, previous = [],0.0
        for start,end in segment["covered"]:
            if start-previous > 1e-7:
                gaps.append([previous,start])
            previous = end
        if segment["length"]-previous > 1e-7:
            gaps.append([previous,segment["length"]])
        return gaps

    def complete(self, segment_id=None):
        ids = [segment_id] if segment_id else self.segments
        return all(sum(end-start for start,end in self.gaps(sid)) <= self.quality["missing_tolerance_m"] for sid in ids)

    def snapshot(self):
        segments = []
        for sid,s in self.segments.items():
            segments.append({"id":sid,"start":list(s["start"]),"end":list(s["end"]),"length_m":s["length"],
                             "covered_intervals":[list(x) for x in s["covered"]],
                             "missing_intervals":self.gaps(sid),
                             "covered_m":sum(end-start for start,end in s["covered"]),"complete":self.complete(sid)})
        required = sum(s["length_m"] for s in segments)
        covered = sum(s["covered_m"] for s in segments)
        return {"task_id":"survey-"+self.owner,"owner":self.owner,"version":self.version,
                "required_m":required,"covered_m":covered,"missing_m":required-covered,
                "coverage_fraction":covered/required if required else 1,
                "complete":self.complete(),"segments":segments,"invalid_seconds":dict(self.invalid_seconds)}
