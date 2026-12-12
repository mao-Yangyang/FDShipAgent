"""A* over a visibility graph, with conservative static-obstacle clearance."""
import heapq
import math


def offset_point(point, heading, length):
    return (point[0] + length * math.cos(heading), point[1] + length * math.sin(heading))


class TurnPath:
    """Forward circular arcs joined by a common tangent, ending on the requested heading."""

    def __init__(self, points):
        self.points = points
        self.index = 0

    @classmethod
    def connect(cls, start, heading, end, arrival, radius, clear):
        best = None
        best_length = math.inf
        for first in (-1, 1):
            c0 = offset_point(start, heading + first * math.pi/2, radius)
            for last in (-1, 1):
                c1 = offset_point(end, arrival + last * math.pi/2, radius)
                dx, dy = c1[0]-c0[0], c1[1]-c0[1]
                d = math.hypot(dx, dy)
                side = (last-first)*radius
                if d < abs(side) or d < 1e-8:
                    continue
                tangent = math.atan2(dy, dx) - math.asin(side/d)
                turns = [(first*(tangent-heading)) % math.tau, (last*(arrival-tangent)) % math.tau]
                line = math.sqrt(max(0, d*d-side*side))
                length = radius*sum(turns) + line
                if length >= best_length:
                    continue
                points = [tuple(start)]
                for center, h, sign, sweep in zip((c0,c1), (heading,tangent), (first,last), turns):
                    count = max(1, math.ceil(sweep*radius/2))
                    for i in range(count+1):
                        angle = h + sign*(sweep*i/count-math.pi/2)
                        point = offset_point(center, angle, radius)
                        if math.dist(points[-1], point) > 1e-7:
                            points.append(point)
                if all(clear(a,b) for a,b in zip(points,points[1:])):
                    best, best_length = points, length
        return cls(best) if best else None

    def lookahead(self, position, length):
        """Advance by projection along the current leg; preserve ordering on loops."""
        while self.index < len(self.points)-1:
            a, b = self.points[self.index:self.index+2]
            dx, dy = b[0]-a[0], b[1]-a[1]
            leg = math.hypot(dx,dy)
            along = ((position[0]-a[0])*dx + (position[1]-a[1])*dy)/leg
            if along >= leg or math.dist(position,b) < .45:
                self.index += 1
                continue
            at = max(0,along) + length
            for j in range(self.index,len(self.points)-1):
                a,b = self.points[j:j+2]
                leg = math.dist(a,b)
                if at <= leg:
                    return tuple(x+(y-x)*at/leg for x,y in zip(a,b))
                at -= leg
            break
        return self.points[-1]


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0 if length2 == 0 else max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length2))
    return distance(p, (a[0]+t*dx, a[1]+t*dy))


class Planner:
    """Reference corridors computed from public turbine centres only."""
    def __init__(self, chart, clearance=35):
        self.circles = [(center, clearance) for center in chart.values()]

    def clear(self, a, b):
        return all(point_segment_distance(center, a, b) > radius for center, radius in self.circles)

    def validate(self, route):
        if len(route) < 2 or not all(self.clear(a, b) for a, b in zip(route, route[1:])):
            raise ValueError("任务路线穿越固定障碍或越界。")

    def route(self, start, goal):
        if not self.clear(start, start) or not self.clear(goal, goal):
            raise ValueError("起点或终点位于固定障碍安全范围内。")
        if self.clear(start, goal):
            return [list(start), list(goal)]
        nodes = [tuple(start), tuple(goal)]
        for center, radius in self.circles:
            r = radius / math.cos(math.pi/16) + 0.5
            for i in range(16):
                angle = i * math.tau/16
                nodes.append((center[0]+r*math.cos(angle), center[1]+r*math.sin(angle)))
        queue = [(distance(start, goal), 0.0, 0)]
        costs, parents = {0: 0.0}, {}
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current == 1:
                indices = [1]
                while indices[-1] != 0:
                    indices.append(parents[indices[-1]])
                path = [list(nodes[i]) for i in reversed(indices)]
                self.validate(path)
                return path
            for nxt, point in enumerate(nodes):
                if nxt == current:
                    continue
                new_cost = cost + distance(nodes[current], point)
                if new_cost >= costs.get(nxt, math.inf) or not self.clear(nodes[current], point):
                    continue
                costs[nxt], parents[nxt] = new_cost, current
                heapq.heappush(queue, (new_cost+distance(point, goal), new_cost, nxt))
        raise ValueError("找不到可行的固定障碍绕行路线。")
