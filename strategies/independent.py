"""Independent egocentric navigation. Units are quarter metres, +imag is initial right."""
import heapq
import json
import math
import os
import re
from collections import Counter, deque
from itertools import count

import numpy as np


class Strategy:
    requires_depth = True

    def reset(self):
        self.mode = os.getenv("REPAIR", "event")
        if self.mode not in ("event", "off", "periodic", "dense", "dense_off"):
            raise ValueError(self.mode)
        self.pos, self.face = 0j, 1+0j
        self.tick = 0
        self.visits = Counter()
        self.walls = Counter()
        self.free = set()
        self.closed = set()
        self.pending = set()
        self.views = set()
        self.points = deque(maxlen=60)
        self.plan = []
        self.goal = None
        self.scan = False
        self.recent = deque(maxlen=7)
        self.taboo = []
        self.last_query = -10

    def integrate(self, history):
        if not history:
            return
        last = history[-1]
        if last.feedback.status == "blocked":
            self.pending.add(self.pos + self.face)
        elif last.feedback.status == "ok":
            if last.action == "FORWARD":
                self.pos += self.face
                self.free.add(self.pos)
            elif last.action in ("LEFT", "RIGHT"):
                self.face *= 1j if last.action == "RIGHT" else -1j

    def project(self, depth):
        h, w = depth.shape
        self.focal = w / (2 * math.tan(math.radians(50)))
        self.cx, self.cy = w/2, h/2
        y, x = np.mgrid[h//2:h:5, 0:w:5]
        z = depth[y, x]
        down = z * (y - self.cy) / self.focal
        xy = self.pos + 4 * self.face * z * (1 + 1j * (x-self.cx)/self.focal)
        cells = np.rint(xy.real) + 1j*np.rint(xy.imag)
        mask = (z > 0.1) & (z < 5)
        self.walls.update(cells[mask & (down < 1.36)].tolist())
        self.free.update(cells[mask & (down > 1.48)].tolist())

    def detect(self, obs, client):
        name = re.split(" in the room", obs.instruction.split("to the ")[-1])[0]
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
        boxes = json.loads(client.generate(obs.rgb, name))
        self.last_query = self.tick
        for item in boxes:
            left, top, right, bottom = item["box"]
            u, v = (left+right)/2, (top+bottom)/2
            dx, dy = max(1, (right-left)*.18), max(1, (bottom-top)*.18)
            patch = obs.depth[int(v-dy):int(v+dy)+1, int(u-dx):int(u+dx)+1]
            good = patch[(patch > .05) & (patch < 8)]
            if not good.size:
                continue
            z = float(np.percentile(good, 40))
            point = self.pos + self.face * 4*z*(1 + 1j*(u-self.cx)/self.focal)
            self.points.append((point, item["score"], self.tick, self.pos))

    def estimate(self):
        best, goal, support, seen = 0, None, 0, -1
        for seed, _, _, _ in self.points:
            cluster = {}
            for point, score, frame, origin in self.points:
                if abs(point-seed) > 1.55 or self.tick-frame > 16:
                    continue
                weight = score * .93**(self.tick-frame)
                if origin not in cluster or cluster[origin][0] < weight:
                    cluster[origin] = weight, point, frame
            if not cluster:
                continue
            votes = sorted(cluster.values(), key=lambda x: -x[0])[:5]
            total = sum(x[0] for x in votes)
            center = sum(w*p for w,p,_ in votes)/total
            merit = total / len(votes)**.55
            if any(abs(center-p) < 1.8 and self.tick < until for p,until in self.taboo):
                merit *= .12
            if merit > best and (len(votes)>1 or merit >= .026):
                best, goal, support = merit, center, len(votes)
                seen = max(f for p,s,f,o in self.points if abs(p-center)<1.55)
        return goal, support, best, seen

    def route(self, target):
        serial = count()
        queue = [(0, next(serial), self.pos, self.face, [])]
        done = set()
        best = math.inf
        answer = ["RIGHT"]
        while queue:
            cost, _, cell, facing, path = heapq.heappop(queue)
            if (cell, facing) in done or cost > min(best, 28):
                continue
            done.add((cell, facing))
            if path:
                if target is None:
                    score = cost + 6*((cell, facing) in self.views) + 1.6*self.visits[cell]
                    score -= .6*(cell in self.free)
                else:
                    rel = (target-cell)/facing
                    score = cost + 3.5*max(0, abs(rel)-3.0) + 2*(rel.real < .65*abs(rel))
                    score += 2*((cell, facing) in self.views and abs(rel)<4)
                if score < best:
                    best, answer = score, path
            for turn, action in ((1j,"RIGHT"),(-1j,"LEFT")):
                heapq.heappush(queue,(cost+1,next(serial),cell,facing*turn,path+[action]))
            new = cell+facing
            if new in self.closed or abs(new-self.pos)>18:
                continue
            risk = 0 if new in self.free else min(6, self.walls[new]*.25)
            heapq.heappush(queue,(cost+1+risk,next(serial),new,facing,path+["FORWARD"]))
        return answer

    def act(self, observation, history, model_client):
        self.tick += 1
        self.integrate(history)
        view = self.pos, self.face
        self.recent.append(view)
        self.visits[self.pos] += 1
        hit = bool(history and history[-1].feedback.status == "blocked")
        loop = len(self.recent)==7 and len(set(self.recent))<=4
        repair = hit or loop
        if self.mode in ("off", "dense_off"):
            repair = False
        if self.mode == "periodic":
            repair = self.tick % 4 == 0
        old = self.plan[:]
        if repair:
            self.closed.update(self.pending)
            self.pending.clear()
            if loop and self.goal is not None and not hit:
                self.taboo.append((self.goal,self.tick+5))
            self.recent.clear()
        if view not in self.views:
            self.project(observation.depth)
        far = self.goal is not None and abs(self.goal-self.pos)>5
        skip = far and self.tick-self.last_query==1 and history and history[-1].action=="FORWARD"
        if self.mode.startswith("dense") or (view not in self.views and not skip):
            self.detect(observation, model_client)
        self.views.add(view)
        self.goal, n, strength, seen = self.estimate()
        distance = None if self.goal is None else abs(self.goal-self.pos)*.25
        if self.tick == 1:
            self.scan = bool(self.points) and self.goal is None
        if self.scan and self.tick <= 4 and strength < .085:
            self.plan = ["RIGHT"]
        elif distance is not None and distance <= .86 and n>=2 and strength>=.032 and self.tick-seen<=3:
            self.plan = ["STOP"]
        else:
            self.plan = self.route(self.goal)
        self.log = dict(mode=self.mode, prior_plan=old, blocked=hit, cycle=loop, trigger=repair,
                        closed=len(self.closed), plan=self.plan[:], distance=distance,
                        support=n, strength=strength, last_seen=seen)
        return self.plan.pop(0)

    def diagnostics(self):
        return self.log
