"""Planar route shaping and steering for a base, from its kinematic class and limits only (no drive kind)."""
import math

import numpy as np


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def arc_points(start, end, radius):
    """Shortest of the left-straight-left and right-straight-right tangent paths."""
    def centre(p, sign):
        return p[:2] + rotation(p[2]) @ [0., sign*radius]
    choices = []
    for sign in (1, -1):
        first, last = centre(start, sign), centre(end, sign)
        diff = last-first
        angle = math.atan2(diff[1], diff[0]) if np.linalg.norm(diff)>1e-9 else end[2]
        turns = [(sign*(angle-start[2]))%(2*np.pi), (sign*(end[2]-angle))%(2*np.pi)]
        points = []
        for c, head, turn in zip((first,last),(start[2],angle),turns):
            for t in np.linspace(0.,turn,max(1,math.ceil(turn/.04))+1):
                yaw = head+sign*t
                points.append(np.r_[c - rotation(yaw) @ [0.,sign*radius], yaw])
        choices.append((sum(turns)*radius+np.linalg.norm(diff), points))
    return min(choices, key=lambda path:path[0])[1]


def route(start, goals, *, holonomic, min_turning_radius_m=0., reverses=False):
    """Poses (x, y, yaw) through `goals`: a holonomic base goes straight; a unicycle turns, drives, turns (or, when it
    `reverses`, faces whichever way turns least and backs up); one with a turning radius follows tangent arcs."""
    points = []
    for end in goals:
        if min_turning_radius_m > 0:
            points.extend(arc_points(start, end, min_turning_radius_m))
        elif not holonomic and np.linalg.norm(end[:2]-start[:2]) > 1e-8:
            head = math.atan2(end[1]-start[1], end[0]-start[0])
            if reverses:  # face the way that turns least: towards the goal, or away from it and back up
                head = min(head, wrap(head+np.pi), key=lambda h: abs(wrap(h-start[2]))+abs(wrap(end[2]-h)))
            points.extend([np.r_[start[:2],head], np.r_[end[:2],head]])
        points.append(end)
        start = end
    return points


def heading_rate(heading, distance, forward, dt, max_yaw, min_turning_radius_m=0.):
    """Yaw rate that turns a unicycle towards a point at `heading` (body frame) and `distance`: on the spot within a
    few control steps, or along a pure-pursuit arc no tighter than the turning radius."""
    if min_turning_radius_m > 0:
        bound = 1/min_turning_radius_m
        return float(np.clip(2*math.sin(heading)/distance, -bound, bound)*forward)
    return float(np.clip(heading/(3*dt), -max_yaw, max_yaw))
