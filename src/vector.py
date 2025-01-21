from collections import namedtuple
import math

Point = namedtuple("Point", ["x", "y"])
Vector = namedtuple("Vector", ["x", "y"])


def from_points(a: Point, b: Point):
    x = b.x - a.x
    y = b.y - a.y
    return Vector(x, y)


def magnitude(v: Vector):
    return math.sqrt(math.pow(v.x, 2) + math.pow(v.y, 2))


def dot(v1: Vector, v2: Vector):
    return v1.x * v2.x + v1.y * v2.y


def angle_between(v1: Vector, v2: Vector):
    return (math.acos(dot(v1, v2) / (magnitude(v1) * magnitude(v2)))) * 180 / math.pi
