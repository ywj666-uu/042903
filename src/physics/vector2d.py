import math
from typing import Tuple, Union


class Vector2D:
    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = float(x)
        self.y = float(y)

    def __add__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> 'Vector2D':
        return Vector2D(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> 'Vector2D':
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> 'Vector2D':
        if scalar == 0:
            return Vector2D(0, 0)
        return Vector2D(self.x / scalar, self.y / scalar)

    def __neg__(self) -> 'Vector2D':
        return Vector2D(-self.x, -self.y)

    def __eq__(self, other: 'Vector2D') -> bool:
        return abs(self.x - other.x) < 1e-9 and abs(self.y - other.y) < 1e-9

    def __repr__(self) -> str:
        return f"Vector2D({self.x:.3f}, {self.y:.3f})"

    def magnitude(self) -> float:
        return math.sqrt(self.x ** 2 + self.y ** 2)

    def magnitude_squared(self) -> float:
        return self.x ** 2 + self.y ** 2

    def normalized(self) -> 'Vector2D':
        mag = self.magnitude()
        if mag < 1e-9:
            return Vector2D(0, 0)
        return self / mag

    def normalize(self):
        mag = self.magnitude()
        if mag < 1e-9:
            return
        self.x /= mag
        self.y /= mag

    def dot(self, other: 'Vector2D') -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: 'Vector2D') -> float:
        return self.x * other.y - self.y * other.x

    def angle(self) -> float:
        return math.atan2(self.y, self.x)

    def angle_degrees(self) -> float:
        return math.degrees(self.angle())

    def rotate(self, angle: float) -> 'Vector2D':
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        return Vector2D(
            self.x * cos_a - self.y * sin_a,
            self.x * sin_a + self.y * cos_a
        )

    def rotate_degrees(self, angle: float) -> 'Vector2D':
        return self.rotate(math.radians(angle))

    def distance_to(self, other: 'Vector2D') -> float:
        return (self - other).magnitude()

    def distance_squared_to(self, other: 'Vector2D') -> float:
        return (self - other).magnitude_squared()

    def lerp(self, other: 'Vector2D', t: float) -> 'Vector2D':
        return Vector2D(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t
        )

    def clamp(self, min_x: float, max_x: float, min_y: float, max_y: float) -> 'Vector2D':
        return Vector2D(
            max(min_x, min(max_x, self.x)),
            max(min_y, min(max_y, self.y))
        )

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def to_int_tuple(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))

    @staticmethod
    def from_angle(angle: float, magnitude: float = 1.0) -> 'Vector2D':
        return Vector2D(
            math.cos(angle) * magnitude,
            math.sin(angle) * magnitude
        )

    @staticmethod
    def from_angle_degrees(angle: float, magnitude: float = 1.0) -> 'Vector2D':
        return Vector2D.from_angle(math.radians(angle), magnitude)

    @staticmethod
    def zero() -> 'Vector2D':
        return Vector2D(0, 0)

    @staticmethod
    def one() -> 'Vector2D':
        return Vector2D(1, 1)

    @staticmethod
    def up() -> 'Vector2D':
        return Vector2D(0, -1)

    @staticmethod
    def down() -> 'Vector2D':
        return Vector2D(0, 1)

    @staticmethod
    def left() -> 'Vector2D':
        return Vector2D(-1, 0)

    @staticmethod
    def right() -> 'Vector2D':
        return Vector2D(1, 0)
