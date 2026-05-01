import math
from typing import Tuple


class Vector3D:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __add__(self, other: 'Vector3D') -> 'Vector3D':
        return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: 'Vector3D') -> 'Vector3D':
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> 'Vector3D':
        return Vector3D(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> 'Vector3D':
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> 'Vector3D':
        if scalar == 0:
            return Vector3D(0, 0, 0)
        return Vector3D(self.x / scalar, self.y / scalar, self.z / scalar)

    def __neg__(self) -> 'Vector3D':
        return Vector3D(-self.x, -self.y, -self.z)

    def __eq__(self, other: 'Vector3D') -> bool:
        return (abs(self.x - other.x) < 1e-9 and
                abs(self.y - other.y) < 1e-9 and
                abs(self.z - other.z) < 1e-9)

    def __repr__(self) -> str:
        return f"Vector3D({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"

    def magnitude(self) -> float:
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)

    def magnitude_squared(self) -> float:
        return self.x ** 2 + self.y ** 2 + self.z ** 2

    def normalized(self) -> 'Vector3D':
        mag = self.magnitude()
        if mag < 1e-9:
            return Vector3D(0, 0, 0)
        return self / mag

    def normalize(self):
        mag = self.magnitude()
        if mag < 1e-9:
            return
        self.x /= mag
        self.y /= mag
        self.z /= mag

    def dot(self, other: 'Vector3D') -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: 'Vector3D') -> 'Vector3D':
        return Vector3D(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x
        )

    def distance_to(self, other: 'Vector3D') -> float:
        return (self - other).magnitude()

    def distance_squared_to(self, other: 'Vector3D') -> float:
        return (self - other).magnitude_squared()

    def lerp(self, other: 'Vector3D', t: float) -> 'Vector3D':
        return Vector3D(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
            self.z + (other.z - self.z) * t
        )

    def project_to_2d(self, screen_width: float = 1.0, screen_height: float = 1.0,
                       perspective: float = 1.0) -> Tuple[float, float]:
        if perspective < 1e-9:
            return (self.x, self.y)
        
        scale = perspective / (perspective + self.z)
        return (self.x * scale, self.y * scale)

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def to_int_tuple(self) -> Tuple[int, int, int]:
        return (int(self.x), int(self.y), int(self.z))

    @staticmethod
    def zero() -> 'Vector3D':
        return Vector3D(0, 0, 0)

    @staticmethod
    def one() -> 'Vector3D':
        return Vector3D(1, 1, 1)

    @staticmethod
    def up() -> 'Vector3D':
        return Vector3D(0, -1, 0)

    @staticmethod
    def down() -> 'Vector3D':
        return Vector3D(0, 1, 0)

    @staticmethod
    def left() -> 'Vector3D':
        return Vector3D(-1, 0, 0)

    @staticmethod
    def right() -> 'Vector3D':
        return Vector3D(1, 0, 0)

    @staticmethod
    def forward() -> 'Vector3D':
        return Vector3D(0, 0, 1)

    @staticmethod
    def back() -> 'Vector3D':
        return Vector3D(0, 0, -1)
