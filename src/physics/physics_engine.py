import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import copy


class BodyType(Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"
    KINEMATIC = "kinematic"


class ShapeType(Enum):
    SPHERE = "sphere"
    BOX = "box"
    CYLINDER = "cylinder"
    PLANE = "plane"
    CAPSULE = "capsule"


class MaterialType(Enum):
    STEEL = "steel"
    RUBBER = "rubber"
    WOOD = "wood"
    PLASTIC = "plastic"
    GLASS = "glass"


@dataclass
class MaterialProperties:
    density: float = 7850.0
    restitution: float = 0.3
    static_friction: float = 0.5
    dynamic_friction: float = 0.3
    restitution_threshold: float = 1.0
    
    @classmethod
    def from_type(cls, material_type: MaterialType) -> 'MaterialProperties':
        presets = {
            MaterialType.STEEL: cls(
                density=7850.0,
                restitution=0.3,
                static_friction=0.5,
                dynamic_friction=0.3
            ),
            MaterialType.RUBBER: cls(
                density=1100.0,
                restitution=0.8,
                static_friction=0.9,
                dynamic_friction=0.7
            ),
            MaterialType.WOOD: cls(
                density=700.0,
                restitution=0.4,
                static_friction=0.6,
                dynamic_friction=0.4
            ),
            MaterialType.PLASTIC: cls(
                density=1200.0,
                restitution=0.5,
                static_friction=0.4,
                dynamic_friction=0.25
            ),
            MaterialType.GLASS: cls(
                density=2500.0,
                restitution=0.6,
                static_friction=0.3,
                dynamic_friction=0.2
            )
        }
        return presets.get(material_type, cls())


@dataclass
class CollisionShape:
    shape_type: ShapeType = ShapeType.BOX
    
    radius: float = 0.1
    
    half_extents: np.ndarray = field(
        default_factory=lambda: np.array([0.1, 0.1, 0.1])
    )
    
    local_position: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )
    
    local_rotation: np.ndarray = field(
        default_factory=lambda: np.eye(3)
    )
    
    material: MaterialProperties = field(default_factory=MaterialProperties)
    
    is_sensor_only: bool = False


@dataclass
class RigidBody:
    body_id: int = 0
    
    name: str = ""
    
    body_type: BodyType = BodyType.DYNAMIC
    
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    linear_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    mass: float = 1.0
    inertia_tensor: np.ndarray = field(
        default_factory=lambda: np.eye(3)
    )
    inverse_inertia: np.ndarray = field(
        default_factory=lambda: np.eye(3)
    )
    
    shapes: List[CollisionShape] = field(default_factory=list)
    
    is_sleeping: bool = False
    sleep_threshold: float = 0.01
    
    external_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    external_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    contact_forces: List[np.ndarray] = field(default_factory=list)
    contact_torques: List[np.ndarray] = field(default_factory=list)
    
    user_data: Dict[str, Any] = field(default_factory=dict)
    
    def add_force(self, force: np.ndarray, point: Optional[np.ndarray] = None):
        if self.body_type != BodyType.DYNAMIC:
            return
            
        self.external_force += force
        
        if point is not None:
            r = point - self.position
            torque = np.cross(r, force)
            self.external_torque += torque
            
    def add_torque(self, torque: np.ndarray):
        if self.body_type != BodyType.DYNAMIC:
            return
        self.external_torque += torque
        
    def clear_forces(self):
        self.external_force.fill(0.0)
        self.external_torque.fill(0.0)
        self.contact_forces.clear()
        self.contact_torques.clear()
        
    def get_world_transform(self) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.position
        return transform
        
    def set_world_transform(self, transform: np.ndarray):
        self.rotation = transform[:3, :3]
        self.position = transform[:3, 3]
        
    def velocity_at_point(self, point: np.ndarray) -> np.ndarray:
        r = point - self.position
        return self.linear_velocity + np.cross(self.angular_velocity, r)
        
    def compute_inertia(self):
        if self.body_type == BodyType.STATIC:
            self.inertia_tensor = np.eye(3) * 1e10
            self.inverse_inertia = np.zeros((3, 3))
            return
            
        total_inertia = np.zeros((3, 3))
        total_mass = 0.0
        
        for shape in self.shapes:
            if shape.shape_type == ShapeType.SPHERE:
                mass = 0.4 * shape.radius**2
                inertia = np.eye(3) * mass
            elif shape.shape_type == ShapeType.BOX:
                hx, hy, hz = shape.half_extents
                mass_factor = 1.0 / 12.0
                inertia = np.diag([
                    hy**2 + hz**2,
                    hx**2 + hz**2,
                    hx**2 + hy**2
                ]) * mass_factor
            elif shape.shape_type == ShapeType.CYLINDER:
                r = shape.radius
                h = shape.half_extents[2] * 2
                mass_factor = 1.0 / 12.0
                inertia = np.diag([
                    r**2 + (h**2) / 12.0,
                    r**2 + (h**2) / 12.0,
                    0.5 * r**2
                ])
            else:
                inertia = np.eye(3) * 0.1
                
            volume = self._compute_shape_volume(shape)
            mass = volume * shape.material.density
            
            total_mass += mass
            total_inertia += inertia * mass
            
        if total_mass > 0:
            self.mass = total_mass
            self.inertia_tensor = total_inertia / total_mass
            self.inverse_inertia = np.linalg.inv(self.inertia_tensor + 1e-6 * np.eye(3))
            
    def _compute_shape_volume(self, shape: CollisionShape) -> float:
        if shape.shape_type == ShapeType.SPHERE:
            return (4.0 / 3.0) * np.pi * (shape.radius ** 3)
        elif shape.shape_type == ShapeType.BOX:
            return 8.0 * np.prod(shape.half_extents)
        elif shape.shape_type == ShapeType.CYLINDER:
            return np.pi * (shape.radius ** 2) * (2 * shape.half_extents[2])
        elif shape.shape_type == ShapeType.CAPSULE:
            sphere_vol = (4.0 / 3.0) * np.pi * (shape.radius ** 3)
            cyl_vol = np.pi * (shape.radius ** 2) * (2 * shape.half_extents[2])
            return sphere_vol + cyl_vol
        else:
            return 1.0


@dataclass
class ContactPoint:
    body_a: int = -1
    body_b: int = -1
    
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    penetration: float = 0.0
    
    normal_force: float = 0.0
    friction_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    tangent1: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tangent2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    material_a: MaterialProperties = field(default_factory=MaterialProperties)
    material_b: MaterialProperties = field(default_factory=MaterialProperties)
    
    is_sensor_contact: bool = False
    
    restitution_velocity: float = 0.0
    
    def combined_friction(self) -> Tuple[float, float]:
        return (
            np.sqrt(self.material_a.static_friction * self.material_b.static_friction),
            np.sqrt(self.material_a.dynamic_friction * self.material_b.dynamic_friction)
        )
        
    def combined_restitution(self) -> float:
        return np.sqrt(self.material_a.restitution * self.material_b.restitution)


@dataclass
class JointType(Enum):
    FIXED = "fixed"
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"
    BALL = "ball"
    HINGE = "hinge"


@dataclass
class Joint:
    joint_id: int = 0
    joint_type: JointType = JointType.REVOLUTE
    
    body_a: int = -1
    body_b: int = -1
    
    anchor_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    anchor_b: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    axis_a: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    axis_b: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    
    lower_limit: float = -np.inf
    upper_limit: float = np.inf
    
    limit_softness: float = 0.0
    
    motor_enabled: bool = False
    motor_target_velocity: float = 0.0
    motor_max_torque: float = 0.0
    
    damping: float = 0.0
    stiffness: float = 0.0


class PhysicsWorld:
    def __init__(
        self,
        gravity: np.ndarray = np.array([0.0, -9.81, 0.0]),
        time_step: float = 0.01
    ):
        self.gravity = gravity.copy()
        self._time_step = time_step
        
        self._bodies: Dict[int, RigidBody] = {}
        self._joints: Dict[int, Joint] = {}
        self._contacts: List[ContactPoint] = []
        
        self._next_body_id = 1
        self._next_joint_id = 1
        
        self._collision_enabled: bool = True
        self._solver_iterations: int = 10
        
        self._contact_listeners: List[Callable] = []
        
    @property
    def time_step(self) -> float:
        return self._time_step
        
    def set_time_step(self, dt: float):
        self._time_step = dt
        
    def create_rigid_body(
        self,
        name: str = "",
        body_type: BodyType = BodyType.DYNAMIC,
        position: np.ndarray = None,
        rotation: np.ndarray = None
    ) -> RigidBody:
        body = RigidBody(
            body_id=self._next_body_id,
            name=name,
            body_type=body_type
        )
        
        if position is not None:
            body.position = position.copy()
        if rotation is not None:
            body.rotation = rotation.copy()
            
        self._bodies[body.body_id] = body
        self._next_body_id += 1
        
        return body
        
    def create_sphere(
        self,
        name: str = "",
        radius: float = 0.1,
        position: np.ndarray = None,
        body_type: BodyType = BodyType.DYNAMIC,
        material: MaterialProperties = None
    ) -> RigidBody:
        body = self.create_rigid_body(name, body_type, position)
        
        if material is None:
            material = MaterialProperties()
            
        shape = CollisionShape(
            shape_type=ShapeType.SPHERE,
            radius=radius,
            material=material
        )
        
        body.shapes.append(shape)
        body.compute_inertia()
        
        return body
        
    def create_box(
        self,
        name: str = "",
        half_extents: np.ndarray = None,
        position: np.ndarray = None,
        body_type: BodyType = BodyType.DYNAMIC,
        material: MaterialProperties = None
    ) -> RigidBody:
        if half_extents is None:
            half_extents = np.array([0.1, 0.1, 0.1])
            
        body = self.create_rigid_body(name, body_type, position)
        
        if material is None:
            material = MaterialProperties()
            
        shape = CollisionShape(
            shape_type=ShapeType.BOX,
            half_extents=half_extents.copy(),
            material=material
        )
        
        body.shapes.append(shape)
        body.compute_inertia()
        
        return body
        
    def create_cylinder(
        self,
        name: str = "",
        radius: float = 0.1,
        height: float = 0.2,
        position: np.ndarray = None,
        body_type: BodyType = BodyType.DYNAMIC,
        material: MaterialProperties = None
    ) -> RigidBody:
        body = self.create_rigid_body(name, body_type, position)
        
        if material is None:
            material = MaterialProperties()
            
        shape = CollisionShape(
            shape_type=ShapeType.CYLINDER,
            radius=radius,
            half_extents=np.array([radius, radius, height / 2.0]),
            material=material
        )
        
        body.shapes.append(shape)
        body.compute_inertia()
        
        return body
        
    def create_plane(
        self,
        name: str = "",
        normal: np.ndarray = None,
        offset: float = 0.0,
        material: MaterialProperties = None
    ) -> RigidBody:
        if normal is None:
            normal = np.array([0.0, 1.0, 0.0])
        normal = normal / np.linalg.norm(normal)
        
        position = normal * offset
        
        body = self.create_rigid_body(name, BodyType.STATIC, position)
        
        rotation = self._rotation_from_normal(normal)
        body.rotation = rotation
        
        if material is None:
            material = MaterialProperties()
            
        shape = CollisionShape(
            shape_type=ShapeType.PLANE,
            material=material
        )
        
        body.shapes.append(shape)
        body.compute_inertia()
        
        return body
        
    def _rotation_from_normal(self, normal: np.ndarray) -> np.ndarray:
        up = np.array([0.0, 1.0, 0.0])
        normal = normal / np.linalg.norm(normal)
        
        dot = np.dot(up, normal)
        
        if abs(dot - 1.0) < 1e-6:
            return np.eye(3)
        elif abs(dot + 1.0) < 1e-6:
            return np.diag([1.0, -1.0, 1.0)
            
        axis = np.cross(up, normal)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(dot)
        
        c = np.cos(angle)
        s = np.sin(angle)
        t = 1 - c
        
        x, y, z = axis
        
        return np.array([
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c]
        ])
        
    def remove_body(self, body_id: int):
        if body_id in self._bodies:
            del self._bodies[body_id]
            
        joints_to_remove = [
            jid for jid, joint in self._joints.items()
            if joint.body_a == body_id or joint.body_b == body_id
        ]
        for jid in joints_to_remove:
            del self._joints[jid]
            
    def create_joint(
        self,
        joint_type: JointType,
        body_a: int,
        body_b: int,
        anchor: np.ndarray,
        axis: np.ndarray = None
    ) -> Joint:
        if axis is None:
            axis = np.array([0.0, 0.0, 1.0])
        axis = axis / np.linalg.norm(axis)
        
        body_a_obj = self._bodies.get(body_a)
        body_b_obj = self._bodies.get(body_b)
        
        anchor_a = anchor.copy()
        anchor_b = anchor.copy()
        
        if body_a_obj is not None:
            anchor_a = anchor - body_a_obj.position
        if body_b_obj is not None:
            anchor_b = anchor - body_b_obj.position
            
        joint = Joint(
            joint_id=self._next_joint_id,
            joint_type=joint_type,
            body_a=body_a,
            body_b=body_b,
            anchor_a=anchor_a,
            anchor_b=anchor_b,
            axis_a=axis.copy(),
            axis_b=axis.copy()
        )
        
        self._joints[joint.joint_id] = joint
        self._next_joint_id += 1
        
        return joint
        
    def remove_joint(self, joint_id: int):
        if joint_id in self._joints:
            del self._joints[joint_id]
            
    def get_body(self, body_id: int) -> Optional[RigidBody]:
        return self._bodies.get(body_id)
        
    def get_joint(self, joint_id: int) -> Optional[Joint]:
        return self._joints.get(joint_id)
        
    def _detect_collisions(self):
        self._contacts = []
        
        body_list = list(self._bodies.values())
        
        for i in range(len(body_list)):
            for j in range(i + 1, len(body_list)):
                body_a = body_list[i]
                body_b = body_list[j]
                
                if body_a.body_type == BodyType.STATIC and body_b.body_type == BodyType.STATIC:
                    continue
                    
                for shape_a in body_a.shapes:
                    for shape_b in body_b.shapes:
                        contacts = self._check_collision(
                            body_a, body_b, shape_a, shape_b
                        )
                        
                        for contact in contacts:
                            self._contacts.append(contact)
                            
    def _check_collision(
        self,
        body_a: RigidBody,
        body_b: RigidBody,
        shape_a: CollisionShape,
        shape_b: CollisionShape
    ) -> List[ContactPoint]:
        contacts = []
        
        pos_a = body_a.position + body_a.rotation @ shape_a.local_position
        pos_b = body_b.position + body_b.rotation @ shape_b.local_position
        
        if shape_a.shape_type == ShapeType.SPHERE and shape_b.shape_type == ShapeType.SPHERE:
            delta = pos_b - pos_a
            distance = np.linalg.norm(delta)
            
            if distance < shape_a.radius + shape_b.radius and distance > 1e-6:
                normal = delta / distance
                penetration = shape_a.radius + shape_b.radius - distance
                contact_pos = pos_a + normal * (shape_a.radius - penetration / 2.0)
                
                contact = ContactPoint(
                    body_a=body_a.body_id,
                    body_b=body_b.body_id,
                    position=contact_pos.copy(),
                    normal=normal.copy(),
                    penetration=penetration,
                    material_a=shape_a.material,
                    material_b=shape_b.material,
                    is_sensor_contact=shape_a.is_sensor_only or shape_b.is_sensor_only
                )
                contacts.append(contact)
                
        elif shape_a.shape_type == ShapeType.SPHERE and shape_b.shape_type == ShapeType.PLANE:
            normal = body_b.rotation[:, 1]
            to_sphere = pos_a - body_b.position
            distance = np.dot(to_sphere, normal)
            
            if distance < shape_a.radius:
                penetration = shape_a.radius - distance
                contact_pos = pos_a - normal * (penetration + distance)
                
                contact = ContactPoint(
                    body_a=body_b.body_id,
                    body_b=body_a.body_id,
                    position=contact_pos.copy(),
                    normal=(-normal).copy(),
                    penetration=penetration,
                    material_a=shape_b.material,
                    material_b=shape_a.material
                )
                contacts.append(contact)
                
        elif shape_a.shape_type == ShapeType.BOX and shape_b.shape_type == ShapeType.SPHERE:
            delta = pos_b - pos_a
            box_rot = body_a.rotation @ shape_a.local_rotation
            
            local_delta = box_rot.T @ delta
            
            clamped = np.clip(local_delta, -shape_a.half_extents, shape_a.half_extents)
            closest = pos_a + box_rot @ clamped
            
            to_closest = pos_b - closest
            dist_sq = np.sum(to_closest ** 2)
            
            if dist_sq < shape_b.radius ** 2 and dist_sq > 1e-6:
                distance = np.sqrt(dist_sq)
                normal = to_closest / distance
                penetration = shape_b.radius - distance
                
                contact = ContactPoint(
                    body_a=body_a.body_id,
                    body_b=body_b.body_id,
                    position=closest.copy(),
                    normal=normal.copy(),
                    penetration=penetration,
                    material_a=shape_a.material,
                    material_b=shape_b.material
                )
                contacts.append(contact)
                
        return contacts
        
    def _solve_constraints(self, dt: float):
        for _ in range(self._solver_iterations):
            self._solve_contacts(dt)
            self._solve_joints(dt)
            
    def _solve_contacts(self, dt: float):
        for contact in self._contacts:
            if contact.is_sensor_contact:
                continue
                
            body_a = self._bodies.get(contact.body_a)
            body_b = self._bodies.get(contact.body_b)
            
            if body_a is None or body_b is None:
                continue
                
            vel_a = np.zeros(3)
            vel_b = np.zeros(3)
            
            if body_a.body_type == BodyType.DYNAMIC:
                vel_a = body_a.velocity_at_point(contact.position)
            if body_b.body_type == BodyType.DYNAMIC:
                vel_b = body_b.velocity_at_point(contact.position)
                
            rel_vel = vel_b - vel_a
            normal_vel = np.dot(rel_vel, contact.normal)
            
            restitution = contact.combined_restitution()
            static_friction, dynamic_friction = contact.combined_friction()
            
            if normal_vel > contact.material_a.restitution_threshold:
                restitution_impulse = -(1.0 + restitution) * normal_vel
            else:
                restitution_impulse = -normal_vel
                
            baumgarte = 0.2 * contact.penetration / dt if contact.penetration > 0 else 0.0
            
            r_a = contact.position - body_a.position
            r_b = contact.position - body_b.position
            
            inv_mass_a = 1.0 / body_a.mass if body_a.body_type == BodyType.DYNAMIC else 0.0
            inv_mass_b = 1.0 / body_b.mass if body_b.body_type == BodyType.DYNAMIC else 0.0
            
            inv_I_a = body_a.inverse_inertia if body_a.body_type == BodyType.DYNAMIC else np.zeros((3, 3))
            inv_I_b = body_b.inverse_inertia if body_b.body_type == BodyType.DYNAMIC else np.zeros((3, 3))
            
            k = inv_mass_a + inv_mass_b
            
            rxa = np.cross(r_a, contact.normal)
            rxb = np.cross(r_b, contact.normal)
            
            k += np.dot(rxa, inv_I_a @ rxa) + np.dot(rxb, inv_I_b @ rxb)
            
            if k < 1e-6:
                continue
                
            normal_impulse = (restitution_impulse + baumgarte) / k
            normal_impulse = max(0.0, normal_impulse)
            
            if body_a.body_type == BodyType.DYNAMIC:
                body_a.linear_velocity -= contact.normal * normal_impulse * inv_mass_a
                body_a.angular_velocity -= np.cross(r_a, contact.normal * normal_impulse) @ inv_I_a
                
            if body_b.body_type == BodyType.DYNAMIC:
                body_b.linear_velocity += contact.normal * normal_impulse * inv_mass_b
                body_b.angular_velocity += np.cross(r_b, contact.normal * normal_impulse) @ inv_I_b
                
            contact.normal_force = normal_impulse / dt if dt > 0 else 0.0
            
            tangent_vel = rel_vel - normal_vel * contact.normal
            tangent_speed = np.linalg.norm(tangent_vel)
            
            if tangent_speed > 1e-6:
                tangent_dir = tangent_vel / tangent_speed
                
                frict_impulse = tangent_speed / k
                
                max_frict_impulse = normal_impulse * dynamic_friction
                
                if frict_impulse > max_frict_impulse:
                    frict_impulse = max_frict_impulse
                    
                if body_a.body_type == BodyType.DYNAMIC:
                    body_a.linear_velocity -= tangent_dir * frict_impulse * inv_mass_a
                    body_a.angular_velocity -= np.cross(r_a, tangent_dir * frict_impulse) @ inv_I_a
                    
                if body_b.body_type == BodyType.DYNAMIC:
                    body_b.linear_velocity += tangent_dir * frict_impulse * inv_mass_b
                    body_b.angular_velocity += np.cross(r_b, tangent_dir * frict_impulse) @ inv_I_b
                    
                contact.friction_force = tangent_dir * frict_impulse / dt if dt > 0 else np.zeros(3)
                
    def _solve_joints(self, dt: float):
        for joint in self._joints.values():
            body_a = self._bodies.get(joint.body_a)
            body_b = self._bodies.get(joint.body_b)
            
            if body_a is None and body_b is None:
                continue
                
            if joint.motor_enabled and joint.joint_type == JointType.REVOLUTE:
                if body_a is not None:
                    world_axis = body_a.rotation @ joint.axis_a
                elif body_b is not None:
                    world_axis = body_b.rotation @ joint.axis_b
                else:
                    world_axis = np.array([0.0, 0.0, 1.0])
                    
                current_angular_vel = 0.0
                if body_b is not None and body_b.body_type == BodyType.DYNAMIC:
                    current_angular_vel = np.dot(body_b.angular_velocity, world_axis)
                    
                vel_error = joint.motor_target_velocity - current_angular_vel
                torque = vel_error * 100.0
                torque = np.clip(torque, -joint.motor_max_torque, joint.motor_max_torque)
                
                if body_b is not None and body_b.body_type == BodyType.DYNAMIC:
                    body_b.add_torque(world_axis * torque)
                    
    def _integrate(self, dt: float):
        for body in self._bodies.values():
            if body.body_type != BodyType.DYNAMIC:
                continue
                
            if body.is_sleeping:
                continue
                
            body.linear_acceleration = self.gravity + body.external_force / body.mass
            
            body.angular_acceleration = body.inverse_inertia @ (
                body.external_torque - np.cross(body.angular_velocity, body.inertia_tensor @ body.angular_velocity)
            )
            
            body.linear_velocity += body.linear_acceleration * dt
            body.angular_velocity += body.angular_acceleration * dt
            
            damping = 0.999
            body.linear_velocity *= damping
            body.angular_velocity *= damping
            
            body.position += body.linear_velocity * dt
            
            angle_axis = body.angular_velocity * dt
            angle = np.linalg.norm(angle_axis)
            
            if angle > 1e-6:
                axis = angle_axis / angle
                c = np.cos(angle * 0.5)
                s = np.sin(angle * 0.5)
                t = 1 - c
                
                x, y, z = axis
                
                delta_rot = np.array([
                    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                    [t * x * z - s * y, t * y * z + s * x, t * z * z + c]
                ])
                
                body.rotation = delta_rot @ body.rotation
                
            body.clear_forces()
            
            speed = np.linalg.norm(body.linear_velocity)
            angular_speed = np.linalg.norm(body.angular_velocity)
            
            if speed < body.sleep_threshold and angular_speed < body.sleep_threshold:
                body.is_sleeping = True
                
    def step(self, dt: float = None):
        if dt is None:
            dt = self._time_step
            
        if dt <= 0:
            return
            
        if self._collision_enabled:
            self._detect_collisions()
            
            for listener in self._contact_listeners:
                try:
                    listener(self._contacts)
                except Exception:
                    pass
                    
            self._solve_constraints(dt)
            
        self._integrate(dt)
        
    def get_contacts(self) -> List[ContactPoint]:
        return self._contacts.copy()
        
    def get_body_contacts(self, body_id: int) -> List[ContactPoint]:
        return [
            c for c in self._contacts
            if c.body_a == body_id or c.body_b == body_id
        ]
        
    def add_contact_listener(self, listener: Callable):
        self._contact_listeners.append(listener)
        
    def remove_contact_listener(self, listener: Callable):
        if listener in self._contact_listeners:
            self._contact_listeners.remove(listener)
            
    def set_gravity(self, gravity: np.ndarray):
        self.gravity = gravity.copy()
        
    def enable_collision(self, enabled: bool):
        self._collision_enabled = enabled
        
    def set_solver_iterations(self, iterations: int):
        self._solver_iterations = max(1, iterations)
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'num_bodies': len(self._bodies),
            'num_joints': len(self._joints),
            'num_contacts': len(self._contacts),
            'time_step': self._time_step,
            'solver_iterations': self._solver_iterations
        }
        
    def clear(self):
        self._bodies.clear()
        self._joints.clear()
        self._contacts.clear()
        self._contact_listeners.clear()
        self._next_body_id = 1
        self._next_joint_id = 1
