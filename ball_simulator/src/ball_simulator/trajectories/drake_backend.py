"""Drake backend: hydroelastic contact, with the same inputs and Trajectory output as BallSimulator.

Hydroelastic contact replaces the single contact point of rigid simulators by a contact patch
with a pressure field, computed from a compliant layer of the body. Energy is lost through
Hunt-Crossley dissipation, so the coefficient of restitution falls with impact speed and depends
on the contact geometry (face, edge, corner), and friction acts over the whole patch. A spinning
body that touches a surface therefore leaves with velocity and spin that depend nonlinearly on
the impact.

Per trajectory: hydroelastic modulus (Pa) of the body's compliant layer, Hunt-Crossley
dissipation (s/m, ``normal_damping``, the same parameter as in the native simulator), Coulomb
friction. Surfaces are rigid half spaces. The native tangential stiffness and damping and the
native normal stiffness are not used.

Conventions at the boundary:
- The body frame is the shape frame from ``shapes.py`` (origin at the centre of mass); the full
  inertia tensor is set from the shape. Shapes other than the sphere are convex meshes.
- Drake's free-body spatial velocity is (angular, linear) in the world frame, as in the datasets.
- Drake combines the friction of two geometries as 2 mu1 mu2 / (mu1 + mu2), and dissipation
  weighted by stiffness (a rigid surface takes the body's value). Surfaces get the trajectory's
  friction and dissipation, so the body's values apply unchanged.
- Strict hydroelastic contact: a geometry pair without hydroelastic support raises, rather than
  falling back silently to point contact.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddCompliantHydroelasticProperties,
    AddContactMaterial,
    AddMultibodyPlant,
    AddRigidHydroelasticProperties,
    Convex,
    CoulombFriction,
    DiagramBuilder,
    ExternallyAppliedSpatialForce,
    HalfSpace,
    MultibodyPlantConfig,
    ProximityProperties,
    RigidTransform,
    RotationMatrix,
    Simulator,
    SpatialForce,
    SpatialInertia,
    SpatialVelocity,
    Sphere,
    UnitInertia,
)
from scipy.spatial.transform import Rotation

from .config import ExperimentConfig
from .environments import PlaneSurface, SimulationEnvironment
from .models import ContactDiagnostics, ContactMode, RigidBodyState, SphereParameters
from .mujoco_backend import SLIDING_FRACTION, _inactive
from .physics import EnvironmentForces
from .shapes import RigidShape, build_shape
from .trajectory import Trajectory, TrajectoryBuffer

# Point-contact stiffness required by Drake's material properties; unused with strict
# hydroelastic contact.
UNUSED_POINT_STIFFNESS = 1.0e5


def mesh_file(shape: RigidShape) -> str:
    """The shape as a Wavefront OBJ file (cached per vertex set), for Drake's Convex."""
    vertices, triangles = shape.vertices, shape.triangles()
    key = hashlib.sha1(vertices.tobytes() + triangles.tobytes()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / "ball_simulator_meshes" / f"{shape.kind}_{key}.obj"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in vertices]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def penetration_depth(shape: RigidShape, state: RigidBodyState, surface: PlaneSurface) -> float:
    """Depth (m) of the body's deepest point below the surface plane; 0 when separated."""
    rotation = Rotation.from_quat(state.quaternion_xyzw).as_matrix()
    if shape.is_sphere:
        lowest = float(surface.normal @ (state.position - surface.point)) - shape.sphere_radius
    else:
        points = state.position + shape.vertices @ rotation.T
        lowest = float(((points - surface.point) @ surface.normal).min())
    return max(0.0, -lowest)


class DrakeSimulator:
    """Drop-in replacement for BallSimulator that integrates the dynamics with Drake."""

    def __init__(self, config: ExperimentConfig, environment: SimulationEnvironment) -> None:
        self.config = config
        self.environment = environment
        # Drag, Magnus and rotational drag only; Drake applies gravity itself.
        self.aerodynamics = EnvironmentForces(np.zeros(3))

    def build(self, params: SphereParameters):
        """A new Drake system for one trajectory: (simulator, plant, body, context, surfaces by
        geometry id, body geometry id, shape)."""
        simulation = self.config.simulation
        builder = DiagramBuilder()
        plant, _ = AddMultibodyPlant(MultibodyPlantConfig(
            time_step=simulation.internal_dt, contact_model="hydroelastic",
            discrete_contact_approximation="similar"), builder)
        plant.mutable_gravity_field().set_gravity_vector(np.asarray(simulation.gravity, float))

        def material(compliant: bool) -> ProximityProperties:
            properties = ProximityProperties()
            AddContactMaterial(
                dissipation=params.normal_damping, point_stiffness=UNUSED_POINT_STIFFNESS,
                friction=CoulombFriction(params.friction, params.friction),
                properties=properties)
            if compliant:
                AddCompliantHydroelasticProperties(
                    self.config.simulation.drake.resolution_hint, params.hydroelastic_modulus,
                    properties)
            else:
                AddRigidHydroelasticProperties(properties=properties)
            return properties

        shape = build_shape(self.config.shape, params.radius)
        geometry = Sphere(shape.sphere_radius) if shape.is_sphere else Convex(mesh_file(shape))
        inertia = shape.inertia(params.mass) / params.mass
        unit = UnitInertia(inertia[0, 0], inertia[1, 1], inertia[2, 2],
                           inertia[0, 1], inertia[0, 2], inertia[1, 2])
        body = plant.AddRigidBody("body", SpatialInertia(params.mass, np.zeros(3), unit))
        body_geometry = plant.RegisterCollisionGeometry(
            body, RigidTransform(), geometry, "body", material(compliant=True))
        surfaces = {}
        for surface in self.environment.surfaces:
            geometry_id = plant.RegisterCollisionGeometry(
                plant.world_body(), HalfSpace.MakePose(surface.normal, surface.point),
                HalfSpace(), surface.surface_id, material(compliant=False))
            surfaces[geometry_id] = surface
        plant.Finalize()
        diagram = builder.Build()
        simulator = Simulator(diagram)
        context = plant.GetMyMutableContextFromRoot(simulator.get_mutable_context())
        return simulator, plant, body, context, surfaces, body_geometry, shape

    @staticmethod
    def _write_state(plant, body, context, state: RigidBodyState) -> None:
        rotation = Rotation.from_quat(state.quaternion_xyzw).as_matrix()
        plant.SetFreeBodyPose(context, body, RigidTransform(RotationMatrix(rotation),
                                                            state.position))
        plant.SetFreeBodySpatialVelocity(context, body, SpatialVelocity(
            state.angular_velocity, state.linear_velocity))

    @staticmethod
    def _read_state(plant, body, context) -> RigidBodyState:
        pose = plant.EvalBodyPoseInWorld(context, body)
        velocity = plant.EvalBodySpatialVelocityInWorld(context, body)
        return RigidBodyState(
            position=pose.translation().copy(),
            quaternion_xyzw=Rotation.from_matrix(pose.rotation().matrix()).as_quat(),
            linear_velocity=velocity.translational().copy(),
            angular_velocity=velocity.rotational().copy(),
        )

    @staticmethod
    def contact_diagnostics(plant, context, surfaces, body_geometry, shape, state,
                            friction: float) -> tuple[ContactDiagnostics, ...]:
        """Per-surface contact summary in the dataset's format, from the hydroelastic contact
        results of the last step. Forces (N) act on the body, world frame; the contact velocity
        (m/s) is that of the body point at the patch centroid; penetration (m) is that of the
        rigid shape's deepest point. ``tangential_memory`` has no equivalent and is zero."""
        results = plant.get_contact_results_output_port().Eval(context)
        found: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for index in range(results.num_hydroelastic_contacts()):
            info = results.hydroelastic_contact_info(index)
            patch = info.contact_surface()
            ids = (patch.id_M(), patch.id_N())
            if body_geometry not in ids:
                continue
            other = ids[1] if ids[0] == body_geometry else ids[0]
            surface = surfaces.get(other)
            if surface is None:
                continue
            # F_Ac_W acts on the body of geometry M at the patch centroid.
            force = info.F_Ac_W().translational()
            force = force if ids[0] == body_geometry else -force
            found[surface.surface_id] = (force, patch.centroid())
        diagnostics = []
        for surface in surfaces.values():
            if surface.surface_id not in found:
                diagnostics.append(_inactive(surface.surface_id))
                continue
            force, centroid = found[surface.surface_id]
            normal_force = float(force @ surface.normal) * surface.normal
            tangential_force = force - normal_force
            lever = centroid - state.position
            sliding = np.linalg.norm(tangential_force) >= SLIDING_FRACTION * friction * (
                np.linalg.norm(normal_force))
            diagnostics.append(ContactDiagnostics(
                surface_id=surface.surface_id,
                active=True,
                mode=ContactMode.SLIDING if sliding else ContactMode.STICKING,
                penetration=penetration_depth(shape, state, surface),
                normal_force=normal_force,
                tangential_force=tangential_force,
                contact_velocity=state.linear_velocity + np.cross(state.angular_velocity, lever),
                tangential_memory=np.zeros(3),
            ))
        return tuple(diagnostics)

    def simulate(
        self,
        initial_state: RigidBodyState,
        params: SphereParameters,
        store_high_rate: bool = False,
    ) -> Trajectory:
        simulation = self.config.simulation
        simulator, plant, body, context, surfaces, body_geometry, shape = self.build(params)
        self._write_state(plant, body, context, initial_state)
        aerodynamics = any(value != 0.0 for value in (
            params.drag_coefficient, params.magnus_coefficient, params.rotational_drag))
        force_port = plant.get_applied_spatial_force_input_port()

        surface_ids = self.environment.surface_ids
        observations = TrajectoryBuffer(surface_ids=surface_ids)
        high_rate = TrajectoryBuffer(surface_ids=surface_ids) if store_high_rate else None
        dt = simulation.internal_dt
        observation_stride = round(simulation.observation_dt / dt)
        high_rate_stride = round((simulation.high_rate_dt or dt) / dt)
        # Without aerodynamic forces, advance whole recording intervals at once.
        stride = 1 if aerodynamics else (
            high_rate_stride if high_rate is not None else observation_stride)

        def record(buffer: TrajectoryBuffer, time: float) -> None:
            state = self._read_state(plant, body, context)
            buffer.append(time=time, state=state, contacts=self.contact_diagnostics(
                plant, context, surfaces, body_geometry, shape, state, params.friction))

        record(observations, 0.0)
        if high_rate is not None:
            record(high_rate, 0.0)
        for step in range(stride, round(simulation.duration / dt) + 1, stride):
            if aerodynamics:
                state = self._read_state(plant, body, context)
                wrench = self.aerodynamics.evaluate(state, params, None, dt)
                applied = ExternallyAppliedSpatialForce()
                applied.body_index = body.index()
                applied.p_BoBq_B = np.zeros(3)
                applied.F_Bq_W = SpatialForce(wrench.torque, wrench.force)
                force_port.FixValue(context, [applied])
            simulator.AdvanceTo(step * dt)
            if step % observation_stride == 0:
                record(observations, step * dt)
            if high_rate is not None and step % high_rate_stride == 0:
                record(high_rate, step * dt)

        return Trajectory(
            observations=observations.as_arrays(),
            parameters=params,
            environment_kind=self.environment.kind.value,
            surface_ids=surface_ids,
            high_rate=high_rate.as_arrays() if high_rate is not None else None,
        )
