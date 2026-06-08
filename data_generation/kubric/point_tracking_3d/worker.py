"""
Running within Docker:
```bash
sudo docker run --rm --interactive --user $(id -u):$(id -g) --volume "$(pwd):/kubric" kubricdockerhub/kubruntu /usr/bin/python3 challenges/movi/worker.py --camera=linear_movement_linear_lookat --max_camera_movement=8.0 --max_motion_blur=2.0 --seed 1 --resolution 512 --job-dir output/debug/1
```

Create the multi-view V1 validation subset of 100 scenes, running 4 processes in parallel to generate the data, not via Docker but locally:
```bash
seq 1 100 | parallel -j 4 'python challenges/point_tracking_3d/worker.py --save_state --job-dir output/multiview_1/val/{} --seed {}'
```

More views:
```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
python challenges/point_tracking_3d/worker.py --save_state --job-dir output/multiview_36/val/3 --seed 3 --n_cameras 36 &
python challenges/point_tracking_3d/worker.py --save_state --job-dir output/multiview_36/val/5 --seed 5 --n_cameras 36 &
seq 1 100 | parallel -j 4 'python challenges/point_tracking_3d/worker.py --job-dir output/multiview_36_v3/val/{} --seed {} --n_cameras 36'
```

"""

import bpy
import cv2
import imageio
import logging
import matplotlib.pyplot as plt
import mediapy
import numpy as np
import os
import trimesh
from datetime import datetime
from typing import Optional

import kubric as kb
from kubric import core
from kubric.renderer import Blender
from kubric.simulator import PyBullet

# --- Some configuration values
# the region in which to place objects [(min), (max)]
STATIC_SPAWN_REGION = [(-7, -7, 0), (7, 7, 10)]
DYNAMIC_SPAWN_REGION = [(-5, -5, 1), (5, 5, 5)]
VELOCITY_RANGE = [(-5., -5., -1.), (5., 5., 0.)]

# --- CLI arguments
parser = kb.ArgumentParser()
parser.add_argument("--objects_split", choices=["train", "test"], default="train")

# Configuration for the objects of the scene
parser.add_argument("--min_num_static_objects", type=int, default=4, help="min number of static (distractor) objects")
parser.add_argument("--max_num_static_objects", type=int, default=8, help="max number of static (distractor) objects")
parser.add_argument("--min_num_dynamic_objects", type=int, default=4, help="min number of dynamic (tossed) objects")
parser.add_argument("--max_num_dynamic_objects", type=int, default=16, help="max number of dynamic (tossed) objects")

# Configuration for the floor and background
parser.add_argument("--floor_friction", type=float, default=0.3)
parser.add_argument("--floor_restitution", type=float, default=0.5)
parser.add_argument("--backgrounds_split", choices=["train", "test"], default="train")

parser.add_argument("--camera", choices=["fixed_random", ], default="fixed_random")
parser.add_argument("--max_camera_movement", type=float, default=4.0)
parser.add_argument("--max_motion_blur", type=float, default=0.0)

# Configuration for the source of the assets
parser.add_argument("--kubasic_assets", type=str, default="gs://kubric-public/assets/KuBasic/KuBasic.json")
parser.add_argument("--hdri_assets", type=str, default="gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
parser.add_argument("--gso_assets", type=str, default="gs://kubric-public/assets/GSO/GSO.json")
parser.add_argument("--save_state", dest="save_state", action="store_true")
parser.set_defaults(save_state=False, frame_end=24, frame_rate=12, resolution=512)

parser.add_argument("--show_debug_plots", action="store_true")
parser.add_argument("--n_points", type=int, default=18000)
parser.add_argument("--n_cameras", type=int, default=10)

FLAGS = parser.parse_args()

# --- Common setups & resources
if FLAGS.job_dir == "MAGIC":
    FLAGS.job_dir = f"output/test/{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

scene, rng, output_dir, scratch_dir = kb.setup(FLAGS)
if os.path.exists(os.path.join(output_dir, "rgbs.mp4")):
    # Skip if the output already exists
    logging.info(f"Exiting because output already exists in: "
                 f"output_dir={output_dir} "
                 f"os.listdir(output_dir)={os.listdir(output_dir)}")
    exit(0)

motion_blur = rng.uniform(0, FLAGS.max_motion_blur)
if motion_blur > 0.0:
    logging.info(f"Using motion blur strength {motion_blur}")

simulator = PyBullet(scene, scratch_dir)
renderer = Blender(scene, scratch_dir, use_denoising=True, samples_per_pixel=64,
                   motion_blur=motion_blur)
renderer.use_gpu = True
kubasic = kb.AssetSource.from_manifest(FLAGS.kubasic_assets)
gso = kb.AssetSource.from_manifest(FLAGS.gso_assets)
hdri_source = kb.AssetSource.from_manifest(FLAGS.hdri_assets)

# --- Populate the scene
# background HDRI
train_backgrounds, test_backgrounds = hdri_source.get_test_split(fraction=0.1)
if FLAGS.backgrounds_split == "train":
    logging.info("Choosing one of the %d training backgrounds...", len(train_backgrounds))
    hdri_id = rng.choice(train_backgrounds)
else:
    logging.info("Choosing one of the %d held-out backgrounds...", len(test_backgrounds))
    hdri_id = rng.choice(test_backgrounds)
background_hdri = hdri_source.create(asset_id=hdri_id)
# assert isinstance(background_hdri, kb.Texture)
logging.info("Using background %s", hdri_id)
scene.metadata["background"] = hdri_id
renderer._set_ambient_light_hdri(background_hdri.filename)

# Dome
dome = kubasic.create(asset_id="dome", name="dome",
                      friction=1.0,
                      restitution=0.0,
                      static=True, background=True)
assert isinstance(dome, kb.FileBasedObject)
scene += dome
dome_blender = dome.linked_objects[renderer]
texture_node = dome_blender.data.materials[0].node_tree.nodes["Image Texture"]
texture_node.image = bpy.data.images.load(background_hdri.filename)


def get_cameras(
        num_cameras: int = 10,

        # Camera half-sphere shell
        camera_halfsphere_inner_radius: float = 8.,
        camera_halfsphere_outer_radius: float = 15.,
        camera_halfsphere_z_ratio_min: float = 0.05,
        camera_halfsphere_z_ratio_max: float = 0.9,
        camera_min_angle_separation: float = 45.,  # in degrees

        # Target lookat half-sphere
        target_halfsphere_radius: float = 4.,

        seed: Optional[int] = None,
        num_attempts: int = 100000,
):
    """
    Sample a number of cameras within a half-sphere shell, such that the cameras are
    all looking around the scene center and are randomly distributed in the shell.
    """
    rng = np.random.default_rng(seed)

    assert num_cameras >= 1

    camera_eye_locations = []
    camera_lookat_locations = []

    min_cos_angle = np.cos(np.radians(camera_min_angle_separation))  # Convert angle to cosine

    def is_too_close(new_camera, existing_cameras):
        """Check if the new camera position is too close to any existing camera based on angular separation."""
        for camera in existing_cameras:
            # Normalize both vectors to get unit vectors
            new_camera_unit = new_camera / np.linalg.norm(new_camera)
            existing_camera_unit = camera / np.linalg.norm(camera)
            # Compute the dot product (cosine of the angle)
            cos_angle = np.dot(new_camera_unit, existing_camera_unit)
            if cos_angle > min_cos_angle:
                return True
        return False

    num_attempts_left = num_attempts
    while (len(camera_eye_locations) < num_cameras) and (num_attempts_left > 0):
        # Sample a random point on the unit sphere
        xyz = rng.normal(0, 1, (3,))
        xyz = xyz / np.linalg.norm(xyz)  # unit vector on the unit sphere surface

        if xyz[2] < camera_halfsphere_z_ratio_min or xyz[2] > camera_halfsphere_z_ratio_max:
            continue

        # Scale the vector to fit within the desired radius range
        radius = rng.uniform(camera_halfsphere_inner_radius ** 3, camera_halfsphere_outer_radius ** 3) ** (1 / 3.)
        camera_eye = xyz * radius

        # Check if this camera is too close to any existing cameras
        if is_too_close(camera_eye, camera_eye_locations):
            num_attempts_left -= 1
            continue

        # Sample a lookat point on a half-sphere around the camera eye
        lookat_xyz = rng.normal(0, 1, (3,))
        lookat_xyz = lookat_xyz / np.linalg.norm(lookat_xyz)  # unit vector on the unit sphere surface
        lookat_radius = rng.uniform(0, target_halfsphere_radius)
        camera_lookat = lookat_xyz * lookat_radius

        # Append the valid camera and lookat positions
        camera_eye_locations.append(camera_eye)
        camera_lookat_locations.append(camera_lookat)

    print(f"Found {len(camera_eye_locations)}/{num_cameras} cameras after {num_attempts_left}/{num_attempts} attempts.")
    if num_attempts_left == 0:
        raise RuntimeError(f"Failed to find {num_cameras} cameras after {num_attempts} attempts.")

    return camera_eye_locations, camera_lookat_locations


# Camera
logging.info("Setting up the Camera...")
focal_length = 35
sensor_width = 32
assert FLAGS.camera == "fixed_random"
camera_positions, lookat_positions = get_cameras(
    num_cameras=FLAGS.n_cameras,
    camera_min_angle_separation=36.0,
    seed=FLAGS.seed,
)
for cam_pos, lookat_pos in zip(camera_positions, lookat_positions):
    scene.camera = kb.PerspectiveCamera(focal_length=focal_length, sensor_width=sensor_width)
    scene.camera.position = cam_pos
    scene.camera.look_at(lookat_pos)
np.savez(output_dir / "cameras.npz", camera_positions=camera_positions, lookat_positions=lookat_positions)

# ---- Object placement ----
train_split, test_split = gso.get_test_split(fraction=0.1)
if FLAGS.objects_split == "train":
    logging.info("Choosing one of the %d training objects...", len(train_split))
    active_split = train_split
else:
    logging.info("Choosing one of the %d held-out objects...", len(test_split))
    active_split = test_split

# add STATIC objects
num_static_objects = rng.randint(FLAGS.min_num_static_objects,
                                 FLAGS.max_num_static_objects + 1)
logging.info("Randomly placing %d static objects:", num_static_objects)
for i in range(num_static_objects):
    obj = gso.create(asset_id=rng.choice(active_split))
    assert isinstance(obj, kb.FileBasedObject)
    scale = rng.uniform(0.75, 3.0)
    obj.scale = scale / np.max(obj.bounds[1] - obj.bounds[0])
    obj.metadata["scale"] = scale
    scene += obj
    kb.move_until_no_overlap(obj, simulator, spawn_region=STATIC_SPAWN_REGION,
                             rng=rng)
    obj.friction = 1.0
    obj.restitution = 0.0
    obj.metadata["is_dynamic"] = False
    logging.info("    Added %s at %s", obj.asset_id, obj.position)

logging.info("Running 100 frames of simulation to let static objects settle ...")
_, _ = simulator.run(frame_start=-100, frame_end=0)

# stop any objects that are still moving and reset friction / restitution
for obj in scene.foreground_assets:
    if hasattr(obj, "velocity"):
        obj.velocity = (0., 0., 0.)
        obj.friction = 0.5
        obj.restitution = 0.5

dome.friction = FLAGS.floor_friction
dome.restitution = FLAGS.floor_restitution

# Add DYNAMIC objects
num_dynamic_objects = rng.randint(FLAGS.min_num_dynamic_objects,
                                  FLAGS.max_num_dynamic_objects + 1)
logging.info("Randomly placing %d dynamic objects:", num_dynamic_objects)
for i in range(num_dynamic_objects):
    obj = gso.create(asset_id=rng.choice(active_split))
    assert isinstance(obj, kb.FileBasedObject)
    scale = rng.uniform(0.75, 3.0)
    obj.scale = scale / np.max(obj.bounds[1] - obj.bounds[0])
    obj.metadata["scale"] = scale
    scene += obj
    kb.move_until_no_overlap(obj, simulator, spawn_region=DYNAMIC_SPAWN_REGION, max_trials=100000, rng=rng)
    obj.velocity = (rng.uniform(*VELOCITY_RANGE) -
                    [obj.position[0], obj.position[1], 0])
    obj.metadata["is_dynamic"] = True
    logging.info("    Added %s at %s", obj.asset_id, obj.position)

if FLAGS.save_state:
    logging.info("Saving the simulator state to '%s' prior to the simulation.",
                 output_dir / "scene.bullet")
    simulator.save_state(output_dir / "scene.bullet")

# Run dynamic objects simulation
logging.info("Running the simulation ...")
animation, collisions = simulator.run(frame_start=0,
                                      frame_end=scene.frame_end + 1)


# Extract meshes from the start frame
def extract_trimesh_of_all_objects(objects, object_ids):
    meshes = []
    vertex_segmentation_id = []
    assert len(objects) == len(object_ids)
    for o, seg_id in zip(objects, object_ids):
        mesh = o.data
        vertices = np.array([(o.matrix_world @ v.co)[:] for v in mesh.vertices], dtype=np.float64)
        polygons = [p.vertices[:] for p in mesh.polygons]

        triangles = []
        for polygon in polygons:
            if len(polygon) == 3:
                triangles.append(polygon)
                continue
            assert len(polygon) == 4
            triangles.append([polygon[0], polygon[1], polygon[2]])
            triangles.append([polygon[2], polygon[3], polygon[0]])
        triangles = np.array(triangles)
        assert vertices.shape[1] == 3
        assert triangles.shape[1] == 3

        if o.name == "dome":
            # The dome is a special case because it's area is enormous
            # but we will later only want to sample points from the
            # floor of the dome object and within a certain radius
            # around the center of the dome
            dome_vertices_to_keep = vertices[:, 2] < 0.1
            dome_vertices_to_keep = dome_vertices_to_keep & (np.linalg.norm(vertices[:, :2], axis=1) < 12)

            # Filter the vertices
            new_vertices = vertices[dome_vertices_to_keep]

            # Create a mapping from old indices to new indices
            old_to_new_indices = np.full(len(vertices), -1, dtype=int)
            old_to_new_indices[dome_vertices_to_keep] = np.arange(len(new_vertices))

            # Remap the triangle indices
            remapped_triangles = old_to_new_indices[triangles]

            # Filter out triangles that have invalid vertices
            valid_triangles = np.all(remapped_triangles != -1, axis=1)
            new_triangles = remapped_triangles[valid_triangles]

            # Update vertices and triangles
            vertices = new_vertices
            triangles = new_triangles

        # TODO: Is there a simple way to remove surfaces that are never visible because they are inside the mesh?

        mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
        meshes.append(mesh_trimesh)
        vertex_segmentation_id.append(np.full(vertices.shape[0], seg_id, dtype=np.int32))

    # Make one giant mesh from all the meshes
    mesh_of_all_objects = trimesh.util.concatenate(meshes)
    assert mesh_of_all_objects.vertices.shape[0] == sum([m.vertices.shape[0] for m in meshes])
    assert mesh_of_all_objects.faces.shape[0] == sum([m.faces.shape[0] for m in meshes])

    # Remember which segmentation id each vertex belongs to
    vertex_segmentation_id = np.concatenate(vertex_segmentation_id)

    return mesh_of_all_objects, vertex_segmentation_id


objects = []
object_ids = []
for idx, asset in enumerate(scene.assets):
    o = bpy.data.objects[asset.uid]
    if o.type != 'MESH':
        continue
    if o.hide_render:
        continue
    objects.append(o)
    object_ids.append(idx + 1)
assert len(objects) == len(object_ids)
bpy.context.scene.frame_set(scene.frame_start)
mesh_start, vertex_segmentation_id_start = extract_trimesh_of_all_objects(objects, object_ids)
kb.write_json(filename=output_dir / "tracked_objects.json", data={
    "names": [o.name for o in objects],
    "ids": object_ids,
})


# Sample points to track
def sample_surface(mesh: trimesh.Trimesh, count, face_weight=None, seed=None):
    """
    Sample the surface of a mesh, returning the specified
    number of points

    For individual triangle sampling uses this method:
    http://mathworld.wolfram.com/TrianglePointPicking.html

    Adapted from:
    https://github.com/mikedh/trimesh/blob/a47b66d2d18404bc044aa9fcb983a80b1287919a/trimesh/sample.py#L23

    Parameters
    -----------
    mesh : trimesh.Trimesh
      Geometry to sample the surface of
    count : int
      Number of points to return
    face_weight : None or len(mesh.faces) float
      Weight faces by a factor other than face area.
      If None will be the same as face_weight=mesh.area
    seed : None or int
      If passed as an integer will provide deterministic results
      otherwise pulls the seed from operating system entropy.

    Returns
    ---------
    samples : (count, 3) float
      Points in space on the surface of mesh
    face_index : (count,) int
      Indices of faces for each sampled point
    colors : (count, 4) float
      Colors of each sampled point
      Returns only when the sample_color is True
    """

    if face_weight is None:
        # len(mesh.faces) float, array of the areas
        # of each face of the mesh
        face_weight = mesh.area_faces

    # cumulative sum of weights (len(mesh.faces))
    # cumulative sum of weights (len(mesh.faces))
    weight_cum = np.cumsum(face_weight)

    # seed the random number generator as requested
    default_rng = np.random.default_rng
    random = default_rng(seed).random

    # last value of cumulative sum is total summed weight/area
    face_pick = random(count) * weight_cum[-1]
    # get the index of the selected faces
    picked_faces = np.searchsorted(weight_cum, face_pick)

    # pull triangles into the form of an origin + 2 vectors
    tri_origins = mesh.vertices[mesh.faces[:, 0]]
    tri_vectors = mesh.vertices[mesh.faces[:, 1:]].copy()
    tri_vectors -= np.tile(tri_origins, (1, 2)).reshape((-1, 2, 3))

    # pull the vectors for the faces we are going to sample from
    tri_origins = tri_origins[picked_faces]
    tri_vectors = tri_vectors[picked_faces]

    # randomly generate two 0-1 scalar components to multiply edge vectors b
    picked_weights = random((len(tri_vectors), 2, 1))

    # points will be distributed on a quadrilateral if we use 2 0-1 samples
    # if the two scalar components sum less than 1.0 the point will be
    # inside the triangle, so we find vectors longer than 1.0 and
    # transform them to be inside the triangle
    outside_triangle = picked_weights.sum(axis=1).reshape(-1) > 1.0
    picked_weights[outside_triangle] -= 1.0
    picked_weights = np.abs(picked_weights)

    # multiply triangle edge vectors by the random lengths and sum
    sample_vector = (tri_vectors * picked_weights).sum(axis=1)

    # finally, offset by the origin to generate
    # (n,3) points in space on the triangle
    picked_points = sample_vector + tri_origins

    return picked_faces, picked_weights, picked_points


def pick_points_from_mesh(mesh, picked_faces, picked_weights, reference_mesh):
    if reference_mesh is not None:
        # Number of vertices must match, but the 3D location of vertices can change
        assert reference_mesh.vertices.shape == mesh.vertices.shape, "Number of vertices must match"

        # The faces must be the same
        assert np.allclose(reference_mesh.faces, mesh.faces), "Faces must be the same"

    # pull triangles into the form of an origin + 2 vectors
    tri_origins = mesh.vertices[mesh.faces[:, 0]]
    tri_vectors = mesh.vertices[mesh.faces[:, 1:]].copy()
    tri_vectors -= np.tile(tri_origins, (1, 2)).reshape((-1, 2, 3))

    # pull the vectors for the faces we are going to sample from
    tri_origins = tri_origins[picked_faces]
    tri_vectors = tri_vectors[picked_faces]

    # multiply triangle edge vectors by the random lengths and sum
    sample_vector = (tri_vectors * picked_weights).sum(axis=1)

    picked_points = sample_vector + tri_origins

    return picked_points


picked_faces, picked_weights, picked_points = sample_surface(mesh_start, FLAGS.n_points, seed=FLAGS.seed)
assert np.allclose(picked_points, pick_points_from_mesh(mesh_start, picked_faces, picked_weights, mesh_start))
picked_vertices = mesh_start.faces[:, 0][picked_faces]
tracks_segmentation_ids = vertex_segmentation_id_start[picked_vertices]

# Track the points
tracks_3d = []
for frame_nr in range(scene.frame_start, scene.frame_end + 1):
    bpy.context.scene.frame_set(frame_nr)
    mesh, vertex_segmentation_id_ = extract_trimesh_of_all_objects(objects, object_ids)
    assert np.all(vertex_segmentation_id_start == vertex_segmentation_id_)
    points = pick_points_from_mesh(mesh, picked_faces, picked_weights, mesh_start)
    tracks_3d.append(points)
    if frame_nr == scene.frame_start:
        assert np.allclose(points, picked_points)
tracks_3d = np.stack(tracks_3d)  # (n_frames, n_points, 3)
np.savez(output_dir / "tracks_3d.npz", tracks_3d=tracks_3d)
np.savez(output_dir / "tracks_segmentation_ids.npz", tracks_segmentation_ids=tracks_segmentation_ids)

if FLAGS.show_debug_plots:
    xyz = tracks_3d[0]
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    c = x + y + z * 100
    assert x.shape == y.shape == z.shape == c.shape
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c=c)
    ax.scatter([0], [0], [0], color='red', s=720)
    ax.scatter(scene.camera.position[0], scene.camera.position[1], scene.camera.position[2], color="green", s=720)
    ax.plot([0, scene.camera.position[0]], [0, scene.camera.position[1]], [0, scene.camera.position[2]], color='black')
    plt.show()

if FLAGS.save_state:
    logging.info("Saving the renderer state to '%s' ",
                 output_dir / "scene.blend")
    renderer.save_state(output_dir / "scene.blend")

viz_from_different_views = []
output_dir_orig = output_dir
for i, (view, lookat) in enumerate(zip(camera_positions, lookat_positions)):
    scene.camera.position = view
    scene.camera.look_at(lookat)
    output_dir = output_dir_orig / f"view_{i}"

    # --- Rendering
    logging.info("Rendering the scene ...")
    return_layers_minimal = ("rgba", "depth", "segmentation")
    return_layers_full = ("rgba", "backward_flow", "forward_flow",
                          "depth", "normal", "object_coordinates", "segmentation")
    data_stack = renderer.render(return_layers=return_layers_minimal)

    # --- Postprocessing
    kb.compute_visibility(data_stack["segmentation"], scene.assets)
    visible_foreground_assets = [asset for asset in scene.foreground_assets
                                 if np.max(asset.metadata["visibility"]) > 0]
    visible_foreground_assets = sorted(  # sort assets by their visibility
        visible_foreground_assets,
        key=lambda asset: np.sum(asset.metadata["visibility"]),
        reverse=True)


    def adjust_segmentation_idxs(segmentation, old_assets_list, new_assets_list, ignored_label=0):
        """Replaces segmentation ids with either asset.segmentation_id or the index in new_assets_list.

        Note that this starts with index=1 for the first asset in new_assets_list, to leave id=0 for
        background assets.
        """
        object_id_to_segmentation_id = {}
        new_segmentation = np.zeros_like(segmentation)
        for i, asset in enumerate(old_assets_list, start=1):
            if isinstance(asset, core.PhysicalObject) and asset.segmentation_id is not None:
                new_label = asset.segmentation_id
            elif asset in new_assets_list:
                new_label = new_assets_list.index(asset) + 1
            else:
                new_label = ignored_label
            new_segmentation[segmentation == i] = new_label
            object_id_to_segmentation_id[asset.uid] = new_label
        return new_segmentation, object_id_to_segmentation_id


    raw_segmentation = data_stack["segmentation"].copy()
    data_stack["segmentation"], object_id_to_segmentation_id = adjust_segmentation_idxs(
        data_stack["segmentation"],
        scene.assets,
        visible_foreground_assets)
    scene.metadata["num_instances"] = len(visible_foreground_assets)
    scene.metadata["motion_blur"] = motion_blur

    # Save to image files
    kb.write_image_dict(data_stack, output_dir)
    kb.post_processing.compute_bboxes(data_stack["segmentation"],
                                      visible_foreground_assets)

    # --- Metadata
    logging.info("Collecting and storing metadata for each object.")
    kb.write_json(filename=output_dir / "metadata.json", data={
        "flags": vars(FLAGS),
        "metadata": kb.get_scene_metadata(scene),
        "camera": kb.get_camera_info(scene.camera),
        "instances": kb.get_instance_info(scene, visible_foreground_assets),
    })
    # kb.write_json(filename=output_dir / "events.json", data={
    #     "collisions": kb.process_collisions(
    #         collisions, scene, assets_subset=visible_foreground_assets),
    # })
    kb.write_json(filename=output_dir / "object_id_to_segmentation_id.json", data=object_id_to_segmentation_id)

    # --- Project 3D points to 2D
    tracks_2d = []
    tracks_z1 = []
    tracks_z2 = []
    for frame_nr in range(scene.frame_start, scene.frame_end + 1):
        points3d = tracks_3d[frame_nr - scene.frame_start].T
        with scene.camera.at_frame(frame_nr):
            homo_transform = np.linalg.inv(scene.camera.matrix_world)
            homo_intrinsics = np.zeros((3, 4), dtype=np.float32)
            homo_intrinsics[:, :3] = scene.camera.intrinsics

            point4d = np.concatenate([points3d, np.ones((1, points3d.shape[1]))])
            projected = homo_intrinsics @ homo_transform @ point4d
            # Let z1 be the z component in the image space coordinate system and z2 be
            # the Euclidean distance between the camera and the 3D point in the world
            # coordinate system. z2 matches the way the depth map is computed
            z1 = projected[2, ...]
            z2 = np.linalg.norm(points3d - scene.camera.position[:, None], axis=0)

            image_coords = projected / z1
            image_coords[2, ...] = np.sign(projected[2, ...])
            points2d = image_coords[:2].T
            points2d = points2d * scene.resolution

            tracks_z1.append(z1)
            tracks_z2.append(z2)

            tracks_2d.append(points2d)

    tracks_z1 = np.stack(tracks_z1)
    tracks_z2 = np.stack(tracks_z2)
    tracks_2d = np.stack(tracks_2d)
    assert tracks_z1.shape[:2] == tracks_3d.shape[:2]
    assert tracks_z2.shape[:2] == tracks_3d.shape[:2]
    assert tracks_2d.shape[:2] == tracks_3d.shape[:2]


    # --- Compute occlusion
    def estimate_occlusion_by_depth_and_segment(
            depth_map,
            segments,
            x,
            y,
            num_frames,
            thresh,
            seg_id,
    ):
        # need to convert from raster to pixel coordinates
        x = x - 0.5
        y = y - 0.5

        x0 = np.floor(x).astype(np.int32)
        x1 = x0 + 1
        y0 = np.floor(y).astype(np.int32)
        y1 = y0 + 1

        shp = depth_map.shape
        assert len(depth_map.shape) == 3
        x0 = np.clip(x0, 0, shp[2] - 1)
        x1 = np.clip(x1, 0, shp[2] - 1)
        y0 = np.clip(y0, 0, shp[1] - 1)
        y1 = np.clip(y1, 0, shp[1] - 1)

        depth_map = depth_map.reshape(-1)
        rng = np.arange(num_frames)[:, np.newaxis]
        assert x.shape[0] == y.shape[0] == num_frames
        i1 = np.take(depth_map, rng * shp[1] * shp[2] + y0 * shp[2] + x0)
        i2 = np.take(depth_map, rng * shp[1] * shp[2] + y1 * shp[2] + x0)
        i3 = np.take(depth_map, rng * shp[1] * shp[2] + y0 * shp[2] + x1)
        i4 = np.take(depth_map, rng * shp[1] * shp[2] + y1 * shp[2] + x1)

        depth = np.maximum(np.maximum(np.maximum(i1, i2), i3), i4)

        segments = segments.reshape(-1)
        i1 = np.take(segments, rng * shp[1] * shp[2] + y0 * shp[2] + x0)
        i2 = np.take(segments, rng * shp[1] * shp[2] + y1 * shp[2] + x0)
        i3 = np.take(segments, rng * shp[1] * shp[2] + y0 * shp[2] + x1)
        i4 = np.take(segments, rng * shp[1] * shp[2] + y1 * shp[2] + x1)

        depth_occluded = depth < thresh
        seg_occluded = np.ones_like(depth_occluded, dtype=bool)

        for i in [i1, i2, i3, i4]:
            i = i.astype(np.int32)
            seg_occluded = np.logical_and(seg_occluded, seg_id != i)

        print("┌ Depth occlusion: ", depth_occluded.sum(), "/", depth_occluded.size)
        print("| Segmentation occlusion: ", seg_occluded.sum(), "/", seg_occluded.size)

        return np.logical_or(depth_occluded, seg_occluded)


    occlusion = np.zeros((tracks_2d.shape[0], tracks_2d.shape[1]), dtype=bool)
    print(f"N occluded: {occlusion.sum()} / {occlusion.size}")
    print(f"┌ Z1 occlusion: {((tracks_z1 <= 0) | (tracks_z1 > 1000)).sum()} / {tracks_z1.size}")
    print(f"| Z2 occlusion: {((tracks_z2 <= 0) | (tracks_z2 > 1000)).sum()} / {tracks_z2.size}")
    occlusion = np.logical_or(occlusion, (tracks_z1 <= 0) | (tracks_z1 > 1000))
    print(f"N occluded (after Z1): {occlusion.sum()} / {occlusion.size}")
    occlusion = np.logical_or(occlusion, (tracks_z2 <= 0) | (tracks_z2 > 1000))
    print(f"N occluded (& Z2): {occlusion.sum()} / {occlusion.size}")
    occlusion = np.logical_or(occlusion, tracks_2d[:, :, 1] < 0)
    occlusion = np.logical_or(occlusion, tracks_2d[:, :, 0] < 0)
    occlusion = np.logical_or(occlusion, tracks_2d[:, :, 1] > scene.resolution[1] - 1)
    occlusion = np.logical_or(occlusion, tracks_2d[:, :, 0] > scene.resolution[0] - 1)
    print(f"N occluded (& out-of-frame): {occlusion.sum()} / {occlusion.size}")

    depth_or_segment_occluded = estimate_occlusion_by_depth_and_segment(
        depth_map=data_stack["depth"].squeeze(-1),
        segments=raw_segmentation.squeeze(-1),
        x=tracks_2d[:, :, 0],
        y=tracks_2d[:, :, 1],
        num_frames=tracks_2d.shape[0],
        thresh=tracks_z2 * 0.99,
        seg_id=tracks_segmentation_ids[:],
    )
    occlusion = np.logical_or(occlusion, depth_or_segment_occluded)
    print(f"N occluded (& obscured by other objects): {occlusion.sum()} / {occlusion.size}")

    np.savez(output_dir / "tracks_2d.npz", tracks_2d=tracks_2d, occlusion=occlusion)

    if FLAGS.show_debug_plots:
        # Scatter the 3d points
        xyz = tracks_3d[0]
        c = tracks_segmentation_ids
        x = xyz[:, 0]
        y = xyz[:, 1]
        z = xyz[:, 2]
        assert x.shape == y.shape == z.shape == c.shape
        # --> v1
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x, y, z, c=c, cmap="tab20")
        ax.scatter([0], [0], [0], color='red', s=720)
        ax.scatter(scene.camera.position[0], scene.camera.position[1], scene.camera.position[2], color="green", s=720)
        ax.plot([0, scene.camera.position[0]], [0, scene.camera.position[1]], [0, scene.camera.position[2]],
                color='black')
        plt.show()
        lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
        # --> v2
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x[~occlusion[0]], y[~occlusion[0]], z[~occlusion[0]], c=c[~occlusion[0]], cmap="tab20")
        ax.scatter([0], [0], [0], color='red', s=720)
        ax.scatter(scene.camera.position[0], scene.camera.position[1], scene.camera.position[2], color="green", s=720)
        ax.plot([0, scene.camera.position[0]], [0, scene.camera.position[1]], [0, scene.camera.position[2]],
                color='black')
        plt.xlim(lims[0, :])
        plt.ylim(lims[1, :])
        ax.set_zlim(lims[2, :])
        plt.show()

        # Now scatter the 2d points
        xy = tracks_2d[0]
        c = tracks_segmentation_ids
        x = xy[:, 0]
        y = xy[:, 1]
        # --> v1
        fig = plt.figure(figsize=(8, 8))
        plt.scatter(x, y, c=c, cmap="tab20")
        plt.scatter([0, 0, scene.resolution[1], scene.resolution[1]], [0, scene.resolution[0], scene.resolution[0], 0],
                    color='red')
        plt.plot([0, 0, scene.resolution[1], scene.resolution[1], 0],
                 [0, scene.resolution[0], scene.resolution[0], 0, 0],
                 color='red')
        lims = np.array([plt.xlim(), plt.ylim()])
        plt.show()
        # --> v2
        fig = plt.figure(figsize=(8, 8))
        plt.scatter(x[~occlusion[0]], y[~occlusion[0]], c=c[~occlusion[0]], cmap="tab20")
        plt.scatter([0, 0, scene.resolution[1], scene.resolution[1]], [0, scene.resolution[0], scene.resolution[0], 0],
                    color='red')
        plt.plot([0, 0, scene.resolution[1], scene.resolution[1], 0],
                 [0, scene.resolution[0], scene.resolution[0], 0, 0],
                 color='red')
        plt.xlim(lims[0, :])
        plt.ylim(lims[1, :])
        plt.show()
        # --> v3
        fig = plt.figure(figsize=(8, 8))
        plt.scatter(x, y, c=c, cmap="tab20")
        plt.xlim(0, scene.resolution[0])
        plt.ylim(scene.resolution[1], 0)
        plt.show()

        # Segmentation mask
        fig = plt.figure(figsize=(8, 8))
        plt.imshow(data_stack["segmentation"][0, :, :, 0], cmap="tab20")
        plt.show()

        # Depth map
        fig = plt.figure(figsize=(8, 8))
        plt.imshow(data_stack["depth"][0, :, :, 0])
        plt.show()

        # RGBA image
        fig = plt.figure(figsize=(8, 8))
        plt.imshow(data_stack["rgba"][0, :, :, :])
        plt.show()


    # --- Visualize the tracks
    def plot_tracks(rgb, points, occluded, trackgroup=None, cmap=plt.cm.hsv):
        """Plot tracks with matplotlib."""
        disp = []

        if trackgroup is None:
            z_list = np.arange(points.shape[0])
            # random permutation of the colors so nearby points in the list can get
            # different colors
            z_list = np.random.default_rng(72).permutation(np.max(z_list) + 1)[z_list]
        else:
            z_list = np.array(trackgroup)
        colors = cmap(z_list / (np.max(z_list) + 1))
        figure_dpi = 64

        for i in range(rgb.shape[0]):
            h, w = rgb.shape[1:3]
            fig = plt.figure(
                figsize=(h / figure_dpi, w / figure_dpi),
                dpi=figure_dpi,
                frameon=False,
                facecolor='w')
            ax = fig.add_subplot()
            ax.axis('off')
            ax.imshow(rgb[i])

            valid = points[:, i, 0] > 0
            valid = np.logical_and(valid, points[:, i, 0] < rgb.shape[2] - 1)
            valid = np.logical_and(valid, points[:, i, 1] > 0)
            valid = np.logical_and(valid, points[:, i, 1] < rgb.shape[1] - 1)

            colalpha = np.concatenate([colors[:, :-1], 1 - occluded[:, i:i + 1]],
                                      axis=1)
            # Note: matplotlib uses pixel corrdinates, not raster.
            plt.scatter(
                points[valid, i, 0] - 0.5,
                points[valid, i, 1] - 0.5,
                s=3,
                c=colalpha[valid],
            )

            occ2 = occluded[:, i:i + 1]

            colalpha = np.concatenate([colors[:, :-1], occ2], axis=1)

            plt.scatter(
                points[valid, i, 0],
                points[valid, i, 1],
                s=20,
                facecolors='none',
                edgecolors=colalpha[valid],
            )

            plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            plt.margins(0, 0)
            canvas = fig.canvas
            canvas.draw()
            # tostring_rgb() removed in newer matplotlib; buffer_rgba() returns (H, W, 4).
            if hasattr(canvas, "buffer_rgba"):
                buf = np.asarray(canvas.buffer_rgba())
                img = np.ascontiguousarray(buf[..., :3])
            else:
                width, height = fig.get_size_inches() * fig.get_dpi()
                img = np.frombuffer(
                    canvas.tostring_rgb(),
                    dtype="uint8",
                ).reshape(int(height), int(width), 3)
            disp.append(np.copy(img))
            plt.close(fig)

        return np.stack(disp, axis=0)


    disp = plot_tracks(
        data_stack["rgba"],
        tracks_2d.transpose(1, 0, 2),
        occlusion.transpose(1, 0),
        trackgroup=((tracks_3d[0] ** 2).sum(axis=1)) ** 0.5,
    )
    mediapy.write_video(output_dir / "tracks_v1.mp4", disp, fps=12)

    track_selector = tracks_segmentation_ids != object_ids[[o.name for o in objects].index("dome")]
    track_selector = track_selector & ((~occlusion).sum(0) > 0)
    track_selector = track_selector & (track_selector.cumsum(0) <= 18000)
    disp = plot_tracks(
        data_stack["rgba"],
        tracks_2d[:, track_selector].transpose(1, 0, 2),
        occlusion[:, track_selector].transpose(1, 0),
        trackgroup=None,
        cmap=plt.cm.rainbow,
    )
    mediapy.write_video(output_dir / "tracks_v2.mp4", disp, fps=12)
    viz_from_different_views.append(disp)

output_dir = output_dir_orig
print("Kubric done.")

if len(viz_from_different_views) == 4:
    video = np.concatenate([
        np.concatenate([viz_from_different_views[0], viz_from_different_views[1]], axis=2),
        np.concatenate([viz_from_different_views[2], viz_from_different_views[3]], axis=2),
    ], axis=1)
    mediapy.write_video(output_dir / "tracks.mp4", video, fps=12)

if len(viz_from_different_views) == 10:
    video = np.concatenate([
        np.concatenate([viz_from_different_views[0], viz_from_different_views[1], viz_from_different_views[2]], axis=2),
        np.concatenate([viz_from_different_views[3], viz_from_different_views[4], viz_from_different_views[5]], axis=2),
        np.concatenate([viz_from_different_views[6], viz_from_different_views[7], viz_from_different_views[8]], axis=2),
    ], axis=1)
    mediapy.write_video(output_dir / "tracks.mp4", video, fps=12)


def concat_views(root_dir="output/multiview_2/train/1/", output_mp4="output.mp4", output_gif="output.gif"):
    def get_images_from_folder(folder):
        images = []
        for filename in sorted(os.listdir(folder)):
            if filename.startswith("rgba_") and filename.endswith('.png'):
                img = cv2.imread(os.path.join(folder, filename))
                if img is not None:
                    images.append(img)
        return images

    def concatenate_images(image_list):
        # For 4 images, create a 2x2 grid
        if len(image_list) == 4:
            return cv2.hconcat([
                cv2.vconcat([image_list[0], image_list[1]]),
                cv2.vconcat([image_list[2], image_list[3]]),
            ])

        # For 10 images, create a 2x5 grid
        if len(image_list) == 10:
            row_1 = cv2.hconcat([image_list[0], image_list[1], image_list[2], image_list[3], image_list[4]])
            row_2 = cv2.hconcat([image_list[5], image_list[6], image_list[7], image_list[8], image_list[9]])
            return cv2.vconcat([row_1, row_2])

    def convert_to_rgb(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # List your directories here
    directories = [os.path.join(root_dir, x) for x in os.listdir(root_dir) if "view_" in x]

    # Assuming all images in all folders are of the same size and type
    first_folder_images = get_images_from_folder(directories[0])
    height, width, layers = first_folder_images[0].shape

    # Collect images from each folder
    output_images = []
    for i in range(len(first_folder_images)):
        # Collect the ith image from each folder
        images_to_concat = [first_folder_images[i]]
        for directory in directories[1:]:
            images = get_images_from_folder(directory)
            if i < len(images):
                images_to_concat.append(images[i])

        # Concatenate images side by side
        concatenated_image = concatenate_images(images_to_concat)

        output_images.append(convert_to_rgb(concatenated_image))

    # Create MP4
    if output_mp4 is not None:
        imageio.mimwrite(output_mp4, output_images, fps=12)

    # Create GIF
    if output_gif is not None:
        imageio.mimsave(output_gif, output_images, fps=12, loop=0)

    print("Video and GIF have been created.")


print("Concatenating views...")
concat_views(output_dir, os.path.join(output_dir, "rgbs.mp4"), None)
print("Done.")
