import os, json, pickle, sys, cv2, io
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm
from functools import partial
from multiprocessing import get_context, cpu_count
from pyquaternion import Quaternion

from nuscenes.nuscenes import NuScenes
from nuscenes_geoext.utils.utils import load_json
from nuscenes_geoext.utils.transform import (
    get_camera_yaw_pitch_fov, get_poses, derive_latlon,
    gps_ranges, get_xy_by_latlon, get_pano_intrinsic
)
from nuscenes_geoext.utils.pano import extract_view_from_pano
from nuscenes_geoext.utils.sat import (
    find_key_for_location, get_rectangle_corners, crop_quadrilateral,
    get_satellite_homography
)

# ====== hardcode ======
NUSC_DATAROOT = "dataset/nuscenes"
GEOEXT_ROOT   = "dataset/nuScenes-Geography-Data"
NUSC_VERSION  = "v1.0-trainval"           
OUT_PKL       = f"dataset/nuscenes/nus_geoext.pkl"

# same as cfg
CAM_CHANNELS = [
    "CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT","CAM_BACK","CAM_BACK_LEFT",
]

STORE_MODE = "bytes"
STREET_JPEG_QUALITY = 95
SAT_BYTES_FORMAT = "jpg"
SAT_JPEG_QUALITY = 95

# ==================  pkl  ==================

def _to_float(x):
    if isinstance(x, (float, int, np.floating)):
        return float(x)
    if isinstance(x, (list, tuple)):
        return float(x[0])
    if isinstance(x, np.ndarray):
        return float(x.ravel()[0])
    return float(np.asarray(x).ravel()[0])


def _safe_pickle_dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def _safe_pickle_load(path):
    try:
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None

# ================== mp ==================
g_nusc = None
g_geoext_root = None

# streetview
g_streetview_size = None
g_frame = None
g_pano  = None
g_unavail = None
g_pano_img_cache = {}

# satellite
g_sate_size = None
g_gps_ranges = None
g_sat_imgs = None


# for magicdrivedit, which manage video clip frames by camera token, we redefine part of geoext
# ================== subprocess_init streetview ==================
def _mp_init_streetview(dataroot, version, geoext_root,
                        streetview_size, frame_dict_path, pano_dict_path, unavailable_path):
    global g_nusc, g_geoext_root, g_streetview_size, g_frame, g_pano, g_unavail
    g_nusc = NuScenes(dataroot=dataroot, version=version, verbose=False)
    g_geoext_root = geoext_root
    g_streetview_size = streetview_size
    g_frame = load_json(frame_dict_path)
    g_pano  = load_json(pano_dict_path)
    g_unavail = set(load_json(unavailable_path).keys())

# ================== subprocess streetview ==================
def _process_scene_streetview(scene_names, pano_views_out_path):
    """
    return {cam_token: {img_rel, extrinsic(list), intrinsic(list), sample_token}}
    """
    part = {}
    name_to_scene = {s["name"]: s for s in g_nusc.scene}

    for scene_name in scene_names:
        scene = name_to_scene.get(scene_name)
        if scene is None:
            continue

        sample_token = scene["first_sample_token"]
        while sample_token != '':
            sample = g_nusc.get('sample', sample_token)
            lidar_token = sample['data']['LIDAR_TOP']
            sd_rec = g_nusc.get('sample_data', lidar_token)

            try:
                ego_pose = g_nusc.get('ego_pose', sd_rec['token'])
            except KeyError:
                ego_pose = g_nusc.get('ego_pose', sd_rec['ego_pose_token'])
            frame_id = ego_pose['token']

            if frame_id in g_unavail:
                sample_token = sample['next']
                continue

            pano_id = g_frame[frame_id]['pano_id']
            pano_rel = g_pano[pano_id]['pano_path']
            pano_path = os.path.join(g_geoext_root, pano_rel)
            pano_img = g_pano_img_cache.get(pano_path)
            if pano_img is None:
                pano_img = cv2.imread(pano_path)  # BGR
                if pano_img is None:
                    sample_token = sample['next']
                    continue
                g_pano_img_cache[pano_path] = pano_img

            frame_lat = g_frame[frame_id]['lat']
            frame_lon = g_frame[frame_id]['lon']
            pano_lat  = g_pano[pano_id]['lat']
            pano_lon  = g_pano[pano_id]['lon']

            cam_sensors = [k for k in sample['data'].keys() if 'CAM' in k]
            for cam in cam_sensors:
                cam_token = sample['data'][cam]
                cam_data  = g_nusc.get('sample_data', cam_token)
                cam_calib = g_nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
                cam_rot   = Quaternion(cam_calib['rotation'])

                yaw, pitch, fov = get_camera_yaw_pitch_fov(g_nusc, cam_token)
                view = extract_view_from_pano(
                    pano=pano_img, yaw_deg=yaw, fov_h_deg=fov, out_size=g_streetview_size
                )

                x_global, y_global = get_xy_by_latlon(frame_lat, frame_lon, pano_lat, pano_lon)
                z_global = 2.0
                ego_rot = Quaternion(ego_pose['rotation'])
                ego_R   = ego_rot.rotation_matrix
                t_global = np.array([x_global, y_global, z_global], dtype=float)
                t_ego    = ego_R.T @ t_global

                M = np.eye(4, dtype=float)
                M[:3, :3] = cam_rot.rotation_matrix
                M[:3,  3] = t_ego
                pano_extrinsic = M.tolist()

                K = get_pano_intrinsic(g_streetview_size[0], g_streetview_size[1], fov)
                pano_intrinsic = np.asarray(K, dtype=float).tolist()

                sample_folder = os.path.join(pano_views_out_path, sample['token'])
                os.makedirs(sample_folder, exist_ok=True)
                out_path = os.path.join(sample_folder, f"{cam_token}.jpg")
                ok = cv2.imwrite(
                    out_path, view,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(STREET_JPEG_QUALITY)]
                )
                if not ok:
                    continue

                rel_path = os.path.relpath(out_path, g_geoext_root)
                part[cam_token] = {
                    "img_rel": rel_path,
                    "extrinsic": pano_extrinsic,
                    "intrinsic": pano_intrinsic,
                    "sample_token": cam_token
                }

            sample_token = sample['next']

    return part

# ================== subprocess_init satellite ==================
def _mp_init_satellite(dataroot, version, geoext_root, sate_size, sat_orin_path):
    global g_nusc, g_geoext_root, g_sate_size, g_gps_ranges, g_sat_imgs
    g_nusc = NuScenes(dataroot=dataroot, version=version, verbose=False)
    g_geoext_root = geoext_root
    g_sate_size = sate_size

    g_gps_ranges = {}
    g_sat_imgs = {}
    for key in gps_ranges.keys():
        image_filename = os.path.join(sat_orin_path, f"{key}.png")
        img = cv2.imread(image_filename)
        if img is None:
            continue
        H, W = img.shape[:2]
        meta = gps_ranges[key].copy()
        meta["W"] = W
        meta["H"] = H
        g_gps_ranges[key] = meta
        g_sat_imgs[key] = img

# ================== subprocess satellite ==================
def _process_scene_satellite(scene_names, sat_out_path):
    """
    {lidar_sd_token: {img_rel, sample_token}}
    {geoext_root}/sat_slice/{sample_token}.png 
    """
    part = {}
    name_to_scene = {s["name"]: s for s in g_nusc.scene}

    for scene_name in scene_names:
        scene = name_to_scene.get(scene_name)
        if scene is None:
            continue

        scene_token = scene['token']
        location = g_nusc.get('log', scene['log_token'])['location']
        poses = get_poses(g_nusc, scene_token)
        coordinates = derive_latlon(location, poses)

        for d in coordinates:
            loc = (d["longitude"], d["latitude"])
            rot = d["rot"]
            lidar_sd_token = d["token"]

            key, center_point = find_key_for_location(g_gps_ranges, loc)
            base_img = g_sat_imgs.get(key, None)
            if base_img is None:
                continue

            corners = get_rectangle_corners(center_point, g_sate_size, rot)
            cropped = crop_quadrilateral(base_img, corners)  # BGR

            try:
                sd = g_nusc.get('sample_data', lidar_sd_token)
                sample_token = sd['sample_token']
            except Exception:
                sample_token = lidar_sd_token

            sat_save_path = os.path.join(sat_out_path, f"{sample_token}.png")
            ok = cv2.imwrite(sat_save_path, cropped)
            if not ok:
                continue

            rel_path = os.path.relpath(sat_save_path, g_geoext_root)
            part[lidar_sd_token] = {
                "img_rel": rel_path,
                "center_lon": _to_float(loc[0]),
                "center_lat": _to_float(loc[1]),
                "yaw": _to_float(rot),
                "sample_token": sample_token 
            }
    return part

class NuScenesGeoExt:
    def __init__(self,
                 dataroot: str,
                 version: str,
                 geoext_dataroot: str,
                 streetview_fov=60,
                 streetview_size=(512, 512),
                 sate_size=(400, 400),
                 cache_flag: bool = False,
                 max_workers: int = None):
        total_cores = cpu_count()
        if max_workers is None:
            self.max_workers = max(1, min(8, total_cores - 2))
        else:
            self.max_workers = max(1, min(8, min(max_workers, total_cores - 1)))

        self.cache_flag = bool(cache_flag)
        self.streetview_fov = streetview_fov
        self.streetview_size = streetview_size
        self.sate_size = sate_size

        self.dataroot = dataroot
        self.version = version
        self.geoext_dataroot = geoext_dataroot

        self.pano_dict_path = os.path.join(geoext_dataroot, "pano_metadata.json")
        self.frame_dict_path = os.path.join(geoext_dataroot, "frame_metadata.json")
        self.unavailable_path = os.path.join(geoext_dataroot, "unavailable_metadata.json")

        self.nusc = NuScenes(dataroot=dataroot, version=version, verbose=False)

        streetview_data_name = f"streetview_data_{version}.pkl"
        satellite_data_name  = f"satellite_data_{version}.pkl"
        self.streetview_data_path = os.path.join(geoext_dataroot, streetview_data_name)
        self.satellite_data_path  = os.path.join(geoext_dataroot, satellite_data_name)

        self._sat_coords_cache = None

        p = _safe_pickle_load(self.streetview_data_path)
        if p is None:
            self.generate_streetview_data()
        else:
            self.streetview_data = p

        p = _safe_pickle_load(self.satellite_data_path)
        if p is None:
            self.generate_satellite_data()
        else:
            self.satellite_data = p

    # ===== streetview =====
    def generate_streetview_data(self):
        streetview_data = {}
        pano_views_out_path = os.path.join(self.geoext_dataroot, "streetview/cams")
        os.makedirs(pano_views_out_path, exist_ok=True)

        scene_names = [s['name'] for s in self.nusc.scene]
        CHUNK = 24
        NPROC = self.max_workers
        chunks = [scene_names[i:i+CHUNK] for i in range(0, len(scene_names), CHUNK)]

        ctx = get_context("spawn")
        func = partial(_process_scene_streetview, pano_views_out_path=pano_views_out_path)

        with ctx.Pool(
            processes=NPROC,
            initializer=_mp_init_streetview,
            initargs=(
                self.nusc.dataroot, self.nusc.version, self.geoext_dataroot,
                self.streetview_size, self.frame_dict_path, self.pano_dict_path, self.unavailable_path
            ),
            maxtasksperchild=32
        ) as pool:
            for part in tqdm(pool.imap_unordered(func, chunks, chunksize=1),
                             total=len(chunks), desc="streetview-mp", dynamic_ncols=True):
                for cam_token, data in part.items():
                    img_rel = data["img_rel"]

                    if STORE_MODE == "bytes":
                        img_path = os.path.join(self.geoext_dataroot, img_rel)
                        with open(img_path, "rb") as f:
                            jpg_bytes = f.read()
                        streetview_data[cam_token] = {
                            "img_bytes": jpg_bytes,
                            "extrinsic": data["extrinsic"],
                            "intrinsic": data["intrinsic"]
                        }

                    elif STORE_MODE == "pil":
                        img_path = os.path.join(self.geoext_dataroot, img_rel)
                        img = Image.open(img_path).convert("RGB")
                        streetview_data[cam_token] = {
                            "img": img,
                            "extrinsic": data["extrinsic"],
                            "intrinsic": data["intrinsic"]
                        }

                    else:  # 'path'
                        streetview_data[cam_token] = {
                            "img_path": img_rel,
                            "extrinsic": data["extrinsic"],
                            "intrinsic": data["intrinsic"]
                        }

        _safe_pickle_dump(streetview_data, self.streetview_data_path)
        self.streetview_data = streetview_data

    # ===== satellite =====
    def generate_satellite_data(self):
        satellite_data = {}
        sat_orin_path = os.path.join(self.geoext_dataroot, "sat")
        sat_out_path  = os.path.join(self.geoext_dataroot, "sat_slice")
        os.makedirs(sat_out_path, exist_ok=True)

        scene_names = [s['name'] for s in self.nusc.scene]
        CHUNK = 24
        NPROC = self.max_workers
        chunks = [scene_names[i:i+CHUNK] for i in range(0, len(scene_names), CHUNK)]

        ctx = get_context("spawn")
        func = partial(_process_scene_satellite, sat_out_path=sat_out_path)

        with ctx.Pool(
            processes=NPROC,
            initializer=_mp_init_satellite,
            initargs=(
                self.nusc.dataroot, self.nusc.version, self.geoext_dataroot,
                self.sate_size, sat_orin_path
            ),
            maxtasksperchild=32
        ) as pool:
            for part in tqdm(pool.imap_unordered(func, chunks, chunksize=1),
                             total=len(chunks), desc="satellite-mp", dynamic_ncols=True):
                for lidar_sd_token, data in part.items():
                    img_rel = data["img_rel"]
                    pose = {"center_lon": data["center_lon"],
                        "center_lat": data["center_lat"],
                        "yaw": data["yaw"]}

                    if STORE_MODE == "bytes":
                        img_path = os.path.join(self.geoext_dataroot, img_rel)
                        if SAT_BYTES_FORMAT.lower() == "jpg":
                            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                            ok, buf = cv2.imencode(
                                ".jpg", img_bgr,
                                [int(cv2.IMWRITE_JPEG_QUALITY), int(SAT_JPEG_QUALITY)]
                            )
                            if not ok:
                                raise RuntimeError(f"JPEG encode failed: {img_path}")
                            sat_bytes = bytes(buf)
                        else:
                            with open(img_path, "rb") as f:
                                sat_bytes = f.read()

                        satellite_data[lidar_sd_token] = {"img_bytes": sat_bytes, "pose": pose}

                    elif STORE_MODE == "pil":
                        img_path = os.path.join(self.geoext_dataroot, img_rel)
                        img = Image.open(img_path).convert("RGB")
                        satellite_data[lidar_sd_token] = {"satellite_data": img}

                    else:  # 'path'
                        satellite_data[lidar_sd_token] = {"satellite_path": img_rel}

        _safe_pickle_dump(satellite_data, self.satellite_data_path)
        self.satellite_data = satellite_data

    def get(self, data_type: str, token: str):
        unavailable_dict = load_json(self.unavailable_path)
        if token in unavailable_dict:
            return None

        # -------- streetview --------
        if "streetview" in data_type:
            d = self.streetview_data.get(token, None)
            if d is None:
                return None

            if data_type == "streetview_data":
                obj = (d.get("img_bytes")
                    or d.get("img")
                    or d.get("img_path")
                    or d.get("streetview_img")
                    or d.get("streetview_path"))
                if isinstance(obj, (bytes, bytearray)):
                    return Image.open(io.BytesIO(obj)).convert("RGB")
                elif isinstance(obj, str):
                    img_path = os.path.join(self.geoext_dataroot, obj) \
                            if not os.path.isabs(obj) else obj
                    return Image.open(img_path).convert("RGB")
                else:
                    return obj

            elif data_type == "streetview_extrinsic":
                return d.get("extrinsic") or d.get("streetview_extrinsic")

            elif data_type == "streetview_intrinsic":
                return d.get("intrinsic") or d.get("streetview_intrinsic")

            else:
                raise ValueError(f"Unknown data type: {data_type}")

        # -------- satellite --------
        elif "satellite" in data_type:
            d = self.satellite_data.get(token, None)
            if d is None:
                return None

            if data_type == "satellite_data":
                obj = (d.get("img_bytes")
                    or d.get("satellite_data")
                    or d.get("satellite_path")
                    or d.get("img"))
                if isinstance(obj, (bytes, bytearray)):
                    return Image.open(io.BytesIO(obj)).convert("RGB")
                elif isinstance(obj, str):
                    img_path = os.path.join(self.geoext_dataroot, obj) \
                            if not os.path.isabs(obj) else obj
                    return Image.open(img_path).convert("RGB")
                else:
                    return obj

            elif data_type == "satellite_coords":
                if self._sat_coords_cache is None:
                    self._sat_coords_cache = get_satellite_homography(self.sate_size, 0.15)
                return self._sat_coords_cache

            elif data_type == "satellite_pose":
                return d.get("pose")

            else:
                raise ValueError(f"Unknown data type: {data_type}")

        else:
            raise ValueError(f"Unknown data type: {data_type}")

def _extract_paths_from_geoext_record(rec: dict):
    topdown_path = None
    for k in ["sate_path", "satellite_path", "topdown_path"]:
        v = rec.get(k)
        if isinstance(v, str):
            topdown_path = v
            break

    slice6_paths = None
    for k in ["sate_slice_paths", "sat_slice_paths", "slice_paths"]:
        v = rec.get(k)
        if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
            slice6_paths = list(v)[:6]
            break

    return topdown_path, slice6_paths

def main():

    print("== init NuScenes / GeoExt ==")
    nusc  = NuScenes(dataroot=NUSC_DATAROOT, version=NUSC_VERSION, verbose=True)
    nugeo = NuScenesGeoExt(
        dataroot=NUSC_DATAROOT,
        version=NUSC_VERSION,
        geoext_dataroot=GEOEXT_ROOT,
        streetview_fov=60,
        streetview_size=(400, 224),
        sate_size=(400, 400),
    )
    
if __name__ == "__main__":
    main()
