import math
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyvista as pv
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform

# ── CONFIGURATION ──────────────────────────────────────────────────────────────

DEM_PATH           = r"C:\E shift\SIH\depth_wizard\data\output_SRTMGL1.img"
COLOR_RELIEF_PATH  = r"C:\E shift\SIH\depth_wizard\data\viz.SRTMGL1_color-relief.img"
OUTPUT_DIR         = "output"

LATITUDE           = 13.0827
LONGITUDE          = 80.2707
RADIUS_KM          = 3
MAX_GRID_SIZE      = 600

VIDEO_WIDTH        = 1280
VIDEO_HEIGHT       = 720
FPS                = 24
DURATION_SECONDS   = 5

# Desired effective relief height in metres after vertical exaggeration.
TARGET_RELIEF_M    = 500
MIN_VERT_EXAG      = 1.5
MAX_VERT_EXAG      = 50.0

# Drone clearance: metres above the local terrain surface (after exaggeration).
# Lower = more dramatic, higher = safer from clipping.
DRONE_CLEARANCE_M  = 100

# ───────────────────────────────────────────────────────────────────────────────


def _utm_crs(lat: float, lon: float) -> CRS:
    zone = int((lon + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def _to_utm(lat: float, lon: float, crs: CRS) -> tuple[float, float]:
    x, y = warp_transform("EPSG:4326", crs, [lon], [lat])
    return x[0], y[0]


def load_dem_crop(dem_path: str, lat: float, lon: float,
                  radius_km: float, max_grid: int):
    """
    Reproject the DEM to UTM, crop a square region, and downsample to max_grid.
    Returns (elevation_float32, crop_transform, utm_crs, cx_m, cy_m).
    """
    radius_m = radius_km * 1000
    utm_crs  = _utm_crs(lat, lon)
    cx, cy   = _to_utm(lat, lon, utm_crs)
    left, right, bottom, top = cx - radius_m, cx + radius_m, cy - radius_m, cy + radius_m

    print(f"\nOpening DEM ...")
    with rasterio.open(dem_path) as src:
        print(f"  Source: {src.width}x{src.height}  CRS: {src.crs}")
        if src.crs is None:
            raise ValueError("DEM has no CRS. A georeferenced file is required.")

        vrt = WarpedVRT(src, crs=utm_crs, resampling=Resampling.bilinear)

        window = rasterio.windows.from_bounds(
            left, bottom, right, top, transform=vrt.transform
        ).round_offsets().round_lengths()

        scale = max(window.width / max_grid, window.height / max_grid, 1)
        out_w = max(2, int(window.width  / scale))
        out_h = max(2, int(window.height / scale))
        print(f"  Crop: {int(window.width)}x{int(window.height)} -> output: {out_w}x{out_h}")

        elevation = vrt.read(
            1, window=window,
            out_shape=(out_h, out_w),
            resampling=Resampling.bilinear,
            masked=True,
        ).astype(np.float32)

        t = vrt.window_transform(window) * rasterio.Affine.scale(
            window.width / out_w, window.height / out_h
        )

        vrt.close()

    elevation = elevation.filled(np.nan) if np.ma.isMaskedArray(elevation) else elevation
    return elevation, t, utm_crs, cx, cy


def normalize_elevation(elevation: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Replace NaN/nodata with the minimum. Returns (array, min, max)."""
    if not np.any(np.isfinite(elevation)):
        raise ValueError("No valid elevation data found.")
    lo, hi = float(np.nanmin(elevation)), float(np.nanmax(elevation))
    print(f"\nElevation range: {lo:.1f} m - {hi:.1f} m")
    return np.nan_to_num(elevation, nan=lo), lo, hi


def compute_vert_exag(elev_min: float, elev_max: float) -> float:
    """Auto-compute vertical exaggeration so terrain features are visible."""
    relief = max(elev_max - elev_min, 1.0)
    vert_exag = float(np.clip(TARGET_RELIEF_M / relief, MIN_VERT_EXAG, MAX_VERT_EXAG))
    print(f"\nAdaptive parameters:")
    print(f"  Raw relief: {relief:.1f} m")
    print(f"  Vertical exaggeration: {vert_exag:.1f}x")
    print(f"  Exaggerated relief: {relief * vert_exag:.1f} m")
    return vert_exag


def load_color_relief(color_path, lat: float, lon: float,
                      radius_km: float, utm_crs: CRS,
                      cx: float, cy: float,
                      target_shape: tuple):
    """
    Crop and reproject the colour-relief raster to match the terrain grid.
    Returns an (H, W, 3) uint8 array, or None on failure.
    """
    if not color_path or not os.path.exists(color_path):
        print("\nColour-relief not found - using elevation colours.")
        return None

    radius_m = radius_km * 1000
    left, right = cx - radius_m, cx + radius_m
    bottom, top = cy - radius_m, cy + radius_m
    h, w = target_shape

    print("\nLoading colour-relief texture ...")
    try:
        with rasterio.open(color_path) as src, \
             WarpedVRT(src, crs=utm_crs, resampling=Resampling.bilinear) as vrt:

            window = rasterio.windows.from_bounds(
                left, bottom, right, top, transform=vrt.transform
            ).round_offsets().round_lengths()

            nb   = min(vrt.count, 3)
            data = vrt.read(
                indexes=list(range(1, nb + 1)),
                window=window,
                out_shape=(nb, h, w),
                resampling=Resampling.bilinear,
            )
            if nb == 1:
                data = np.repeat(data, 3, axis=0)

            data = np.moveaxis(data, 0, -1)   # (bands, H, W) -> (H, W, 3)

            if data.dtype != np.uint8:
                lo, hi = data.min(), data.max()
                if hi > lo:
                    data = (data - lo) / (hi - lo) * 255
                data = np.clip(data, 0, 255).astype(np.uint8)

            return data

    except Exception as exc:
        print(f"Could not load colour-relief: {exc}")
        return None


def create_terrain_mesh(elevation: np.ndarray, t, vert_exag: float) -> pv.PolyData:
    """
    Build a PyVista StructuredGrid from an elevation grid.
    Returns a smooth triangulated surface.
    """
    rows, cols = elevation.shape
    ci, ri     = np.meshgrid(np.arange(cols), np.arange(rows))

    x = t.c + (ci + 0.5) * t.a + (ri + 0.5) * t.b
    y = t.f + (ci + 0.5) * t.d + (ri + 0.5) * t.e
    z = elevation * vert_exag

    print(f"\nBuilding mesh ({cols}x{rows} = {cols*rows:,} vertices) ...")
    grid    = pv.StructuredGrid(x.T, y.T, z.T)
    terrain = grid.extract_surface().triangulate()
    terrain.compute_normals(cell_normals=False, point_normals=True, inplace=True)
    print(f"  Triangles: {terrain.n_cells:,}")
    return terrain


def apply_colours(terrain: pv.PolyData, color_image, elevation: np.ndarray) -> str:
    """Attach per-vertex RGB or elevation scalars. Returns the scalar name."""
    if color_image is not None:
        print("\nApplying colour-relief ...")
        # StructuredGrid is transposed - match colour array orientation
        terrain.point_data["RGB"] = color_image.transpose(1, 0, 2).reshape(-1, 3)
        return "RGB"

    print("\nUsing elevation-based colouring.")
    terrain.point_data["Elevation"] = terrain.points[:, 2]
    return "Elevation"


def _sample_terrain_z(elevation: np.ndarray, crop_t, vert_exag: float,
                      wx: float, wy: float) -> float:
    """
    Bilinear-sample the exaggerated terrain height at world coords (wx, wy).
    This is how the camera knows the ground height beneath it.
    """
    rows, cols = elevation.shape
    inv = ~crop_t
    cf, rf = inv * (wx, wy)
    cf -= 0.5   # pixel-centre convention
    rf -= 0.5

    c0 = int(np.clip(np.floor(cf), 0, cols - 2))
    r0 = int(np.clip(np.floor(rf), 0, rows - 2))
    dc = float(np.clip(cf - c0, 0, 1))
    dr = float(np.clip(rf - r0, 0, 1))

    z = (elevation[r0,     c0    ] * (1 - dc) * (1 - dr) +
         elevation[r0,     c0 + 1] *      dc  * (1 - dr) +
         elevation[r0 + 1, c0    ] * (1 - dc) *      dr  +
         elevation[r0 + 1, c0 + 1] *      dc  *      dr)

    return float(z) * vert_exag


def build_camera_path(cx: float, cy: float, radius_m: float,
                      elevation: np.ndarray, crop_t,
                      vert_exag: float, clearance: float,
                      frames: int) -> tuple:
    """
    Terrain-following drone flythrough.

    The camera samples the actual terrain height at each position and flies
    'clearance' metres above it.  It looks forward along the flight path at
    ground level + a small offset, giving a true nap-of-the-earth feel.
    """
    # Fly within the inner 60% of the terrain to avoid edges
    span = radius_m * 0.6
    positions, focal_points = [], []

    for i in range(frames):
        t  = i / max(frames - 1, 1)
        st = 3*t**2 - 2*t**3                           # smoothstep ease-in/out

        # Camera XY: diagonal line across the terrain
        cam_x = cx + (-span + st * 2 * span)
        cam_y = cy + (-span + st * 2 * span)

        # Sample terrain height directly below the camera
        ground_z = _sample_terrain_z(elevation, crop_t, vert_exag, cam_x, cam_y)
        cam_z    = ground_z + clearance

        # Look-ahead point (further along the path)
        lt      = min(st + 0.15, 1.0)
        look_x  = cx + (-span + lt * 2 * span)
        look_y  = cy + (-span + lt * 2 * span)
        look_z  = _sample_terrain_z(elevation, crop_t, vert_exag, look_x, look_y)
        # Look slightly above the terrain ahead (not into the ground)
        focal_z = look_z + clearance * 0.2

        positions.append(np.array([cam_x, cam_y, cam_z]))
        focal_points.append(np.array([look_x, look_y, focal_z]))

    print(f"  Camera Z range: {min(p[2] for p in positions):.0f} - "
          f"{max(p[2] for p in positions):.0f} m")
    print(f"  Ground Z range: {min(p[2] for p in positions) - clearance:.0f} - "
          f"{max(p[2] for p in positions) - clearance:.0f} m")

    return positions, focal_points


def render_video(terrain: pv.PolyData, scalar_name: str,
                 cx: float, cy: float, radius_m: float,
                 elevation: np.ndarray, crop_t, vert_exag: float,
                 output_path: str) -> None:
    """Render all frames off-screen and encode an MP4 with libx264."""
    total_frames = FPS * DURATION_SECONDS
    print(f"\nRendering {total_frames} frames at {VIDEO_WIDTH}x{VIDEO_HEIGHT} ...")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    plotter = pv.Plotter(off_screen=True, window_size=(VIDEO_WIDTH, VIDEO_HEIGHT))

    if scalar_name == "RGB":
        plotter.add_mesh(terrain, scalars="RGB", rgb=True, smooth_shading=True)
    else:
        plotter.add_mesh(terrain, scalars="Elevation", cmap="terrain", smooth_shading=True)

    # Sky gradient so you can tell ground from background
    plotter.set_background("#1a1a2e", top="#87CEEB")

    # Terrain Z stats for light positioning
    z_min = float(terrain.points[:, 2].min())
    z_max = float(terrain.points[:, 2].max())
    z_mid = (z_min + z_max) / 2

    # Low-angle key light — long shadows reveal every bump and ridge
    plotter.add_light(pv.Light(
        position=(cx - radius_m * 1.5, cy + radius_m * 0.5, z_max + 200),
        focal_point=(cx, cy, z_mid),
        color="#fff5e6",
        intensity=2.0,
        positional=False,
    ))
    # Soft fill from opposite side
    plotter.add_light(pv.Light(
        position=(cx + radius_m, cy - radius_m, z_max + radius_m),
        focal_point=(cx, cy, z_mid),
        color="#c8d8f0",
        intensity=0.4,
        positional=False,
    ))

    positions, focal_points = build_camera_path(
        cx, cy, radius_m, elevation, crop_t, vert_exag,
        DRONE_CLEARANCE_M, total_frames
    )

    writer = imageio.get_writer(
        output_path, fps=FPS,
        codec="libx264",
        quality=8,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    try:
        for i in range(total_frames):
            if i % 10 == 0:
                print(f"  Frame {i+1}/{total_frames}")
            plotter.camera.position    = positions[i]
            plotter.camera.focal_point = focal_points[i]
            plotter.camera.up          = (0, 0, 1)
            writer.append_data(plotter.screenshot(return_img=True))
    finally:
        writer.close()
        plotter.close()

    print(f"\nVideo saved: {output_path}")


def main() -> None:
    print("=" * 60)
    print("  DEPTH WIZARD - TERRAIN FLY-THROUGH")
    print("=" * 60)

    if not os.path.exists(DEM_PATH):
        raise FileNotFoundError(f"DEM not found: {DEM_PATH}")

    # Load DEM
    elevation, crop_t, utm_crs, cx, cy = load_dem_crop(
        DEM_PATH, LATITUDE, LONGITUDE, RADIUS_KM, MAX_GRID_SIZE
    )
    elevation, elev_min, elev_max = normalize_elevation(elevation)

    # Auto-compute vertical exaggeration from actual terrain relief
    radius_m  = RADIUS_KM * 1000
    vert_exag = compute_vert_exag(elev_min, elev_max)

    # Load colour texture
    color_image = load_color_relief(
        COLOR_RELIEF_PATH, LATITUDE, LONGITUDE, RADIUS_KM,
        utm_crs, cx, cy, elevation.shape
    )

    # Build 3-D mesh
    terrain     = create_terrain_mesh(elevation, crop_t, vert_exag)
    scalar_name = apply_colours(terrain, color_image, elevation)

    # Render video
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    render_video(
        terrain, scalar_name, cx, cy,
        radius_m=radius_m,
        elevation=elevation, crop_t=crop_t, vert_exag=vert_exag,
        output_path=os.path.join(OUTPUT_DIR, "terrain_flythrough.mp4"),
    )

    print("\n" + "=" * 60)
    print("  FLY-THROUGH COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()