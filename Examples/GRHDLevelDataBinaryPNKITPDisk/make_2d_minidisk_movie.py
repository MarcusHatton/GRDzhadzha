#!/usr/bin/env python3
"""Render atomic planar density snapshots, including restarted run segments."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
import numpy as np

from validate_benchmark import summary


def load_frame(path, config):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    n, dx = int(config["num_cells"]), float(config["dx"])
    if data.dtype.names != ("time", "x", "y", "sigma") or len(data) != n*n:
        raise ValueError("incomplete or unexpected snapshot: " + str(path))
    if not all(np.all(np.isfinite(data[key])) for key in data.dtype.names):
        raise ValueError("nonfinite snapshot: " + str(path))
    axis = (np.arange(n)+0.5-n/2)*dx
    if not (np.allclose(data["x"], np.tile(axis, n), rtol=0, atol=dx*1e-10)
            and np.allclose(data["y"], np.repeat(axis, n), rtol=0, atol=dx*1e-10)):
        raise ValueError("snapshot grid or ordering differs from metadata")
    if np.any(data["sigma"] <= 0) or np.any(data["time"] != data["time"][0]):
        raise ValueError("invalid density or inconsistent snapshot time")
    return float(data["time"][0]), data["sigma"].reshape(n, n)/float(config["rho_peak"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_dir", type=Path)
    parser.add_argument("frames_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--last-frame", type=int)
    parser.add_argument("--ffmpeg", type=Path,
                        default=Path("/home/mjhatto/GRChombo/tools/ffmpeg-imageio-v4.2.2"))
    args = parser.parse_args()
    config = summary(args.metadata_dir)
    if config.get("initial_data") != "minidisks" or int(config["num_z_cells"]) != 1:
        parser.error("requires planar minidisk metadata")
    if args.fps <= 0 or args.output.exists():
        parser.error("fps must be positive and output must not already exist")
    if args.first_frame < 0 or (args.last_frame is not None and args.last_frame < args.first_frame):
        parser.error("invalid frame range")
    # Latest completed write wins when a requeue repeats frames after a checkpoint.
    selected = {}
    for directory in args.frames_dirs:
        for path in directory.glob("frame_*_density.csv"):
            index = int(path.name.split("_")[1])
            if index not in selected or path.stat().st_mtime_ns > selected[index].stat().st_mtime_ns:
                selected[index] = path
    indices = sorted(i for i in selected if i >= args.first_frame and
                     (args.last_frame is None or i <= args.last_frame))
    if len(indices) < 2 or indices != list(range(indices[0], indices[-1]+1)):
        parser.error("need at least two contiguous, complete frames")
    diagnostics = {}
    for directory in args.frames_dirs:
        path = directory.parent/"leveldata_binary_pn_kitp_disk_diagnostics.csv"
        if path.exists():
            with path.open() as stream:
                diagnostics[directory] = list(csv.DictReader(stream))
    period, a = float(config["binary_period"]), float(config["separation"])
    half = 0.5*float(config["domain_length"])/a
    masses = [float(config["mass_1"]), float(config["mass_2"])]
    radii = [masses[1]/sum(masses), -masses[0]/sum(masses)]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.subplots_adjust(left=0.11, right=0.86, bottom=0.14, top=0.86)
    first = load_frame(selected[indices[0]], config)
    im = ax.imshow(np.log10(first[1]), origin="lower", extent=(-half, half, -half, half),
                   cmap="magma", norm=Normalize(-3, 0.5), interpolation="nearest")
    ax.set(xlabel="x/a", ylabel="y/a", aspect="equal")
    fig.colorbar(im, ax=ax, label=r"$\log_{10}(\Sigma/\Sigma_0)$", extend="both")
    title = fig.suptitle("")
    note = fig.text(0.5, 0.025, "", ha="center", fontsize=9)
    markers, circles = [], []
    for mass in masses:
        markers.append(ax.plot([], [], "+", color="white", markersize=8)[0])
        circle = Circle((0, 0), float(config["sink_size"])*mass/a,
                        fill=False, edgecolor="white", linestyle="--", linewidth=0.8)
        ax.add_patch(circle)
        circles.append(circle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.stem+".partial.mp4")
    if temporary.exists():
        raise ValueError("partial output already exists: " + str(temporary))
    matplotlib.rcParams["animation.ffmpeg_path"] = str(args.ffmpeg)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=[
        "-threads", "1", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    previous, manifest = -np.inf, []
    with writer.saving(fig, str(temporary), dpi=120):
        for index in indices:
            path = selected[index]
            time, density = load_frame(path, config)
            if time <= previous:
                raise ValueError("snapshot times must increase strictly")
            previous = time
            im.set_data(np.log10(density))
            phase = float(config["binary_phase"])+float(config["binary_angular_velocity"])*(time+float(config["binary_time"]))
            for marker, circle, radius in zip(markers, circles, radii):
                x, y = radius*np.cos(phase), radius*np.sin(phase)
                marker.set_data([x], [y])
                circle.center = (x, y)
            title.set_text("Inviscid minidisks: t/P = {:.3f}\n{} x {} cells; sinks on; no boundary inflow".format(
                time/period, config["num_cells"], config["num_cells"]))
            records = diagnostics.get(path.parent, [])
            matches = [r for r in records if abs(float(r["time"])-time) < period*1e-9]
            if matches:
                row = matches[-1]
                note.set_text("M/M(initial) = {:.3f}    Recovery failures: {}    Conserved resets: {}".format(
                    float(row["mass"])/float(config["initial_mass"]), row["failed_recoveries"], row["conserved_resets"]))
            else:
                note.set_text("Diagnostics unavailable for this frame")
            writer.grab_frame()
            if index in (indices[0], indices[len(indices)//2], indices[-1]):
                fig.savefig(args.preview_dir/"frame_{:04d}.png".format(index), dpi=120)
            manifest.append({"frame": index, "orbits": time/period, "source": str(path.resolve())})
            if len(manifest) % 50 == 0 or index == indices[-1]:
                print("Rendered {}/{} frames; t/P = {:.3f}".format(
                    len(manifest), len(indices), time/period), flush=True)
    plt.close(fig)
    temporary.rename(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Rendered {} frames, {:.6f} to {:.6f} orbits: {}".format(
        len(indices), manifest[0]["orbits"], manifest[-1]["orbits"], args.output))


if __name__ == "__main__":
    main()
