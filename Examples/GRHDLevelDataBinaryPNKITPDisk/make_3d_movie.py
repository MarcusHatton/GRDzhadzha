#!/usr/bin/env python3
"""Animate a fixed, completed range of KITP 3D projection snapshots."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import Normalize
import numpy as np

from plot_3d_density import image_grid


def read_projection(directory, frame, kind, coordinates, ranks, count):
    paths = sorted(directory.glob("frame_{:04d}_{}_rank*.csv".format(frame, kind)))
    if len(paths) != ranks:
        raise ValueError("frame {} {}: missing rank files".format(frame, kind))
    rows = {}
    for path in paths:
        with path.open() as stream:
            for raw in csv.DictReader(stream):
                row = {key: float(value) for key, value in raw.items()}
                if not all(math.isfinite(value) for value in row.values()):
                    raise ValueError("non-finite data in {}".format(path))
                key = tuple(row[name] for name in coordinates)
                if key in rows:
                    raise ValueError("duplicate cell in {}".format(path))
                rows[key] = row
    if len(rows) != count or len({row["time"] for row in rows.values()}) != 1:
        raise ValueError("frame {} {}: incomplete or inconsistent snapshot".format(frame, kind))
    return rows


def load_frame(args, frame):
    columns = read_projection(args.frames_dir, frame, "columns", ("x", "y"),
                              args.ranks, args.n * args.n)
    plane = read_projection(args.frames_dir, frame, "xz", ("x", "z"),
                            args.ranks, args.n * args.nz)
    time = next(iter(columns.values()))["time"]
    if time != next(iter(plane.values()))["time"]:
        raise ValueError("projection times do not match")
    ys = {row["y"] for row in plane.values()}
    if len(ys) != 1:
        raise ValueError("vertical slice contains multiple y coordinates")
    sigma, xy_extent = image_grid(columns, "sigma", args.dx, args.separation)
    rho, xz_extent = image_grid(plane, "rho", args.dx, args.separation)
    if sigma.shape != (args.n, args.n) or rho.shape != (args.nz, args.n):
        raise ValueError("unexpected projection shape")
    return (time, sigma / args.sigma0, rho * args.separation / args.sigma0,
            xy_extent, xz_extent, ys.pop() / args.separation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--last-frame", type=int, required=True,
                        help="Last known complete frame, inclusive; never follow live output")
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--nz", type=int, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--dx", type=float, required=True)
    parser.add_argument("--separation", type=float, required=True)
    parser.add_argument("--period", type=float, required=True)
    parser.add_argument("--sigma0", type=float, default=1.0)
    parser.add_argument("--vmin", type=float, default=1e-3)
    parser.add_argument("--sigma-max", type=float, default=10**0.5)
    parser.add_argument("--rho-max", type=float, default=10**0.5)
    parser.add_argument("--cmap", choices=tuple(matplotlib.colormaps), default="magma")
    parser.add_argument("--title", default="KITP 3D")
    parser.add_argument("--note", default="")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--ffmpeg", type=Path,
                        default=Path("/home/mjhatto/GRChombo/tools/ffmpeg-imageio-v4.2.2"))
    parser.add_argument("--preview-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.n, args.nz, args.ranks, args.stride, args.fps, args.dx,
           args.separation, args.period, args.sigma0, args.vmin) <= 0:
        parser.error("grid sizes, units, rates and density limits must be positive")
    if args.first_frame < 0 or args.last_frame < args.first_frame:
        parser.error("invalid frame range")
    if min(args.sigma_max, args.rho_max) <= args.vmin:
        parser.error("density maxima must exceed the minimum")
    if args.output.exists():
        parser.error("output already exists: {}".format(args.output))
    frames = list(range(args.first_frame, args.last_frame + 1, args.stride))
    first = load_frame(args, frames[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.stem + ".partial.mp4")
    if temporary.exists():
        parser.error("partial output already exists: {}".format(temporary))
    matplotlib.rcParams["animation.ffmpeg_path"] = str(args.ffmpeg)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.065, right=0.91, bottom=0.12, top=0.83, wspace=0.36)
    title = fig.suptitle("", fontsize=14)
    if args.note:
        fig.text(0.5, 0.025, args.note, ha="center", fontsize=9)
    panels = ((first[1], first[3], args.sigma_max, "Column density", "y/a",
               r"$\log_{10}(\Sigma/\Sigma_0)$"),
              (first[2], first[4], args.rho_max,
               "Vertical slice: y/a = {:.4f}".format(first[5]), "z/a",
               r"$\log_{10}[\rho/(\Sigma_0/a)]$"))
    images = []
    for ax, (data, extent, vmax, label, ylabel, units) in zip(axes, panels):
        images.append(ax.imshow(np.log10(data), origin="lower", extent=extent,
                                cmap=args.cmap, interpolation="nearest",
                                norm=Normalize(np.log10(args.vmin), np.log10(vmax))))
        ax.set(xlabel="x/a", ylabel=ylabel, title=label, aspect="equal")
        fig.colorbar(images[-1], ax=ax, fraction=0.045, pad=0.03,
                     label=units, extend="both")
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                         extra_args=["-threads", "1", "-crf", "19", "-pix_fmt",
                                     "yuv420p", "-movflags", "+faststart"],
                         metadata={"title": args.title + " density evolution"})
    previews = {frames[0], frames[len(frames) // 2], frames[-1]}
    previous_time = -np.inf
    with writer.saving(fig, str(temporary), dpi=120):
        for index, frame in enumerate(frames):
            data = first if index == 0 else load_frame(args, frame)
            if data[0] <= previous_time:
                raise ValueError("snapshot times are not strictly increasing")
            if data[3:] != first[3:]:
                raise ValueError("projection geometry changed")
            previous_time = data[0]
            for im, values in zip(images, data[1:3]):
                im.set_data(np.log10(values))
            title.set_text("{}: t/P = {:.2f}\n{} x {} x {} cells; logarithmic density".format(
                args.title, data[0] / args.period, args.n, args.n, args.nz))
            writer.grab_frame()
            if frame in previews:
                fig.savefig(str(args.preview_dir / "frame_{:04d}.png".format(frame)), dpi=120)
            if index % 20 == 0 or index == len(frames) - 1:
                print("Rendered {}/{} frames, t/P = {:.5f}".format(
                    index + 1, len(frames), data[0] / args.period), flush=True)
    plt.close(fig)
    temporary.rename(args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
