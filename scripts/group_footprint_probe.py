"""Does a merged group of splats need to know WHERE it covers, per view? (follow-up of group_merge_probe.py)

Same voxel groups in all arms; render-time only, best case (the view-dependent quantities are computed for the test
view itself):

  constant      static shape from all members, opacity and colour static (hard baseline of the first test)
  visible       static shape, opacity and colour from the members that are visible inside their group in the
                training views (best view-independent group)
  dir_colour    static shape, area and colour per view (best arm of the first test)
  footprint     area, centre, 2x2 spread and colour of the covered region per view (the idea)
  mask          the group's exact coverage at every full-resolution pixel, one colour per group and view, groups
                composited in depth order and box-downsampled (ceiling for any description of "where")

References: ss (full-resolution render, box-downsampled) and the unmerged model.

    PYTHONPATH=../ext_window python scripts/group_footprint_probe.py --model <run>/model --out <file.json> [--check]
"""
import argparse
import copy
import json
import math
import sys
from argparse import Namespace  # noqa: F401  (cfg_args is a Namespace literal)
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import Scene_nt  # noqa: E402
from scene.nt_model import NTModel  # noqa: E402
from scripts.blend_probe import project  # noqa: E402
from scripts.group_merge_probe import (  # noqa: E402
    PAD, SKIP_ALPHA, WINDOWS, Grouping, SplatSet, chunks_of_whole_groups, composite_chunk, cov6_to_matrix,
    full_resolution, matrix_to_cov6, mean_scores, pixel_in_world, psnr, splat_pipe, sum_by_group, view_colours)
from scripts.window_eval import pipe  # noqa: E402
from t_renderer import render  # noqa: E402

LEVELS = [2, 3]
MASK_BANDS = 8
MIN_AREA = 1e-3          # full-resolution px^2; groups covering less in a view are not drawn in that view
PIXEL_VARIANCE = 1.0 / 12.0


def select(screen, chosen):
    out = copy.copy(screen)
    for name in ("mu", "cov", "o", "col", "depth", "det", "keep"):
        setattr(out, name, getattr(screen, name)[chosen])
    return out


def depth_rank(depth):
    rank = torch.empty(depth.shape[0], dtype=torch.long, device=depth.device)
    rank[torch.argsort(depth, stable=True)] = torch.arange(depth.shape[0], device=depth.device)
    return rank


def pixel_position(key, group, screen):
    stride = screen.W + 2 * PAD
    pixel = key - group * (stride * (screen.H + 2 * PAD))
    return pixel % stride - PAD, pixel // stride - PAD


def member_screen(grouping, screen):
    """The grouped splats of a projected model and the group of each."""
    group_of_splat = torch.full((grouping.model.get_xyz.shape[0],), -1, dtype=torch.long, device="cuda")
    group_of_splat[grouping.member] = grouping.group
    group = group_of_splat[screen.keep]
    chosen = group >= 0
    return select(screen, chosen), group[chosen]


def group_footprints(grouping, camera):
    """Covered area, centre, 2x2 spread, colour and depth of every group rendered alone, and member visibility."""
    screen, group = member_screen(grouping, project(grouping.model, camera))
    rank = depth_rank(screen.depth)
    count = grouping.count
    zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device="cuda")  # noqa: E731
    area, first, second, colour, depth = zeros(count), zeros(count, 2), zeros(count, 3), zeros(count, 3), zeros(count)
    visible = zeros(grouping.model.get_xyz.shape[0])
    for ids in chunks_of_whole_groups(screen, group):
        splat, key, weight = composite_chunk(screen, ids, group, rank)
        owner = group[splat]
        x, y = pixel_position(key, owner, screen)
        area.index_add_(0, owner, weight)
        first.index_add_(0, owner, weight[:, None] * torch.stack([x, y], 1))
        second.index_add_(0, owner, weight[:, None] * torch.stack([x * x, x * y, y * y], 1))
        colour.index_add_(0, owner, weight[:, None] * screen.col[splat])
        depth.index_add_(0, owner, weight * screen.depth[splat])
        visible.index_add_(0, screen.keep[splat], weight)
    safe = area.clamp_min(MIN_AREA)
    mean = first / safe[:, None]
    spread = second / safe[:, None]
    spread_x = (spread[:, 0] - mean[:, 0] ** 2).clamp_min(1e-4) + PIXEL_VARIANCE
    spread_y = (spread[:, 2] - mean[:, 1] ** 2).clamp_min(1e-4) + PIXEL_VARIANCE
    limit = 0.99 * torch.sqrt(spread_x * spread_y)
    spread_xy = torch.minimum(torch.maximum(spread[:, 1] - mean[:, 0] * mean[:, 1], -limit), limit)
    return SimpleNamespace(area=area, mean=mean, spread=torch.stack([spread_x, spread_xy, spread_y], 1),
                           colour=(colour / safe[:, None]).clamp(0.0, 1.0).float(), depth=(depth / safe).float(),
                           drawn=area > MIN_AREA, visible=visible[grouping.member])


def parent_areas(grouping, camera):
    """Projected area 2 pi sqrt|cov| of the merged Gaussians; inf where a group is not on screen."""
    parent = project(grouping.merged_set(torch.ones(grouping.count, device="cuda")), camera)
    is_group = parent.keep < grouping.count
    area = torch.full((grouping.count,), math.inf, dtype=torch.float64, device="cuda")
    area[parent.keep[is_group]] = 2.0 * math.pi * torch.sqrt(parent.det[is_group])
    return area


def visible_grouping(grouping, visibility):
    """The same groups with mean, covariance and colour weights taken from the visible members."""
    out = copy.copy(grouping)
    weight = visibility.clamp_min(0.0).float() + 1e-6 * grouping.weight
    out.weight = weight / sum_by_group(weight, grouping.group, grouping.count)[grouping.group]
    xyz = grouping.model.get_xyz[grouping.member]
    out.mean = sum_by_group(out.weight[:, None] * xyz, grouping.group, grouping.count)
    offset = xyz - out.mean[grouping.group]
    cov = cov6_to_matrix(grouping.model.get_covariance(1.0)[grouping.member])
    cov = cov + offset[:, :, None] * offset[:, None, :]
    out.cov = sum_by_group(out.weight[:, None, None] * cov, grouping.group, grouping.count)
    return out


def static_groups(grouping, cameras):
    """(visible-member grouping, its constant ratio, the plain grouping's constant ratio) from the training views."""
    footprints = [group_footprints(grouping, camera) for camera in cameras]
    visible = visible_grouping(grouping, sum(f.visible for f in footprints))
    ratio = lambda g: sum(f.area / parent_areas(g, c) for f, c in zip(footprints, cameras)) / len(cameras)  # noqa: E731
    return visible, ratio(visible).float(), ratio(grouping).float()


def footprint_set(grouping, footprint, camera, full_camera):
    """Merged model whose groups project exactly to the per-view centre and spread (flat, image-parallel Gaussians)."""
    model, single = grouping.model, grouping.single
    tan_x, tan_y = math.tan(camera.FoVx * 0.5), math.tan(camera.FoVy * 0.5)
    width, height = full_camera.image_width, full_camera.image_height
    depth = footprint.depth.double()
    ndc_x = (footprint.mean[:, 0] + 0.5) * 2.0 / width - 1.0
    ndc_y = (footprint.mean[:, 1] + 0.5) * 2.0 / height - 1.0
    in_camera = torch.stack([ndc_x * tan_x * depth, ndc_y * tan_y * depth, depth], 1)
    to_world = torch.linalg.inv(camera.world_view_transform.double())
    centre = (torch.cat([in_camera, torch.ones_like(depth)[:, None]], 1) @ to_world)[:, :3]
    det = footprint.spread[:, 0] * footprint.spread[:, 2] - footprint.spread[:, 1] ** 2
    ratio = footprint.area / (2.0 * math.pi * torch.sqrt(det))
    grow = ratio.clamp_min(1.0)
    scale_x, scale_y = depth * 2.0 * tan_x / width, depth * 2.0 * tan_y / height
    lifted = torch.zeros(depth.shape[0], 3, 3, dtype=torch.float64, device="cuda")
    lifted[:, 0, 0] = grow * footprint.spread[:, 0] * scale_x ** 2
    lifted[:, 0, 1] = lifted[:, 1, 0] = grow * footprint.spread[:, 1] * scale_x * scale_y
    lifted[:, 1, 1] = grow * footprint.spread[:, 2] * scale_y ** 2
    rotation = to_world[:3, :3]
    world = rotation.t() @ lifted @ rotation
    drawn = footprint.drawn
    opacity = ratio.clamp(0.0, 1.0)[drawn].float()
    splats = SplatSet(
        torch.cat([centre[drawn].float(), model.get_xyz[single]]),
        torch.cat([matrix_to_cov6(world[drawn]).float(), model.get_covariance(1.0)[single]]),
        torch.cat([opacity, model.get_opacity.reshape(-1)[single]]),
        torch.ones(opacity.shape[0] + single.shape[0], device="cuda"), float(model.get_nu_degree.max()))
    return splats, footprint.colour[drawn]


def check_lifting(grouping, footprint, camera):
    """The flat Gaussians must project back to the requested centres."""
    splats, _ = footprint_set(grouping, footprint, camera, camera)
    screen = project(splats, camera)
    wanted = footprint.mean[footprint.drawn]
    is_group = screen.keep < wanted.shape[0]
    error = (screen.mu[is_group] - wanted[screen.keep[is_group]]).abs().max().item()
    print(f"CHECK largest centre error of the lifted groups: {error:.4f} px", flush=True)


def mask_render(model, camera, group_of_splat, count, group_colour=None, group_depth=None):
    """Full-resolution white-background image; each (group, pixel) coverage is exact, groups composite with 'over'."""
    screen = project(model, camera)
    group = group_of_splat[screen.keep]
    screen = select(screen, group >= 0)
    group = group[group >= 0]
    rank = depth_rank(screen.depth)
    stride = screen.W + 2 * PAD
    pixels = stride * (screen.H + 2 * PAD)
    colour = torch.zeros(count, 3, dtype=torch.float64, device="cuda")
    depth = torch.zeros(count, dtype=torch.float64, device="cuda")
    colour[group] = screen.col
    depth[group] = screen.depth.double()
    if group_colour is not None:
        colour[:group_colour.shape[0]] = group_colour.double()
        depth[:group_depth.shape[0]] = group_depth.double()
    group_rank = depth_rank(depth)
    keys, covers = [], []
    for ids in chunks_of_whole_groups(screen, group):
        _, key, weight = composite_chunk(screen, ids, group, rank)
        unique, inverse = torch.unique_consecutive(key, return_inverse=True)
        cover = torch.zeros(unique.shape[0], dtype=torch.float64, device="cuda").index_add_(0, inverse, weight)
        keys.append(unique)
        covers.append(cover)
    keys, covers = torch.cat(keys), torch.cat(covers).clamp(-0.99, 0.9999)
    image = torch.ones(pixels, 3, dtype=torch.float64, device="cuda")
    band = (keys % pixels) * MASK_BANDS // pixels
    for index in range(MASK_BANDS):
        chosen = band == index
        composite_groups(image, keys[chosen] % pixels, keys[chosen] // pixels, covers[chosen], group_rank, colour)
    return image.view(-1, stride, 3)[PAD:-PAD, PAD:-PAD].permute(2, 0, 1).float()


def composite_groups(image, pixel, owner, cover, group_rank, colour):
    order = torch.argsort(pixel * group_rank.shape[0] + group_rank[owner])
    pixel, owner, cover = pixel[order], owner[order], cover[order]
    if pixel.shape[0] == 0:
        return
    log_left = torch.log1p(-cover)
    before = torch.cumsum(log_left, 0) - log_left
    is_first = torch.ones_like(pixel, dtype=torch.bool)
    is_first[1:] = pixel[1:] != pixel[:-1]
    segment = torch.cumsum(is_first.long(), 0) - 1
    weight = cover * torch.exp(before - before[is_first][segment])
    # white background: image = 1 + sum of w (colour - 1)
    image.index_add_(0, pixel, weight[:, None] * (colour[owner] - 1.0))


def mask_groups(grouping):
    """Group id per splat for the mask arm: merged groups first, then every single splat as its own group."""
    group = torch.full((grouping.model.get_xyz.shape[0],), -1, dtype=torch.long, device="cuda")
    group[grouping.member] = grouping.group
    group[grouping.single] = grouping.count + torch.arange(grouping.single.shape[0], device="cuda")
    return group, grouping.count + grouping.single.shape[0]


def draw(camera, splats, group_colours, single_colours):
    white = torch.ones(3, device="cuda")
    colours = torch.cat([group_colours, single_colours])
    return render(camera, splats, splat_pipe(WINDOWS), white, override_color=colours)["render"]


def evaluate_view(grouping, static, cameras):
    visible, visible_ratio, constant_ratio = static
    model, full = grouping.model, cameras[0]
    white = torch.ones(3, device="cuda")
    target = full.original_image[:3].cuda().clamp(0, 1)
    supersampled = render(full, model, pipe(), white)["render"].clamp(0, 1)
    footprint = group_footprints(grouping, full)
    masked = mask_render(model, full, *mask_groups(grouping), footprint.colour, footprint.depth).clamp(0, 1)
    directional_ratio = (footprint.area / parent_areas(grouping, full)).float()
    out = {}
    for level in LEVELS:
        camera = cameras[level]
        shrink = lambda image: F.avg_pool2d(image[None], 2 ** level)[0]  # noqa: E731
        colours = view_colours(model, camera)
        singles = colours[grouping.single]
        flat, flat_colours = footprint_set(grouping, footprint, camera, full)
        images = {
            "ss": shrink(supersampled),
            "unmerged": render(camera, model, pipe(window=WINDOWS), white)["render"],
            "constant": draw(camera, grouping.merged_set(constant_ratio), grouping.group_colours(colours), singles),
            "visible": draw(camera, visible.merged_set(visible_ratio), visible.group_colours(colours), singles),
            "dir_colour": draw(camera, grouping.merged_set(directional_ratio), footprint.colour, singles),
            "footprint": draw(camera, flat, flat_colours, singles),
            "mask": shrink(masked),
        }
        gt, reference = shrink(target), shrink(supersampled)
        out[level] = {arm: (psnr(image, gt), psnr(image, reference)) for arm, image in images.items()}
    return out


def run_checks(model, grouping, camera):
    check_lifting(grouping, group_footprints(grouping, camera), camera)
    live = (grouping.signed_opacity.abs() >= SKIP_ALPHA).nonzero()[:, 0]
    alone = torch.full((model.get_xyz.shape[0],), -1, dtype=torch.long, device="cuda")
    alone[live] = torch.arange(live.shape[0], device="cuda")
    image = mask_render(model, camera, alone, live.shape[0])
    target = render(camera, model, pipe(), torch.ones(3, device="cuda"))["render"]
    print(f"CHECK mask render with one splat per group vs CUDA: {psnr(image, target):.1f} dB", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cell", type=float, default=1.0, help="voxel size in 1/8-resolution pixels")
    parser.add_argument("--step", type=int, default=10, help="use every step-th test view")
    parser.add_argument("--train_step", type=int, default=10, help="use every step-th training view")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = eval((args.model / "cfg_args").read_text())
    cfg.data_device = "cpu"
    with torch.no_grad():
        model = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, model, load_iteration=30000, shuffle=False)
        test = scene.getTestCameras()
        train = full_resolution(scene.getTrainCameras())[::args.train_step]
        centre = model.get_xyz[model.get_opacity.reshape(-1) >= SKIP_ALPHA].median(0).values
        grouping = Grouping(model, args.cell * pixel_in_world(train, centre, 3))
        if args.check:
            run_checks(model, grouping, test[0])
            torch.cuda.empty_cache()
        static = static_groups(grouping, train)
        views = [evaluate_view(grouping, static, test[4 * v:4 * v + 4]) for v in range(0, len(test) // 4, args.step)]
    result = {"alive": grouping.alive_count, "splats_after": grouping.count + grouping.single.shape[0],
              "views": len(views), "scores": {str(level): mean_scores(views, level) for level in LEVELS}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    print("GROUP_FOOTPRINT_PROBE=OK")


if __name__ == "__main__":
    main()
