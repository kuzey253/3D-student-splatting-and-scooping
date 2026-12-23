"""Does a merged group of splats need a view-dependent opacity? (render-time test on trained models, no training)

Small splats are grouped by a world-space voxel grid. Every group becomes one Gaussian whose mean, covariance and
colour are the same in all arms; the arms differ only in how much area the merged Gaussian covers:

  area_static   sum of the members' ellipsoid surfaces over the group's surface (Hierarchical 3DGS, area kept)
  area_literal  the same ratio used as a falloff that may exceed 1 (Hierarchical 3DGS as published)
  indep         1 - prod(1 - alpha_i) (NanoGS: the members are independent)
  constant      mean over training views of the directional ratio (best-informed view-independent opacity)
  area_view     sum of the members' projected areas in this view (projection, but no occlusion)
  directional   true covered area of the group rendered alone in this view (best case of the idea)
  dir_colour    directional + the group's own composited colour in this view

A covered-area ratio r <= 1 becomes the opacity; for r > 1 the opacity is 1 and the covariance grows by r, so the
area is kept. References: the unmerged model and its full-resolution render, box-downsampled (ss).

    PYTHONPATH=../ext_window python scripts/group_merge_probe.py --model <run>/model --out <file.json> [--check]
"""
import argparse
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
from scripts.window_eval import pipe  # noqa: E402
from t_renderer import render  # noqa: E402
from utils.sh_utils import eval_sh  # noqa: E402

STATIC_ARMS = ["area_static", "area_literal", "indep", "constant"]
VIEW_ARMS = ["area_view", "directional", "dir_colour"]
SKIP_ALPHA = 1.0 / 255.0                   # the rasterizer ignores smaller alphas
CUTOFF = 2.0 * math.log(255.0)             # squared Mahalanobis radius where alpha = 1 falls to 1/255
PAD = 64                                   # pixels kept around the image, so border groups are not cut
PAIRS_PER_CHUNK = 20_000_000
WINDOWS = 4


class SplatSet:
    """The part of NTModel's interface that render() and project() use, with explicit covariances."""

    def __init__(self, xyz, cov6, opacity, sign, nu):
        count = xyz.shape[0]
        self.get_xyz = xyz
        self.cov6 = cov6
        self.get_opacity = opacity.reshape(-1, 1)
        self.get_negative = sign.reshape(-1, 1)
        self.get_nu_degree = torch.full((count, 1), nu, device=xyz.device)
        self.get_features = torch.zeros(count, 1, 3, device=xyz.device)
        self.max_sh_degree = 0
        self.active_sh_degree = 0

    def get_covariance(self, scaling_modifier=1, filter_3D=False):
        return self.cov6


def cov6_to_matrix(c):
    rows = torch.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 1], c[:, 3], c[:, 4], c[:, 2], c[:, 4], c[:, 5]], 1)
    return rows.view(-1, 3, 3)


def matrix_to_cov6(m):
    return torch.stack([m[:, 0, 0], m[:, 0, 1], m[:, 0, 2], m[:, 1, 1], m[:, 1, 2], m[:, 2, 2]], 1)


def ellipsoid_surface(scales):
    """Surface of an ellipsoid with the given semi-axes (Knud Thomsen's approximation)."""
    p = 1.6075
    a, b, c = (scales ** p).unbind(1)
    return 4.0 * math.pi * ((a * b + a * c + b * c) / 3.0) ** (1.0 / p)


def view_colours(model, camera):
    features = model.get_features.transpose(1, 2)
    direction = F.normalize(model.get_xyz - camera.camera_center[None], dim=1)
    return torch.clamp_min(eval_sh(model.active_sh_degree, features, direction) + 0.5, 0.0)


def sum_by_group(values, group, count):
    out = torch.zeros((count,) + values.shape[1:], dtype=values.dtype, device=values.device)
    return out.index_add_(0, group, values)


class Grouping:
    """Voxel groups of the small visible splats, and the view-independent part of the merged Gaussians."""

    def __init__(self, model, cell):
        self.model = model
        scales = model.get_scaling
        # SSS stores the sign in the opacity itself (tanh), get_negative is always 1
        self.signed_opacity = model.get_opacity.reshape(-1) * model.get_negative.reshape(-1)
        alive = self.signed_opacity.abs() >= SKIP_ALPHA
        small = scales.max(1).values < 0.5 * cell
        group = self._voxel_groups(model.get_xyz, alive & small, self.signed_opacity, cell)
        self.member = (group >= 0).nonzero()[:, 0]
        self.single = (alive & (group < 0)).nonzero()[:, 0]
        self.alive_count = int(alive.sum())
        self.group = group[self.member]
        self.count = int(self.group.max()) + 1
        self._merge_moments(scales)

    @staticmethod
    def _voxel_groups(xyz, candidate, signed_opacity, cell):
        """Group id per splat; -1 for splats left alone (alone in the voxel, or no positive member)."""
        index = candidate.nonzero()[:, 0]
        _, voxel = torch.unique(torch.floor(xyz[index] / cell).long(), dim=0, return_inverse=True)
        count = int(voxel.max()) + 1
        members = torch.bincount(voxel, minlength=count)
        positives = torch.bincount(voxel[signed_opacity[index] > 0], minlength=count)
        valid = (members >= 2) & (positives >= 1)
        new_id = torch.cumsum(valid.long(), 0) - 1
        group = torch.full((xyz.shape[0],), -1, dtype=torch.long, device=xyz.device)
        group[index] = torch.where(valid[voxel], new_id[voxel], torch.full_like(voxel, -1))
        return group

    def _merge_moments(self, scales):
        """Mean and covariance from the positive members, weighted by opacity x surface."""
        surface = ellipsoid_surface(scales[self.member])
        mass = self.signed_opacity[self.member] * surface
        weight = mass.clamp_min(0.0)
        self.weight = weight / sum_by_group(weight, self.group, self.count)[self.group]
        xyz = self.model.get_xyz[self.member]
        self.mean = sum_by_group(self.weight[:, None] * xyz, self.group, self.count)
        offset = xyz - self.mean[self.group]
        cov = cov6_to_matrix(self.model.get_covariance(1.0)[self.member])
        cov = cov + offset[:, :, None] * offset[:, None, :]
        self.cov = sum_by_group(self.weight[:, None, None] * cov, self.group, self.count)
        axes = torch.linalg.eigvalsh(self.cov.double()).clamp_min(1e-14).sqrt().float()
        self.static_ratio = {
            "area_static": sum_by_group(mass, self.group, self.count) / ellipsoid_surface(axes),
            "indep": 1.0 - torch.exp(sum_by_group(torch.log1p(-self.signed_opacity[self.member].clamp(-0.99, 0.99)),
                                                  self.group, self.count)),
        }

    def group_colours(self, colours):
        return sum_by_group(self.weight[:, None] * colours[self.member], self.group, self.count)

    def merged_set(self, ratio, keep_area=True):
        """All splats of the merged model for one covered-area ratio per group."""
        ratio = ratio.clamp_min(0.0)
        grow = ratio.clamp_min(1.0) if keep_area else torch.ones_like(ratio)
        opacity = ratio.clamp_max(1.0) if keep_area else ratio
        single = self.single
        xyz = torch.cat([self.mean, self.model.get_xyz[single]])
        cov6 = torch.cat([matrix_to_cov6(self.cov * grow[:, None, None]), self.model.get_covariance(1.0)[single]])
        all_opacity = torch.cat([opacity, self.model.get_opacity.reshape(-1)[single]])
        sign = torch.cat([torch.ones_like(opacity), self.model.get_negative.reshape(-1)[single]])
        return SplatSet(xyz, cov6, all_opacity, sign, float(self.model.get_nu_degree.max()))


def splat_pixel_pairs(screen, ids):
    """(splat, x, y) for every pixel centre inside the bounding boxes of the splats ids, on the padded image."""
    radius_x = torch.sqrt(CUTOFF * screen.cov[ids, 0])
    radius_y = torch.sqrt(CUTOFF * screen.cov[ids, 2])
    x0 = torch.ceil(screen.mu[ids, 0] - radius_x).clamp(-PAD, screen.W + PAD).long()
    x1 = torch.floor(screen.mu[ids, 0] + radius_x).clamp(-PAD - 1, screen.W + PAD - 1).long()
    y0 = torch.ceil(screen.mu[ids, 1] - radius_y).clamp(-PAD, screen.H + PAD).long()
    y1 = torch.floor(screen.mu[ids, 1] + radius_y).clamp(-PAD - 1, screen.H + PAD - 1).long()
    width = (x1 - x0 + 1).clamp_min(0)
    pairs = width * (y1 - y0 + 1).clamp_min(0)
    local = torch.repeat_interleave(torch.arange(ids.shape[0], device=ids.device), pairs)
    first = torch.cumsum(pairs, 0) - pairs
    offset = torch.arange(local.shape[0], device=ids.device) - first[local]
    return ids[local], x0[local] + offset % width[local], y0[local] + offset // width[local]


def composite_chunk(screen, ids, group, rank):
    """Front-to-back weights of the splats ids inside their own group, per full-resolution pixel."""
    splat, x, y = splat_pixel_pairs(screen, ids)
    dx = x - screen.mu[splat, 0]
    dy = y - screen.mu[splat, 1]
    cov = screen.cov[splat]
    q = (cov[:, 2] * dx * dx - 2.0 * cov[:, 1] * dx * dy + cov[:, 0] * dy * dy) / screen.det[splat]
    alpha = (screen.o[splat] * torch.exp(-0.5 * q)).clamp(-0.99, 0.99)
    used = alpha.abs() >= SKIP_ALPHA
    splat, x, y, alpha = splat[used], x[used], y[used], alpha[used]
    stride = screen.W + 2 * PAD
    key = group[splat] * (stride * (screen.H + 2 * PAD)) + (y + PAD) * stride + (x + PAD)
    order = torch.argsort(rank[splat])
    order = order[torch.argsort(key[order], stable=True)]
    splat, alpha, key = splat[order], alpha[order], key[order]
    log_left = torch.log1p(-alpha)
    before = torch.cumsum(log_left, 0) - log_left
    is_first = torch.ones_like(key, dtype=torch.bool)
    is_first[1:] = key[1:] != key[:-1]
    segment = torch.cumsum(is_first.long(), 0) - 1
    weight = alpha * torch.exp(before - before[is_first][segment])
    return splat, key, weight


def chunks_of_whole_groups(screen, group):
    """Splat ids sorted by group, split where the pair budget is reached, never inside a group."""
    order = torch.argsort(group, stable=True)
    box = 4.0 * CUTOFF * torch.sqrt(screen.cov[order, 0] * screen.cov[order, 2]) + 1.0
    budget = (torch.cumsum(box, 0) / PAIRS_PER_CHUNK).long()
    group_sorted = group[order]
    is_first = torch.ones_like(group_sorted, dtype=torch.bool)
    is_first[1:] = group_sorted[1:] != group_sorted[:-1]
    chunk = budget[is_first][torch.cumsum(is_first.long(), 0) - 1]
    sizes = torch.unique_consecutive(chunk, return_counts=True)[1].tolist()
    return torch.split(order, sizes)


def group_coverage(screen, group, count):
    """Area (full-resolution px^2) every group covers when rendered alone, and its composited colour x area."""
    rank = torch.empty_like(group)
    rank[torch.argsort(screen.depth, stable=True)] = torch.arange(group.shape[0], device=group.device)
    area = torch.zeros(count, dtype=torch.float64, device=group.device)
    colour = torch.zeros(count, 3, dtype=torch.float64, device=group.device)
    for ids in chunks_of_whole_groups(screen, group):
        splat, _, weight = composite_chunk(screen, ids, group, rank)
        area.index_add_(0, group[splat], weight)
        colour.index_add_(0, group[splat], weight[:, None] * screen.col[splat])
    return area, colour


def directional_quantities(grouping, camera):
    """Covered-area ratios of the groups in one view (full-resolution camera), and the composited colour."""
    screen = project(grouping.model, camera)
    group_of_splat = torch.full((grouping.model.get_xyz.shape[0],), -1, dtype=torch.long, device="cuda")
    group_of_splat[grouping.member] = grouping.group
    selected = group_of_splat[screen.keep] >= 0
    group = group_of_splat[screen.keep][selected]
    for name in ("mu", "cov", "o", "col", "depth", "det"):
        setattr(screen, name, getattr(screen, name)[selected])
    area, colour = group_coverage(screen, group, grouping.count)
    summed = sum_by_group(screen.o * 2.0 * math.pi * torch.sqrt(screen.det), group, grouping.count)
    parent = project(grouping.merged_set(torch.ones(grouping.count, device="cuda")), camera)
    is_group = parent.keep < grouping.count
    parent_area = torch.full((grouping.count,), math.inf, dtype=torch.float64, device="cuda")
    parent_area[parent.keep[is_group]] = 2.0 * math.pi * torch.sqrt(parent.det[is_group])
    return {
        "directional": (area / parent_area).float(),
        "area_view": (summed / parent_area).float(),
        "colour": (colour / area.clamp_min(1e-6)[:, None]).clamp(0.0, 1.0).float(),
        "has_colour": area > 1e-3,
    }


def splat_pipe(window):
    settings = pipe(window=window)
    settings.compute_cov3D_python = True
    return settings


def psnr(image, target):
    mse = ((image.clamp(0, 1) - target.clamp(0, 1)) ** 2).mean().item()
    return -10.0 * math.log10(max(mse, 1e-12))


def full_resolution(cameras):
    widest = max(c.image_width for c in cameras)
    return [c for c in cameras if c.image_width == widest]


def constant_ratio(grouping, cameras):
    total = torch.zeros(grouping.count, device="cuda")
    for camera in cameras:
        total += directional_quantities(grouping, camera)["directional"]
    return total / len(cameras)


def pixel_in_world(cameras, centre, level):
    """World size of one pixel at 1 / 2^level resolution, at the median distance of the cameras from the object."""
    sizes = []
    for camera in cameras:
        distance = (camera.camera_center - centre).norm().item()
        sizes.append(2.0 * distance * math.tan(camera.FoVx * 0.5) / (camera.image_width / 2 ** level))
    return sorted(sizes)[len(sizes) // 2]


def check(model, camera):
    """All splats as one group must reproduce the CUDA point render at full resolution."""
    background = torch.zeros(3, device="cuda")
    target = render(camera, model, pipe(), background)["render"]
    screen = project(model, camera)
    group = torch.zeros(screen.mu.shape[0], dtype=torch.long, device="cuda")
    rank = torch.empty_like(group)
    rank[torch.argsort(screen.depth, stable=True)] = torch.arange(group.shape[0], device="cuda")
    stride = screen.W + 2 * PAD
    image = torch.zeros(stride * (screen.H + 2 * PAD), 3, dtype=torch.float64, device="cuda")
    splat, key, weight = composite_chunk(screen, torch.arange(group.shape[0], device="cuda"), group, rank)
    image.index_add_(0, key, weight[:, None] * screen.col[splat])
    image = image.view(-1, stride, 3)[PAD:-PAD, PAD:-PAD].permute(2, 0, 1)
    print(f"CHECK composite vs CUDA point render: {psnr(image.float(), target):.1f} dB", flush=True)


def evaluate_view(grouping, constant, cameras, levels):
    """PSNR of every arm for the scales of one test view: {level: {arm: (vs ground truth, vs ss)}}."""
    model = grouping.model
    white = torch.ones(3, device="cuda")
    target = cameras[0].original_image[:3].cuda().clamp(0, 1)
    supersampled = render(cameras[0], model, pipe(), white)["render"].clamp(0, 1)
    view = directional_quantities(grouping, cameras[0])
    ratios = dict(grouping.static_ratio, constant=constant, area_view=view["area_view"],
                  directional=view["directional"], dir_colour=view["directional"])
    ratios["area_literal"] = ratios["area_static"]
    out = {}
    for level in levels:
        camera = cameras[level]
        gt_small = F.avg_pool2d(target[None], 2 ** level)[0]
        ss_small = F.avg_pool2d(supersampled[None], 2 ** level)[0]
        colours = view_colours(model, camera)
        group_colour = grouping.group_colours(colours)
        composited = torch.where(view["has_colour"][:, None], view["colour"], group_colour)
        scores = {"ss": (psnr(ss_small, gt_small), math.inf)}
        image = render(camera, model, pipe(window=WINDOWS), white)["render"]
        scores["unmerged"] = (psnr(image, gt_small), psnr(image, ss_small))
        for arm in STATIC_ARMS + VIEW_ARMS:
            splats = grouping.merged_set(ratios[arm], keep_area=arm != "area_literal")
            own = composited if arm == "dir_colour" else group_colour
            all_colours = torch.cat([own, colours[grouping.single]])
            image = render(camera, splats, splat_pipe(WINDOWS), white, override_color=all_colours)["render"]
            scores[arm] = (psnr(image, gt_small), psnr(image, ss_small))
        out[level] = scores
    return out


def mean_scores(per_view, level):
    arms = per_view[0][level].keys()
    return {arm: [sum(v[level][arm][i] for v in per_view) / len(per_view) for i in range(2)] for arm in arms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--cells", type=float, nargs="+", default=[1.0, 0.5], help="voxel size in 1/8-resolution pixels")
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3], help="2 = 1/4, 3 = 1/8 resolution")
    parser.add_argument("--step", type=int, default=5, help="use every step-th test view")
    parser.add_argument("--train_step", type=int, default=5, help="training views averaged by the constant arm")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = eval((args.model / "cfg_args").read_text())
    cfg.data_device = "cpu"
    result = {}
    with torch.no_grad():
        model = NTModel(cfg.sh_degree, cfg.nu_degree)
        scene = Scene_nt(cfg, model, load_iteration=args.iteration, shuffle=False)
        test = scene.getTestCameras()
        train = full_resolution(scene.getTrainCameras())[::args.train_step]
        if args.check:
            check(model, test[0])
            torch.cuda.empty_cache()
        centre = model.get_xyz[model.get_opacity.reshape(-1) >= SKIP_ALPHA].median(0).values
        pixel = pixel_in_world(train, centre, 3)
        for cell in args.cells:
            grouping = Grouping(model, cell * pixel)
            constant = constant_ratio(grouping, train)
            views = [evaluate_view(grouping, constant, test[4 * v:4 * v + 4], args.levels)
                     for v in range(0, len(test) // 4, args.step)]
            result[str(cell)] = {
                "alive": grouping.alive_count,
                "grouped": grouping.member.shape[0],
                "negative_grouped": int((grouping.signed_opacity[grouping.member] < 0).sum()),
                "negative_alive": int((grouping.signed_opacity <= -SKIP_ALPHA).sum()),
                "groups": grouping.count,
                "splats_after": grouping.count + grouping.single.shape[0],
                "views": len(views),
                "scores": {str(level): mean_scores(views, level) for level in args.levels},
            }
            print(cell, json.dumps(result[str(cell)]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print("GROUP_MERGE_PROBE=OK")


if __name__ == "__main__":
    main()
