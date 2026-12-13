"""Where does the temporal window gain? Error of a known blur, split by pixel class.

    python tw_edge_check.py -m <model dir>

A trained model is blurred by a known camera translation. The reference is the
mean of many sharp renders along that translation. Each approximation (window
passes, or the mean of a few renders) is compared with the reference inside two
pixel classes:

    edge : things at different depths cross each other during the exposure,
           so the occlusion relation changes
    flat : everything around the pixel moves together

The class comes from the image motion of each pixel over the exposure,
motion = blur_px * median_depth / depth, and from its spread (max - min) in a
fixed neighbourhood around the pixel.
"""
from argparse import ArgumentParser

import torch
import torch.nn.functional as F

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from gaussian_renderer.twindow import render_tw
from scene import Scene, GaussianModel
from scene.cameras import Camera

REFERENCE_RENDERS = 129
BLUR_SIZES_PX = (10.0, 20.0, 40.0)
WINDOW_COUNTS = (1, 2, 4)
RENDER_COUNTS = (5, 9)
# Vertical motion is this fraction of the horizontal one, so the blur is not axis-aligned.
VERTICAL_FRACTION = 0.3
# Neighbourhood for the motion spread. Fixed, so that the classes mean the same thing at every blur size.
NEIGHBOURHOOD_PX = 21
# Spread thresholds as a fraction of the blur size.
EDGE_MIN_SPREAD = 0.2
FLAT_MAX_SPREAD = 0.05
MIN_VALID_DEPTH = 1e-3
CLASSES = ("edge", "flat", "all")


def load_scene():
    parser = ArgumentParser()
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    return scene, gaussians, dataset, pipeline


def to_float_cuda_tensor(value):
    return torch.as_tensor(value, dtype=torch.float32, device="cuda")


def translated_camera(camera, offset):
    """Copy of the camera, moved by `offset` in camera space (scene units)."""
    return Camera(
        colmap_id=camera.colmap_id,
        R=to_float_cuda_tensor(camera.R),
        T=to_float_cuda_tensor(camera.T) + offset,
        FoVx=camera.FoVx,
        FoVy=camera.FoVy,
        image=camera.image,
        gt_alpha_mask=camera.gt_alpha_mask,
        image_name=camera.image_name,
        uid=camera.uid,
        data_device=camera.data_device,
    )


def local_spread(values, valid):
    """Max minus min of `values` over the neighbourhood of each pixel, ignoring invalid pixels."""
    pad = NEIGHBOURHOOD_PX // 2
    very_low = torch.full_like(values, -1e9)
    highest = F.max_pool2d(torch.where(valid, values, very_low)[None, None], NEIGHBOURHOOD_PX, 1, pad)
    lowest = -F.max_pool2d(torch.where(valid, -values, very_low)[None, None], NEIGHBOURHOOD_PX, 1, pad)
    return (highest - lowest)[0, 0]


def pixel_classes(depth, blur_px, median_depth):
    valid = depth > MIN_VALID_DEPTH
    motion = blur_px * median_depth / depth.clamp_min(MIN_VALID_DEPTH)
    spread = local_spread(motion, valid)
    return {
        "edge": valid & (spread > EDGE_MIN_SPREAD * blur_px),
        "flat": valid & (spread < FLAT_MAX_SPREAD * blur_px),
        "all": torch.ones_like(valid),
    }


def psnr_from_mse(mse):
    return -10.0 * torch.log10(torch.tensor(mse)).item()


class BlurExperiment:
    """Renders one test view under a known translation of `blur_px` pixels at the median depth."""

    def __init__(self, camera, blur_px, gaussians, dataset, pipeline):
        self.camera = camera
        self.gaussians = gaussians
        self.kernel_size = dataset.kernel_size
        self.pipeline = pipeline
        self.background = torch.zeros(3, device="cuda")

        depth = self.sharp(camera)["depth"].squeeze()
        median_depth = depth[depth > MIN_VALID_DEPTH].median().item()
        step = float(blur_px * median_depth / camera.focal_x)
        self.translation = torch.tensor([step, VERTICAL_FRACTION * step, 0.0], dtype=torch.float32, device="cuda")
        self.classes = pixel_classes(depth, blur_px, median_depth)

    def sharp(self, camera):
        return render(camera, self.gaussians, self.pipeline, self.background, kernel_size=self.kernel_size)

    def camera_at(self, time):
        """Camera at exposure time in [0, 1]; 0.5 is the given test camera."""
        return translated_camera(self.camera, (time - 0.5) * self.translation)

    def mean_of_renders(self, count):
        total = 0.0
        for index in range(count):
            total = total + self.sharp(self.camera_at(index / (count - 1)))["render"]
        return total / count

    def mean_of_windows(self, count):
        total = 0.0
        for index in range(count):
            start = self.camera_at(index / count)
            middle = self.camera_at((index + 0.5) / count)
            end = self.camera_at((index + 1) / count)
            total = total + render_tw(middle, start, end, self.gaussians, self.pipeline, self.background)["render"]
        return total / count

    def approximations(self):
        images = {}
        for count in WINDOW_COUNTS:
            images[f"{count} window" + ("s" if count > 1 else "")] = self.mean_of_windows(count)
        for count in RENDER_COUNTS:
            images[f"{count} renders"] = self.mean_of_renders(count)
        return images


def report(blur_px, squared_error, pixel_count):
    total = pixel_count["all"]
    edge_share = 100 * pixel_count["edge"] / total
    flat_share = 100 * pixel_count["flat"] / total
    print(f"BLUR {blur_px:.0f} px | pixel share: edge {edge_share:.1f}%  flat {flat_share:.1f}%")
    for method, errors in squared_error.items():
        cells = []
        for name in CLASSES:
            if pixel_count[name] == 0:
                cells.append(f"{name}    n/a")
            else:
                cells.append(f"{name} {psnr_from_mse(errors[name] / pixel_count[name]):6.2f}")
        print(f"  {method:10s} PSNR " + " | ".join(cells))


@torch.no_grad()
def main():
    scene, gaussians, dataset, pipeline = load_scene()
    for blur_px in BLUR_SIZES_PX:
        squared_error = {}
        pixel_count = {name: 0 for name in CLASSES}
        for camera in scene.getTestCameras():
            experiment = BlurExperiment(camera, blur_px, gaussians, dataset, pipeline)
            reference = experiment.mean_of_renders(REFERENCE_RENDERS)
            for name, mask in experiment.classes.items():
                pixel_count[name] += int(mask.sum())
            for method, image in experiment.approximations().items():
                error = ((image - reference) ** 2).mean(0)
                per_class = squared_error.setdefault(method, {name: 0.0 for name in CLASSES})
                for name, mask in experiment.classes.items():
                    per_class[name] += error[mask].sum().item()
        report(blur_px, squared_error, pixel_count)


if __name__ == "__main__":
    main()
