"""CoMoGaussian's own train.py, unchanged, trained on a subset of the blurry training views.

    TRAIN_VIEW_STEP=2 STOP_AFTER=16000 python train_fewer_views.py <the arguments of train.py>

Keeps every TRAIN_VIEW_STEP-th training view (in the order their reader returns them); the test views, the initial
point cloud and the scene normalisation are those of the full scene. Purpose: measure how much their result depends on
the number of blurry views. As in train_orig_keep_kernel.py the trajectory network is saved with every point cloud and
STOP_AFTER=N ends the run after the save at iteration N.
"""
import os

import train_orig_keep_kernel as keep_kernel
from scene.dataset_readers import sceneLoadTypeCallbacks

TRAIN_VIEW_STEP = int(os.environ.get("TRAIN_VIEW_STEP", "1"))

read_full_colmap_scene = sceneLoadTypeCallbacks["Colmap"]


def read_colmap_scene_with_fewer_train_views(*args, **kwargs):
    """Their COLMAP reader, with only every TRAIN_VIEW_STEP-th training view kept."""
    scene_info = read_full_colmap_scene(*args, **kwargs)
    kept_train_cameras = scene_info.train_cameras[::TRAIN_VIEW_STEP]
    print(f"FEWER VIEWS: {len(kept_train_cameras)} of {len(scene_info.train_cameras)} training views kept")
    return scene_info._replace(train_cameras=kept_train_cameras)


if __name__ == "__main__":
    sceneLoadTypeCallbacks["Colmap"] = read_colmap_scene_with_fewer_train_views
    keep_kernel.main()
