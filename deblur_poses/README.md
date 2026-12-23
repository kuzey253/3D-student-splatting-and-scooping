# COLMAP poses of CoMoGaussian's data release

Camera poses and sparse points of the five Deblur-NeRF synthetic camera-motion scenes, copied unchanged from the dataset that CoMoGaussian (ICCV 2025, github.com/Jho-Yonsei/CoMoGaussian) links in its README. All comparisons with CoMoGaussian use these poses.

**Why they are here.** The images of this release and of the Deblurring-3DGS release are byte-identical, but the poses differ in four of the five scenes (`blurpool` is the same). On factory the official CoMoGaussian code gets 23.62 dB with the other poses and 29.46 dB (16k iterations) with these; the paper reports 29.32.

**Use.** Copy each `<scene>/sparse` over the `sparse` folder of the same scene in your copy of the dataset, keeping `images_1` as it is. Delete an old `sparse/0/points3D.ply` first: the loader writes it once from `points3D.bin` and reuses it. `hold=8` is the empty marker file of the release (every 8th image is a test view).

    cd deblur_poses && sha256sum -c SHA256SUMS
    rm -f <dataset>/synthetic_camera_motion_blur/*/sparse/0/points3D.ply
    cp -r synthetic_camera_motion_blur/. <dataset>/synthetic_camera_motion_blur/

The images are not included. The code repository is MIT licensed (`LICENSE.CoMoGaussian`); the scenes themselves come from Deblur-NeRF.
