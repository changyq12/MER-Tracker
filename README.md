# MER-Tracker

CVPR 2026 Paper "MER-Tracker: Towards High-Speed 3D Point Tracking via Multi-View Event-RGB Hybrid Cameras".

# Kubric Data Generation

[data_generation/kubric](https://github.com/changyq12/MER-Tracker/tree/main/data_generation/kubric) describes the full Kubric-based dataset generation pipeline used in this repository.

The intended workflow is:

1. Set up the Kubric generation environment with Docker.
2. Use this repository's generation wrapper to launch the container and generate 6-view Kubric scenes.
3. Convert `view_4` and `view_5` into DVS event data and save the results back into each scene directory.
