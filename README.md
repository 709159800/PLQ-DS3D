# Fuel Rod Dataset 3D (FRD3D)

FRD3D contains 1010 line-laser scans of fuel rod tube walls and end plugs. Each point has a label identifying the background or one of four surface defects.

## Download

Open [FRD3D v1.0](https://github.com/709159800/PLQ-DS3D/releases/tag/frd3d-v1.0) and expand **Assets**. The complete dataset is about 18.46 GiB compressed.

1. Download all 74 point cloud packages, from `FRD3D_NPY_001.tar.xz` through `FRD3D_NPY_074.tar.xz`, and `FRD3D_Metadata.zip`.
2. For the original images, also download `FRD3D_Raw_001.tar.xz` through `FRD3D_Raw_021.tar.xz`.
3. Extract each package into the same parent directory using 7-Zip or another compatible tool. All packages share the `FRD3D/` root directory.

`SHA256SUMS.txt` and `download_manifest.json` provide checksums for the data packages. GitHub's source archives contain only this README and the split lists.

## Dataset contents

| Directory | Files | Contents |
| --- | ---: | --- |
| `PointCloud_NPY/` | 1010 | One labeled point cloud per scan |
| `PointCloud_Metadata/` | 1010 | One JSON record per scan |
| `Raw_Data/` | 2020 | A height image and a brightness image in TIFF format for each scan |

Each point cloud is an `N x 5` array of `float32` values. The columns are `x_mm`, `y_mm`, `z_mm`, `luminance_raw`, and `label`.

| Label | Class |
| ---: | --- |
| 0 | Background |
| 1 | Scratch |
| 2 | Pit |
| 3 | Bump |
| 4 | Stain |

The `mixed` group contains scans with multiple defect classes. It does not define an additional point label.

## Dataset splits

The [training](https://github.com/709159800/PLQ-DS3D/blob/main/splits/train.txt), [validation](https://github.com/709159800/PLQ-DS3D/blob/main/splits/val.txt), and [test](https://github.com/709159800/PLQ-DS3D/blob/main/splits/test.txt) lists contain 707, 151, and 152 scans, respectively. Each path is relative to `PointCloud_NPY/`.
