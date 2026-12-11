# Fuel Rod Dataset 3D (FRD3D)

FRD3D contains 1,010 line-laser scans of fuel-rod tube walls and end plugs.

- `PointCloud_NPY/`: 1,010 complete float32 N x 5 arrays, with columns `[x_mm, y_mm, z_mm, luminance_raw, label]`.
- `PointCloud_Metadata/`: 1,010 JSON records describing the corresponding samples.
- `Raw_Data/`: 2,020 TIFF files: a height image and a brightness image for each scan.
- `splits/`: fixed training/validation/test lists containing 707/151/152 samples.

Point labels: 0 Background, 1 Scratch, 2 Pit, 3 Bump, 4 Stain. `mixed` groups samples containing several defect classes; it is not a sixth point label.

Download all NPY packages and the Metadata ZIP for point-cloud data. Raw TIFF packages are optional. Extract the selected packages into the same parent directory; they share the `FRD3D/` root. NPY and Raw packages use lossless `.tar.xz` compression. Source metadata is preserved unchanged.
