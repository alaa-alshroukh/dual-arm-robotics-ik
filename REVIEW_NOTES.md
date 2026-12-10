# Private review notes

## Publication gate

Keep this repository private pending written permission from the internship supervisor or relevant rights holder. No license has been assigned. The KUKA iiwa and Allegro meshes, URDF, any adapted source code, and generated visualizations require provenance and redistribution review. The original source path suggests a JRL-related URDF, but this is not proof of origin or licensing. Identify exact upstream revisions and retain required notices before public release. The mesh assets are retained here for private review only. If rights cannot be established, omit the assets and document how authorized users obtain them. Check the existing remote Git history separately; deleting files in a new commit does not erase historical copies.

## Changes and limitations

- Replaced machine-specific paths with script-relative paths; new checkpoints and run configs go into `checkpoints/`.
- Cleaned dependency list; retained the original Robotics Toolbox Git revision. Optional robotics dependencies are listed separately. Installation was not tested.
- Evaluation calibration now uses validation predictions, with deterministic calibration sampling. Historical CSVs are unchanged; no new accuracy claims.
- Corrected archived CVAE decoder rotation error to 1.10967 rad. Exact historical evaluation provenance remains unknown.
- Preserved model architectures and training objectives. Legacy visualization/checkpoint compatibility, joint ordering and dataset consistency require runtime validation.
- Removed Git metadata from this distribution only, plus unnecessary mesh metadata, backup files and archives. Keep your existing local `.git` directory when copying changes.
- Static syntax and JSON parsing passed; no training, dependency installation or end-to-end execution performed.

## Removed files

- `meshes/allegro/allegro.tar.gz`
- `meshes/allegro/allegro.tar.gz#Uf03aZone.Identifier`
- `meshes/allegro/allegro.zip`
- `meshes/allegro/allegro.zip#Uf03aZone.Identifier`
- `meshes/allegro/base_link.STL#Uf03aZone.Identifier`
- `meshes/allegro/base_link_left.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_0.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_1.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_12.0_left.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_12.0_left.STL.bk`
- `meshes/allegro/link_12.0_left.STL.bk#Uf03aZone.Identifier`
- `meshes/allegro/link_12.0_right.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_12.0_right.STL.bk`
- `meshes/allegro/link_12.0_right.STL.bk#Uf03aZone.Identifier`
- `meshes/allegro/link_13.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_14.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_15.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_15.0_tip.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_15.0_tip.STL.bk`
- `meshes/allegro/link_15.0_tip.STL.bk#Uf03aZone.Identifier`
- `meshes/allegro/link_2.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_3.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_3.0_tip.STL#Uf03aZone.Identifier`
- `meshes/allegro/link_3.0_tip.STL.bk`
- `meshes/allegro/link_3.0_tip.STL.bk#Uf03aZone.Identifier`
- `meshes/allegro/link_4.0.STL#Uf03aZone.Identifier`
- `meshes/allegro/temp/link_12.0_right.STL#Uf03aZone.Identifier`
- `meshes/cylinder.obj#Uf03aZone.Identifier`
- `meshes/cylinder.stl#Uf03aZone.Identifier`
- `meshes/iiwa/allegroHandLeft.stl#Uf03aZone.Identifier`
- `meshes/iiwa/allegrohandRight.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_0.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_0.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_0.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_1.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_1.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_1.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_2.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_2.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_2.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_3.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_3.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_3.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_4.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_4.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_4.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_5.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_5.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_5.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_6.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_6.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_6.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_7.mtl#Uf03aZone.Identifier`
- `meshes/iiwa/link_7.obj#Uf03aZone.Identifier`
- `meshes/iiwa/link_7.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_7_left_hand.stl#Uf03aZone.Identifier`
- `meshes/iiwa/link_7_right_hand.stl#Uf03aZone.Identifier`
- `meshes/plate.obj#Uf03aZone.Identifier`
- `meshes/plate.stl#Uf03aZone.Identifier`
- `meshes/torso.obj#Uf03aZone.Identifier`
- `meshes/torso.stl#Uf03aZone.Identifier`

## URDF mesh reference check

All literal mesh paths in the URDF resolve to files in this archive.
