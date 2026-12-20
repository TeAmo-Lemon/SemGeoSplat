# SemGeoSplat Research License

Copyright © 2026 SemGeoSplat contributors.

## 1. Scope

This license covers the original code, configuration files and documentation
contributed to **SemGeoSplat**. These contributions include the implementation
of semantic and geometric region construction, geodesic moment-constrained
fused Gromov–Wasserstein (FGW) transport, and tools for controlling texture
share, placement and appearance strength on 3D Gaussians.

SemGeoSplat builds on Inria and MPII’s Gaussian Splatting software. The
[Gaussian-Splatting License](LICENSES/Gaussian-Splatting.md) continues to
govern that software and its derivative works. When using or distributing
the combined software, you must comply with both licenses.

## 2. Permission to use the software

You may use SemGeoSplat **solely for non-commercial research and evaluation**,
including research in academic and industrial settings. For these purposes, each
contributor grants you a non-exclusive, royalty-free license to use, copy,
modify, publicly display, publicly perform and distribute their contributions
and derivative works. This grant carries no right to sublicense.

Commercial use, including incorporation into a commercial product or a paid
service, requires prior express permission from the relevant rights holders.
For the Gaussian Splatting components, follow the contact instructions in
section 5 of the [upstream license](LICENSES/Gaussian-Splatting.md).

## 3. Redistribution

You may share source code or binaries, with or without modifications, under
the following conditions.

- Keep the SemGeoSplat contributions under this license and preserve the
  non-commercial research and evaluation restriction in derivative works.
- Include this file, the complete Gaussian-Splatting License and the
  applicable [third-party notices](LICENSES/THIRD_PARTY.md) with each copy.
  For binaries, include these texts in the accompanying documentation or
  distribution materials.
- Retain all existing copyright, patent, trademark and attribution notices
  without modification.

## 4. Third-party materials and research results

Bundled third-party code retains the licenses listed in the
[third-party notices](LICENSES/THIRD_PARTY.md). Separately installed
libraries such as gsplat and downloaded model weights such as DINOv3 and
VGG16 are subject to their own terms.

This license excludes datasets, reference artworks and gallery media,
including examples based on Mip-NeRF 360, LLFF and Tanks and Temples.
When sharing renders, videos or trained models, follow any terms that the
underlying scenes, images and weights impose on those outputs.

If you publish research using this software, we encourage you to cite
*SemGeoSplat: Controllable 3D Gaussian Stylization via Geodesic
Moment-Constrained Fused Gromov–Wasserstein Transport* and
*3D Gaussian Splatting for Real-Time Radiance Field Rendering*.
Citation is voluntary.

## 5. Disclaimer

The contributors provide their contributions “as is”, without express or
implied warranties, including warranties of merchantability, fitness for a
particular purpose and non-infringement. To the extent permitted by law,
the contributors are not liable for any claim, loss or damage arising from
the use, modification or distribution of their contributions.
