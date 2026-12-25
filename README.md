# NameThatPeak

Identifying the mountains visible in a photograph is a common need for hikers and photographers, but it usually requires expert knowledge of the area or tedious manual comparison with maps. Existing apps rely mainly on the phone's compass and GPS, which are often inaccurate, so the labels can be misplaced.

This project proposes a system that recognizes the visible peaks in a mountain photo and overlays their names on the image. Starting from the camera position, a synthetic 360° skyline is rendered from a Digital Elevation Model. Then, the mountain/sky boundary is extracted from the photo with edge detection. The two skylines are treated as 1D signals and aligned, estimating the camera orientation. Peaks from OpenStreetMap are then projected into the image and labelled.