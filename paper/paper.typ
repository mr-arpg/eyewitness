// [nome do projeto] - extended technical description
// Compile with: typst compile paper.typ

#set page(
  paper: "a4",
  margin: (x: 2cm, y: 2cm),
  numbering: "1",
)
#set text(font: "Arial", size: 12pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.65em)
#set heading(numbering: "1.1")
#show heading: it => [#v(0.35em) #it #v(0.15em)]
#show figure: set block(spacing: 0.5em)
#show figure.caption: set text(size: 9pt)

= Introduction

_[nome do projeto]_ turns a short video of a person spinning in place into a
navigable virtual world. The head is "unrolled" into a cylindrical slit-scan
panorama@bourke-slitscan (horizontal axis = rotation angle) and wrapped onto
the inside of a sphere that visitors fly through in first person. The visitor
walks _inside_ someone's head.

The system has two parts: an *offline pipeline* (Python + OpenCV@bradski2000)
that stabilises the head, measures rotation and builds the texture; and an
*interactive viewer* (Three.js@threejs / WebGL@webgl) that maps the texture
onto a navigable sphere.

= Segmentation and centering

Raw frames are tonally ambiguous: skin can match the wall, and hair shadows
break the silhouette. Only the *analysis copy* is edited; the exported texture
keeps original colours. On the CIELAB lightness channel $L$@cie-lab we apply
three steps equivalent to an extreme photo edit@burger2016:

+ *Shadows −100:* $L' = L^gamma$ with $gamma = 2.2$, crushing dark areas
  (gamma correction@poynton1993).
+ *Highlights +100:* smoothstep-weighted push of bright tones towards white.
+ *Contrast +100:* linear expansion by factor 2 around mid-grey.

The result (@fig-tonal) is a near-binary silhouette, ideal for Otsu
thresholding@otsu1979.

#figure(
  image("figures/tonal_pipeline.png", width: 100%),
  caption: [
    Tonal treatment on the analysis copy. Original → shadows crushed →
    highlights boosted → contrast expanded (Otsu input).
  ],
) <fig-tonal>

The pre-treated image is binarised with *Otsu's method*@otsu1979, which picks
the threshold that best separates foreground and background. Morphological
opening/closing@serra1982 clean the mask; the head is the *topmost substantial
contour* (the torso is a separate blob). A head-only centroid is computed
inside a vertical band and smoothed to move at most *2 px/frame*. Each frame
is shifted so the centroid sits on the central column, ensuring slices cut
through the rotation axis (@fig-debug).

#figure(
  image("figures/debug_frame_profile.png", width: 58%),
  caption: [
    Debug view: original frame (left), centered frame with segmentation
    contour, limits and green markers (right), and live $dif x$ plot (bottom).
  ],
) <fig-debug>

The upper head limit is automatic; the *lower limit* is set manually by the
*admin* on a reference frame (default $t = 12$ s). One click on the chin/neck
line locks the head-band height for the whole run (`--head-height N` on later
runs).

= Rotation tracking and slit-scan

Slices must be sampled at equal *rotation angle*, not equal time@bourke-slitscan.
Two chroma-green dots on a white neck collar are tracked with *Lucas-Kanade
optical flow*@lucas1981 and forward-backward validation@kalal2010. The mean
horizontal displacement gives the per-frame velocity $dif x$ (px/frame).
Critically, $dif x$ is measured on *original* frames, not centered ones, so
segmentation never contaminates the velocity signal.

$|dif x|$ feeds an integrator: whenever accumulated rotation crosses
`PIXELS_PER_SLICE` (default 2.0 px), the pipeline emits the 1-px central column
of the centered, head-cropped frame. Fast spin yields more columns; slow spin
fewer, so adjacent columns always represent equal angular steps. Columns are
cropped with the head top at row 0 and a fixed height below.

= Export and interactive viewer

Accumulated columns are concatenated and resampled to a *2:1 equirectangular*
image@bloomenthal-latlong with Lanczos interpolation@lanczos1950
(@fig-albedo). Saved as `final_slitscan.png`, this is the *albedo map* of the
virtual world.

#figure(
  image("figures/albedo_map.png", width: 72%),
  caption: [
    Exported albedo map: 2:1 equirectangular slit-scan of one full rotation.
  ],
) <fig-albedo>

= EyeWitness web application

The pipeline and sphere explorer are wrapped in *EyeWitness*, a browser-based
Gradio application that guides the user from capture to exploration without
command-line tools. The flow has four stages (@fig-app).

#figure(
  grid(
    columns: (1fr, 1fr),
    column-gutter: 10pt,
    row-gutter: 8pt,
    [
      #image("figures/app1.png", width: 100%)
      #v(0.25em)
      #text(size: 8.5pt)[
        *(1) Capture.* Record (3 s countdown) or import a video.
      ]
    ],
    [
      #image("figures/app2.png", width: 100%)
      #v(0.25em)
      #text(size: 8.5pt)[
        *(2) Lower limit.* Drag the chin line; Otsu may include the upper body.
      ]
    ],
    [
      #image("figures/app3.png", width: 100%)
      #v(0.25em)
      #text(size: 8.5pt)[
        *(3) Exploration.* Navigate inside the head with *WASD* and mouse look.
      ]
    ],
    [
      #image("figures/app4.png", width: 100%)
      #v(0.25em)
      #text(size: 8.5pt)[
        *(4) Pause & export.* *Esc* shows the albedo thumbnail; click to download.
      ]
    ],
  ),
  caption: [
    EyeWitness workflow: capture, manual lower limit, interior exploration, and
    albedo export from the pause screen.
  ],
) <fig-app>

The viewer is a single HTML page using *Three.js*@threejs (r160) and
*WebGL*@webgl. The albedo map is loaded as an sRGB texture on the inner surface
of a sphere (radius 120, 96×64 segments). The experience is confined to the
*interior* of the head-sphere; the visitor never leaves it. Controls follow FPS
conventions via the Pointer Lock API@mdn-pointer-lock: *WASD* to fly, mouse to
look, *Space/Ctrl* for vertical movement, *Shift* to sprint, *R* to reset to
the centre.

= Pipeline, availability and first implementation

*End-to-end flow:* capture (subject spins, green collar, static camera) → admin
sets lower limit on reference frame → per-frame tonal edit + Otsu + centering →
green-dot tracking yields $dif x$ → columns accumulated → 2:1 albedo map
exported → EyeWitness web app (record/import, chin line, processing, sphere
explorer) → interior navigation with downloadable albedo on pause. Source code
and an online demo are publicly available on GitHub and Hugging Face Spaces.
For the first physical implementation we propose a *motorised rotating platform* with constant
angular velocity. That makes the green markers and optical-flow tracking
unnecessary: the pipeline's fixed-interval mode emits one column every $N$
frames from the known rotation period and frame rate. The participant simply
steps onto the platform; the tracking subsystem remains as a fallback for
free spinning.

#bibliography("refs.bib", style: "ieee")
