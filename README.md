<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Singularity, a real-time black hole renderer in C++20 with Metal, Vulkan, WebGPU and CUDA backends. On the right, light rays computed for this figure bend past a Schwarzschild black hole. Rays that pass inside 5.196 M of the centre are captured and the rest are bent and escape." width="100%">
</picture>

[![CI](https://github.com/mal0ware/Singularity/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mal0ware/Singularity/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-d4540a)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-2f5fd0)](CMakeLists.txt)
[![Live demo](https://img.shields.io/badge/demo-WebGPU-d4540a)](https://mal0ware.github.io/Singularity/)

[Demo](https://mal0ware.github.io/Singularity/) &nbsp;·&nbsp; [Renders](#renders) &nbsp;·&nbsp; [How a pixel is drawn](#how-a-pixel-is-drawn) &nbsp;·&nbsp; [Physics](#how-i-know-the-physics-is-right) &nbsp;·&nbsp; [Backends](#backends) &nbsp;·&nbsp; [Run it](#run-it) &nbsp;·&nbsp; [Docs](#documentation)

</div>

A real-time black hole renderer. Every pixel follows a ray of light backwards through curved spacetime until it falls in, hits the accretion disc, or escapes.

**[Open the live demo](https://mal0ware.github.io/Singularity/)**. It runs in your browser with WebGPU. Drag to orbit, change the spin, and turn on "Label what I'm seeing" to get on-screen labels and short Learn cards.

![Kerr black hole with spin a/M = 0.94, rendered offline by the CUDA backend at 4K with 256 samples per pixel (Halton(2,3) subpixel jitter), downsampled to 1024 wide. The photon ring is lopsided from frame dragging. The approaching side is Doppler-bright and the receding side is redshifted.](docs/images/phase8_cuda.png)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/meters-dark.svg">
  <img src="assets/meters-light.svg" alt="Singularity at a glance: four backends, 11 physics checks that run on the CPU in about half a second, a shadow edge of 5.196154 M against a theory of 5.196152 M, a web demo that went from 59 to 166 frames a second at 960 by 540 on an RTX 3080, and a 4K Kerr still at 256 samples per pixel in about 2:42 on the same card." width="100%">
</picture>


State of this repo (2026-12-24): 1.0.0 is released and `main` has moved on since. CI is green. The CUDA goldens and interactive GPU rendering are not covered by CI runners.

## What is in it

- Spinning (Kerr) and non-spinning (Schwarzschild) black holes, with an accretion disc, Doppler beaming and gravitational redshift.
- Four GPU backends: Metal, Vulkan, CUDA and WebGPU. Metal, Vulkan and CUDA compile the same C++ geodesic headers in `shared_shader/`. The WebGPU kernel is a hand port to WGSL.
- An adaptive step in the web demo. In a headless Chrome test on an RTX 3080 it took the demo from 59 to 166 FPS at 960x540.

## Renders

These are outputs of the renderer, not mockups. The image at the top is the CUDA backend at 4K, downsampled to 1024 wide.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/cpu_render_schwarzschild_1024.png" alt="CPU ray-traced Schwarzschild black hole with a Novikov-Thorne accretion disc. 1024x1024, 2x supersampling, rendered in under 6 seconds on a 32-thread CPU via singularity_cli --mode cpu-render." width="100%"><br><sub>CPU, Schwarzschild with disc. 1024 by 1024 at 2x supersampling, about 6 s on 32 threads. The bright halo above the shadow is the back of the disc, lensed up and over the top.</sub></td>
<td width="50%" valign="top"><img src="docs/images/cpu_render_kerr_a09_1024.png" alt="CPU ray-traced Kerr black hole at a/M = 0.9. 1024x1024 rendered in under 5 seconds via the canonical-momenta (Hamiltonian) Kerr integrator in shared_shader/kerr_hamilton.h." width="100%"><br><sub>CPU, Kerr at a/M = 0.9 through the Hamiltonian integrator. The photon ring is lopsided, the approaching side is Doppler-bright and the receding side is redshifted.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/phase7_webgpu.png" alt="Kerr black hole at a/M = 0.9 rendered by the WebGPU demo in headless Chromium (SwiftShader Vulkan). The integrator is the WGSL port of the desktop one, and the HDR, bloom and ACES pipeline matches the desktop backends." width="100%"><br><sub>The WebGPU demo in headless Chromium on SwiftShader. The integrator that runs is the WGSL kernel, a hand port of the desktop one. The wasm is the host code.</sub></td>
<td width="50%" valign="top"><sub>The renders come from three code paths: the CPU reference, the CUDA backend and the WGSL kernel. See <a href="#backends">Backends</a> for what they share. Ray fans and the first 2D plots are under <a href="#earlier-renders">Earlier renders</a>.</sub></td>
</tr>
</table>

## How a pixel is drawn

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pixel-dark.svg">
  <img src="assets/pixel-light.svg" alt="For each pixel the camera sends a ray, and the integrator steps it through the Schwarzschild or Kerr metric. It ends in one of three ways: it falls through the event horizon and the pixel is black, it hits the accretion disc and takes the disc colour with Doppler beaming and gravitational redshift, or it escapes to the celestial sphere and takes the background. The colour goes through a half-float HDR target, bloom, ACES tone mapping and sRGB output." width="100%">
</picture>


## How I know the physics is right

The integrator is tested on the CPU against known results ([full table](#physics-gate-measured-2026-12-16)).

| Check | Theory | Measured |
|---|---|---|
| Shadow edge, no spin | 5.196152 M | 5.196154 M |
| Shadow edges, spin 0.9 | 2.84442 and 6.83232 M | 2.84442 and 6.83233 M |
| Light deflection at 100 M | 0.041178 rad | 0.041243 rad |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/physics-dark.svg">
  <img src="assets/physics-light.svg" alt="A log-scale dot plot of how far the float32 integrator is from known results in the physics gate. Shadow edge without spin 2.3e-7 relative. Light deflection at 50, 100 and 200 M between 9.4e-4 and 4.9e-3. Kerr shadow edges at spin 0.5 and 0.9 agree to the printed digits. Kerr photon orbits within 1.4e-3. Energy, angular momentum and null drift over 2000 rays between 4.2e-6 and 3.4e-5. Every dot is inside its tolerance." width="100%">
</picture>

One thing this does not cover: the web demo runs a WGSL port, and the gate cannot see it. The [full table](#physics-gate-measured-2026-12-16) has the tolerances and the limits it found.

## Run it

```bash
git clone --recurse-submodules https://github.com/mal0ware/Singularity.git
cd Singularity

# macOS needs Xcode. Windows needs the LunarG Vulkan SDK.
# On Linux add -DSINGULARITY_BACKEND_VULKAN=ON (libvulkan-dev + dxc, or the
# vendored headers); without it only the tests and the CLI build.
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

open build/app/singularity.app               # macOS
.\build\app\Release\singularity.exe          # Windows
./build/app/singularity                      # Linux, with the Vulkan flag above
```

Build details for every platform are in [`BUILDING.md`](BUILDING.md). Installers for macOS and Windows are on the [releases page](https://github.com/mal0ware/Singularity/releases). The v1.0.0 installers are from April 2026. They do not have the later fixes, including the Kerr polar-axis fix, so build from source for the current renderer. Per-platform setup notes are in [`docs/NEXT_STEPS_MAC.md`](docs/NEXT_STEPS_MAC.md) and [`docs/NEXT_STEPS_WINDOWS.md`](docs/NEXT_STEPS_WINDOWS.md).

## Status

- v1.0.0 shipped in April 2026 with the Metal, Vulkan and WebGPU real-time backends, the CUDA offline path, the live web demo and the docs site.
- v1.1 (video export and related work) is in progress. The CUDA command-line renderer can already encode an MP4 through ffmpeg.
- The Vulkan backend is built in CI. I smoke-tested it on Windows with an RTX 3080 (offscreen single-frame `--capture` renders, Schwarzschild and Kerr). Interactive validation and a Metal-versus-Vulkan image comparison are still open.

## Features

- Schwarzschild and Kerr metrics, with spin `a/M` settable from `0` (Schwarzschild) up to `0.998` (near-extremal).
- Novikov-Thorne thin accretion disc with Tanner-Helland blackbody-to-sRGB color, ISCO-aware inner edge, and procedural turbulence bands.
- Relativistic Doppler beaming (`I_obs = g⁴ · I_emit`) and gravitational redshift as toggleable disc effects.
- HDR pipeline: half-float intermediate target, bloom (extract + separable Gaussian), ACES tone-mapping, sRGB output.
- Orbital camera with mouse-drag azimuth/elevation, scroll-zoom, slider-based FOV.
- In-app settings panel exposing the metric, disc geometry, cinematics, and physics toggles. Dear ImGui on desktop; DOM overlay on web.
- Offline supersampling on the CUDA path: 1 to 1024 samples per pixel via Halton(2,3) jittered subpixel sampling, with per-sample tone-mapping for filmic averaging.
- Physics verification against SymPy-derived Christoffel symbols and closed-form photon-sphere and ISCO values, plus conservation of energy and angular momentum under integration.

## Backends

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/backends-dark.svg">
  <img src="assets/backends-light.svg" alt="The header-only C++ physics core in shared_shader holds the geodesic math, the Hamiltonian Kerr integrator, disc intersection and the uniform layout. The Metal, Vulkan and CUDA kernels compile it into MSL, HLSL and CUDA C++. The WebGPU kernel is a hand port to WGSL and does not include the headers. Each of the four kernels defines its own disc temperature, Doppler and redshift code." width="100%">
</picture>

| Backend | Status | Platform | Notes |
|---|---|---|---|
| Metal | Live | macOS (Apple Silicon) | Native compute and cinematic pipeline; ad-hoc signed `.app`. |
| Vulkan | Smoke-tested | Windows, Linux | Vulkan-Hpp; CI-built `.msi` artefact via CPack/WiX. |
| WebGPU | Live | Browser (Chrome 113+, Edge 113+, Safari 26+) | Emscripten + Dawn (`emdawnwebgpu` port); ~80 KB wasm + WGSL bundle. The wasm is the host code. The integrator that runs is the WGSL kernel. |
| CUDA | Live | NVIDIA GPUs (sm_80+) | Offline-only; 4K Kerr at 256 SPP renders in about 2:42 on an RTX 3080. |

The WebGPU backend is embedded as a live demo on the [project site](https://mal0ware.github.io/Singularity/).

## Technology stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | C++20 | All four GPU APIs have C++ bindings (`metal-cpp`, `Vulkan-Hpp`, CUDA C++, Emscripten `webgpu_cpp.h`). |
| Build system | CMake 3.27+ | Single graph spans desktop, web, and CUDA targets gated by `SINGULARITY_BACKEND_*` and `SINGULARITY_BUILD_WEB` options. |
| Windowing | SDL3 | Cross-platform window, input, and Vulkan-surface creation. |
| In-app UI | Dear ImGui | Metal, Vulkan, and SDL3 backends; the web demo uses a DOM overlay instead. |
| Math validation | SymPy + SciPy | Re-derives the Christoffel symbols and analytic geodesic invariants from scratch. |
| Image utilities | `stb_image_write` | Header-only PNG output for the CLI and screenshot paths. |
| Tests | Catch2 v3 + pytest | C++ unit tests plus a Python golden-image and equivalence harness. |
| CI | GitHub Actions | Lint, ASan/UBSan, gcov coverage, build-test (4 OS/backend pairs), build-app (`.app` + `.exe` + `.msi`), build-web (wasm bundle + headless smoke). |
| Web bundling | Emscripten + `--use-port=emdawnwebgpu` | Dawn standards-track WebGPU surface; preloads WGSL via `--preload-file`. |
| Docs site | Jekyll on GitHub Pages | Hand-rolled layout, KaTeX from CDN. |

The physics lives in `shared_shader/` as header-only C++: the Schwarzschild and Kerr metric math, Christoffel symbols, the Hamiltonian formulation in canonical momenta, the integrators, disc intersection and the uniform layout. These headers compile unchanged into MSL, HLSL and CUDA C++. WGSL has no preprocessor, so the WebGPU kernel is a hand translation of the same algorithms (the cheatsheet is in [`docs/PHASE7_WEBGPU.md`](docs/PHASE7_WEBGPU.md)) and does not include the headers.

The disc temperature, Doppler and redshift code is not shared. Each of the four kernels (`render/*/shaders/geodesic_kernel.*`) defines its own copy, so a fix to one needs the same fix in the others. The host-side disc model in `core/include/physics/disc.hpp` is separate again.

An equivalence test compares the CPU reference render with the Metal render by perceptual hash, and CUDA against a stored Vulkan image. The hash limits are loose (38 of 64 bits for Schwarzschild, 40 for Kerr, 20 for CUDA against Vulkan). They catch a wrong metric or a blank image. The shadow centroid, left-right symmetry and Doppler-direction checks are the ones that constrain the result. CUDA against Vulkan needs a CUDA machine and does not run in CI. A strict Metal against Vulkan check is on the roadmap.

## Physics

The renderer integrates the geodesic equation in two regimes.

**Schwarzschild (`a = 0`)** is the spherically symmetric solution to the vacuum Einstein equations for a non-rotating mass `M`. The implementation uses the standard `(t, r, θ, φ)` coordinate Christoffels with a 4th-order Runge-Kutta integrator stepping in affine parameter.

**Kerr (`a > 0`)** is the rotating black hole solution. It is integrated in the Hamiltonian formulation, in the canonical momenta `(p_r, p_θ)` with `E` and `L_z` conserved, rather than with raw Christoffels. This formulation is numerically better-conditioned at high spin and avoids singularities in the Boyer-Lindquist `Δ → 0` limit.

The accretion disc uses the Novikov-Thorne thin-disc temperature profile `T(r) ∝ r^(-3/4)`, converted to color with a Tanner-Helland blackbody-to-sRGB function. Disc emission is multiplied by `g⁴` (Doppler beaming) and `√((1 - r_s/r_obs) / (1 - r_s/r_emit))` (gravitational redshift) when those toggles are on.

The verification harness in `verification/` enforces the physics:

- Schwarzschild Christoffel symbols are derived in SymPy. The test compares the C++ code against a typed copy of those expressions in the Python file, so it would not notice an edit to the header that is also made in that copy.
- Photon sphere closure at `r = 1.5 r_s` is checked to 0.5% over one orbital period, and to 1% over three periods.
- Weak-field deflection matches Einstein's `4GM/(bc²)` to 1% at b = 1000 M and 2000 M, and falls off as 1/b (log-log slope within 5%) between b = 100 M and 800 M.
- Kerr ISCO radii (prograde and retrograde) match closed-form expressions to 0.1% for `a/M ∈ {0, 0.5, 0.94, 0.998}`.
- For a Schwarzschild photon, energy `E`, angular momentum `L`, and the null condition each drift by less than `3×10⁻⁴` (relative) over 10,000 float32 RK4 steps. The `10⁻⁶` target in `docs/PHYSICS.md` assumes double precision.

### Physics gate (measured 2026-12-16)

`tests/test_physics_gate.cpp` checks the float32 integrator the renderers share (`shared_shader/geodesic_math.h` and `kerr_hamilton.h`) against known results. It runs on the CPU only, has its own ctest label, and takes about 0.5 s in Release (2.2 s in Debug) with MSVC 19.44:

```sh
ctest -C Release -L physics-gate --output-on-failure
```

| Check | Theory | Measured | Tolerance |
|---|---|---|---|
| Shadow edge b_c, bisection on capture vs escape from r = 500 M | 3√3 M = 5.196152 M | 5.196154 M (rel 2.3e-7) at base step 0.05 M and at the production 0.12 M | 1% |
| Periapsis of the last escaping ray | 3 M | 3.0021 M (0.05), 3.0035 M (0.12) | 0.01 M |
| Photon at 3 M (1 ± 1e-4): angle where \|δr\| reaches 1% | acosh(100) = 5.2983 rad (δr ∝ cosh φ) | 5.2974 (outside), 5.3086 (inside) | 2% |
| Deflection, b = 50 / 100 / 200 M | 4M/b + (15π/4)(M/b)² = 0.084712 / 0.041178 / 0.020295 | 0.085131 / 0.041243 / 0.020314 | 1% |
| Kerr a = 0.5, equatorial b_c prograde / retrograde | 4.09627 / 6.13816 M (Bardeen) | 4.09627 / 6.13816 M | 1% |
| Kerr a = 0.9, same | 2.84442 / 6.83232 M | 2.84442 / 6.83233 M | 1% |
| Kerr photon-orbit radius (periapsis of last escaping ray), a = 0.5 | 2.3473 / 3.5321 M | 2.3498 / 3.5367 M | 1% |
| Kerr photon-orbit radius, a = 0.9 | 1.5579 / 3.9103 M | 1.5583 / 3.9158 M | 1% |
| Conservation, 2000-ray fan at base 0.05, planes tilted 0-80°, r ≥ 3 M | 0 | E 4.2e-6, L² 1.9e-5, g(u,u)/E² 3.4e-5 | 1e-4 |
| Same fan at the production step, tilt ≤ 60° | 0 | E 2.4e-6, L² 1.1e-5, g(u,u)/E² 2.5e-5 | 1e-4 |
| Timelike orbit r = 10-20 M, 10⁶ steps at h = 0.1 M | 0 | E 3.1e-5, L 8.0e-5, g(u,u)+1 5.7e-5 on the first run; E 7.2e-5, L 9.1e-5, g(u,u)+1 1.4e-4 on Linux CI; E 3.9e-5, L 1.2e-4, g(u,u)+1 9.8e-5 on macOS arm64 CI | 1e-4 for E, 2e-4 for L and g(u,u)+1 |

The test found no bug in the integrator. The shadow edge, the photon sphere and its instability rate, the Kerr photon orbits and the weak-field bending all agree with theory, most of them far inside 1%. It did turn up three limits worth knowing:

- Rays that pass within about 10° of the coordinate pole lose accuracy at the production step. For planes tilted 60-80°, L² drifts up to 4.8e-4 and the null residual up to 1.2e-3 near r = 3 M. The Kerr kernel shrinks its step near the pole and the Schwarzschild kernel does not, so the test holds this case to a looser regression bound (1e-3 on L² and 2e-3 on the null residual) until the Schwarzschild kernel gets the same treatment.
- Far from the hole, float32 runs out of resolution. Followed out to 3×10⁵ M, a b = 1000 M ray loses about two thirds of its bending, because each step's change in φ falls below the float resolution of φ. The web demo stops rays at 200 M, so the test uses b ≤ 200 M. A fixed 0.01 M step at r = 500 M also bleeds L² by about 3e-3 through rounding of r; the adaptive step avoids that.
- In a Debug build the tangential photon at exactly 3 M never leaves, because the radial force cancels to exactly zero in strict float. The instability is checked with the ±1e-4 starts instead.
- The web demo does not run this header. `render/webgpu/shaders/geodesic_kernel.wgsl` is a hand port of it, and the gate cannot see that file. As a first step, `tests/golden/wgsl_parity_rays.json` pins the C++ output of six rays (four Schwarzschild at the production adaptive step, two Kerr) after a fixed number of steps, and the gate checks the C++ kernel still matches it (worst deviation 4e-9 in Release, 6e-6 in Debug). A web test that runs the same rays through the WGSL functions and compares against the file is still to be written.

The full reference is in [`docs/PHYSICS.md`](docs/PHYSICS.md). Methods, sources, and per-section citations to MTW, Carroll, Thorne, and the James/Tunzelmann/Franklin/Thorne 2015 *Interstellar* VFX paper appear inline.

## CLI

A headless `singularity_cli` ships alongside the GUI app and runs everywhere, including platforms without a GPU.

| Mode | Description |
|---|---|
| `2d-toy` | Schwarzschild equatorial ray fan; PNG + CSV output. |
| `kerr-2d-toy` | Kerr equatorial ray fan illustrating frame-dragging. |
| `kerr-geometry` | Kerr analytic scalars (horizons, ISCO, photon spheres, ergosphere) as JSON. |
| `photon-orbit` | Closed circular photon orbit, Schwarzschild or Kerr prograde. |
| `disc-preview` | Top-down Novikov-Thorne disc render via the blackbody LUT. |
| `cpu-render` | Per-pixel multithreaded Schwarzschild ray-trace; 1024² in roughly 6 s on 32 threads. |
| `kerr-cpu-render` | Kerr counterpart using the Hamiltonian integrator. |
| `benchmark` | Deterministic-step integrator microbench (JSON output for CI regression tracking). |

Scene presets live in text files (`--scene docs/examples/kerr_near_extremal.conf`).

## Performance

I have measured two things. The web demo's adaptive step took it from 59 to 166 FPS at 960x540 in headless Chrome on an RTX 3080. The CUDA backend renders a 4K Kerr `a/M = 0.94` still at 256 samples per pixel in about 2:42 on the same RTX 3080.

The frame-rate goals for Apple chips and other GPUs in [`docs/PRD.md`](docs/PRD.md) (N1 to N3) are targets. I have not measured them, and the matching boxes in [`docs/TODO.md`](docs/TODO.md) are unticked.

## Roadmap

v1.0 (shipped): three real-time GPU backends, CUDA offline path, embedded WebGPU demo with interactive controls, public documentation site.

v1.1 (in progress):

- 30-second 4K Kerr camera-orbit video via the CUDA backend's sequential-frame mode and an ffmpeg encoder.
- Async `capture_frame` body-fill on web (`wgpuBufferMapAsync` plus `ccall` cache).
- Lighthouse 95+ audit on the docs site.
- Video export from the desktop apps (AVFoundation on macOS, Media Foundation on Windows).
- Strict Metal vs. Vulkan perceptual-hash equivalence test (currently CPU vs. GPU only).
- Apple Developer Program enrollment and Mac notarization.
- Interactive validation of the Vulkan backend on Windows.

v1.2+ backlog:

- Wormhole metric (Morris-Thorne) as a third metric option.
- Linux `.AppImage` release.
- Binary black hole far-field superposition.
- Real Sgr A* mode (real ephemeris, real mass, best-estimate spin).
- Adaptive mesh refinement near caustics.
- Educational tour mode with precomputed camera paths.

The full checkbox-level plan is in [`docs/TODO.md`](docs/TODO.md).

## Documentation

| File | Subject |
|---|---|
| [`docs/PRD.md`](docs/PRD.md) | Vision, scope, requirements, tech-stack rationale, milestones, risks. |
| [`docs/PHYSICS.md`](docs/PHYSICS.md) | General relativity reference: metrics, Christoffels, geodesics, Kerr, Carter, disc thermodynamics, validation strategy. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Engineering reference: backend abstraction, the four GPU pipelines, shader sharing, build system, CI/CD, distribution, testing. |
| [`docs/TODO.md`](docs/TODO.md) | Exhaustive phased task list with commit-SHA-tagged checkboxes. |
| [`docs/PHASE7_WEBGPU.md`](docs/PHASE7_WEBGPU.md) | WebGPU + WASM design notes and HLSL to WGSL translation cheatsheet. |
| [`docs/PHASE8_CUDA.md`](docs/PHASE8_CUDA.md) | CUDA offline backend implementation notes. |
| [`docs/NEXT_STEPS_MAC.md`](docs/NEXT_STEPS_MAC.md) | macOS bring-up: Xcode, codesign, notarization, `.dmg` packaging. |
| [`docs/NEXT_STEPS_WINDOWS.md`](docs/NEXT_STEPS_WINDOWS.md) | Windows bring-up: LunarG SDK, WiX, SmartScreen, signing posture. |

The [project site](https://mal0ware.github.io/Singularity/) renders the curated subset (landing, physics, architecture, about, download) with KaTeX-rendered math and the embedded WebGPU demo.

## Earlier renders

The first 2D output, kept as design milestones and as a sanity check for the GPU pipelines. The CPU and WebGPU renders from this stage are under [Renders](#renders).

![100 null geodesics bending past a Schwarzschild black hole in the equatorial plane. Geometrized units: M = 1, rs = 2, viewport 50 M across. Rays inside b_crit ≈ 2.6 rs are captured; the rest loop around the photon sphere and escape.](docs/images/phase1_2d_toy.png)

*Phase 1: 100 null geodesics in 2D Schwarzschild, CPU integrator only.*

![Equatorial null geodesics past a near-extremal Kerr black hole at a/M = 0.9. Frame dragging is visible in the asymmetry between prograde (warm colours) and retrograde (cool) rays; the event horizon is smaller than the Schwarzschild case (r+ = 1.44 M vs 2 M). Rendered via singularity_cli --mode kerr-2d-toy.](docs/images/kerr_2d_toy_a09.png)

*Kerr equatorial ray fan at `a/M = 0.9`. Warm rays travel prograde with the spin; cool rays travel retrograde against it. The asymmetry in their bending is frame-dragging.*

## Citation

```bibtex
@software{singularity_2026,
  author  = {{mal0ware}},
  title   = {Singularity: a real-time physically-accurate black hole renderer},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/mal0ware/Singularity},
  note    = {Cross-platform Schwarzschild and Kerr geodesic ray-tracer with
             Metal, Vulkan, WebGPU, and CUDA backends using shared C++ geodesic
             headers}
}
```

For the underlying GR and lensing math, cite the paper the implementation derives from: James, Tunzelmann, Franklin, & Thorne, *Class. Quantum Grav.* **32** (2015) 065001 (the *Interstellar* VFX paper). Cite the textbooks listed in [`docs/PHYSICS.md`](docs/PHYSICS.md) as well.

## License

Code (including shaders): [MIT](LICENSE).
Documentation and rendered images: [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See [`LICENSE`](LICENSE) for the code license and [`LICENSE-docs.md`](LICENSE-docs.md) for the documentation and media licensing terms.

## Acknowledgments

Source material that defined the project's scope:

- Kavan Dave, *I Coded a Black Hole Simulator in C++*, which set the MVP scope for Phases 1 through 3.
- ScienceClic, *Could the physics in Interstellar be real?*, which led to the Kerr, Doppler, and Carter-constant work.

Physics references in `docs/PHYSICS.md` cite Misner, Thorne, & Wheeler's *Gravitation*; Sean Carroll's *Spacetime and Geometry*; and Kip Thorne's *The Science of Interstellar*. The Kerr lensing implementation follows James, Tunzelmann, Franklin, & Thorne (2015).
