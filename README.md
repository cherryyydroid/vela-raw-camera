# Vela Raw

Pure stills cinema-flat RAW photography camera for Android 14 (API 34, `minSdk = 31`), tuned for Snapdragon 695 + 64MP Quad-Bayer sensors (OV64B class) and styled with the **Exhale Liquid Glass** design system — strictly zero Material Design widgets and zero video recording features, permissions, or code.

## Key Features
- **Direct Camera2 RAW Pipeline**: Saves true linear Bayer `.dng` files via `android.hardware.camera2.DngCreator` into `DCIM/VelaRaw/` for direct editing in Adobe Lightroom Mobile.
- **64MP Max Resolution + Safe Fallback**: Queries `SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION` (API 31+) and `REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR`; transparently falls back to full-sensor native `RAW_SENSOR` + optional 4-frame Bayer-safe burst alignment merge when HAL restricts third-party apps.
- **Max-Light Exposure Engine**: Prioritizes clean base ISO (`100–400`) and longer safe handheld shutter speeds (`1/30s`, `1/20s`, `1/15s`), with full manual overrides (`ISO`, shutter `1/4000s–1s`, manual focus, WB Kelvin, EV bias, metering).
- **Cinema-Flat Neutral Output**: Configures `EDGE_MODE_OFF`, `NOISE_REDUCTION_MODE_MINIMAL`, and a flat neutral tone curve for immediate viewing in Lumen Gallery.
- **Flagship 3x Portrait Engine**: Floating `1x` / `2x` / `3x` focal capsule, continuous depth estimation via ML Kit Subject Segmentation (+ offline face/focus fallback), He et al. Guided Image Filter alpha matting for stray hair/glasses, and progressive optical disc bokeh with AGSL `RuntimeShader` previewing (`f/1.4`–`f/16`). Dual-saves untouched `.dng` plus neutral depth-blurred portrait.
- **Exhale Liquid Glass UI**: 5-layer translucent glass depth, dynamic photo-blurred atmospheric backgrounds, AGSL SDF metaball **Melt Nav Bar Transition** (`PHOTO | 3x PORTRAIT | PRO`), spring physics, elastic overscroll, and full **Clear Chem** live glass tuning in Settings.

## Zero-PC Cloud APK Build
Every push to `main` (or manual **Actions → Build Vela Raw APK → Run workflow**) compiles and uploads:
- `VelaRaw-debug-apk` (`app-debug.apk`)
- `VelaRaw-release-apk` (`app-release.apk`, debug-signed fallback when no release keystore is configured)

Download directly from GitHub Actions artifacts on your Android phone and install.

## Local Build
```bash
./gradlew assembleDebug
```