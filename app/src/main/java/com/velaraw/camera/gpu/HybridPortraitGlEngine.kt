package com.velaraw.camera.gpu

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.portrait.BokehRenderer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig as KhronosEGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * **Unified OpenGL ES 3.0 Hybrid Portrait Engine** (GLSL ES 3.00 ONLY — zero AGSL!).
 *
 * Shared **pixel-for-pixel** across:
 * 1. **Camera Capture** (offscreen EGL, half-res creamy bokeh + 3×3 tent fill + full-res MRT Dual `.cube` 3D LUT).
 * 2. **Live ~1080p Editor Preview** (`GLSurfaceView` on-demand renderer, ~60fps sliders & Refine Brush).
 * 3. **Full-Res Overlapping Tiled Export** (`TiledPortraitExporter` apron-padded `BitmapRegionDecoder` tiles).
 *
 * Optical features:
 * - Manual 4-tap bilinear unpacking of **16-bit RG continuous depth** (zero 8-bit banding / wraparound spikes).
 * - Separate `GL_NEAREST` **multi-subject ID map** (`0` = bg, `1..N` = distinct subjects) for 0ms whole-subject lock.
 * - Hardware **mipmapped `textureLod`** + **Interleaved Gradient Noise** angular jitter across a 42-tap
 *   Vogel/Poisson linear-RGB disc kernel + soft-knee specular highlight discs (zero dotted night lights!).
 * - Fast **3×3 tent fill pass** strictly on the background bokeh FBO before compositing full-res sharp subject.
 */
object HybridPortraitGlEngine {

    private const val TILE_PASS_BOKEH_DIV = 2

    private val QUAD_FBO_COORDS = floatArrayOf(
        -1f, -1f, 0f, 0f,
         1f, -1f, 1f, 0f,
        -1f,  1f, 0f, 1f,
         1f,  1f, 1f, 1f
    )

    // Screen quad flips V so Bitmap row 0 (top) displays upright in GLSurfaceView.
    private val QUAD_SCREEN_COORDS = floatArrayOf(
        -1f, -1f, 0f, 1f,
         1f, -1f, 1f, 1f,
        -1f,  1f, 0f, 0f,
         1f,  1f, 1f, 0f
    )

    private const val VERT_SHADER = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

    private const val VIEWPORT_VERT_SHADER = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
uniform float uZoom;
uniform vec2 uPanNorm;
out vec2 vUv;
void main() {
    vUv = (aUv - vec2(0.5)) / max(uZoom, 1.0) + vec2(0.5) - uPanNorm;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

    private const val COMMON_GLSL = """
vec3 srgbToLinear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(hi, lo, step(c, vec3(0.04045)));
}
vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, step(c, vec3(0.0031308)));
}
float highlightSoftKnee(float lum) {
    return 1.0 + 1.2 * smoothstep(0.65, 1.0, lum);
}
float unpackRg16(vec2 rg) {
    return (rg.r * 255.0 * 256.0 + rg.g * 255.0) / 65535.0;
}
float sampleDepth16(sampler2D depthTex, vec2 fullUv) {
    vec2 clamped = clamp(fullUv, vec2(0.0), vec2(1.0));
    ivec2 sz = textureSize(depthTex, 0);
    vec2 f = clamped * vec2(max(sz.x - 1, 1), max(sz.y - 1, 1));
    ivec2 p0 = ivec2(floor(f));
    ivec2 p1 = min(p0 + ivec2(1, 1), sz - ivec2(1, 1));
    vec2 t = f - vec2(p0);
    float d00 = unpackRg16(texelFetch(depthTex, ivec2(p0.x, p0.y), 0).rg);
    float d10 = unpackRg16(texelFetch(depthTex, ivec2(p1.x, p0.y), 0).rg);
    float d01 = unpackRg16(texelFetch(depthTex, ivec2(p0.x, p1.y), 0).rg);
    float d11 = unpackRg16(texelFetch(depthTex, ivec2(p1.x, p1.y), 0).rg);
    return mix(mix(d00, d10, t.x), mix(d01, d11, t.x), t.y);
}
float sampleMatteLinear(sampler2D depthTex, vec2 fullUv) {
    vec2 clamped = clamp(fullUv, vec2(0.0), vec2(1.0));
    ivec2 sz = textureSize(depthTex, 0);
    vec2 f = clamped * vec2(max(sz.x - 1, 1), max(sz.y - 1, 1));
    ivec2 p0 = ivec2(floor(f));
    ivec2 p1 = min(p0 + ivec2(1, 1), sz - ivec2(1, 1));
    vec2 t = f - vec2(p0);
    float m00 = texelFetch(depthTex, ivec2(p0.x, p0.y), 0).b;
    float m10 = texelFetch(depthTex, ivec2(p1.x, p0.y), 0).b;
    float m01 = texelFetch(depthTex, ivec2(p0.x, p1.y), 0).b;
    float m11 = texelFetch(depthTex, ivec2(p1.x, p1.y), 0).b;
    return mix(mix(m00, m10, t.x), mix(m01, m11, t.x), t.y);
}
int sampleSubjectId(sampler2D idTex, vec2 fullUv) {
    ivec2 sz = textureSize(idTex, 0);
    ivec2 p = clamp(ivec2(floor(clamp(fullUv, vec2(0.0), vec2(1.0)) * vec2(sz))), ivec2(0), sz - ivec2(1));
    return int(texelFetch(idTex, p, 0).r * 255.0 + 0.5);
}
// Returns: x = signedCoc [-1..+1], y = effectiveSharpAlpha [0..1], z = depth [0..1], w = brush [0..1]
vec4 evalHybridState(
    vec2 fullUv,
    sampler2D depthTex,
    sampler2D idTex,
    sampler2D brushTex,
    int selectedSubjectId,
    float focalDepth,
    float sharpBand,
    float cocGain,
    float blurActive
) {
    float z = sampleDepth16(depthTex, fullUv);
    float matte = sampleMatteLinear(depthTex, fullUv);
    int sid = sampleSubjectId(idTex, fullUv);
    float brush = clamp(texture(brushTex, clamp(fullUv, vec2(0.0), vec2(1.0))).r, 0.0, 1.0);

    float activeAlpha = 0.0;
    if (selectedSubjectId < 0) {
        activeAlpha = matte;
    } else if (selectedSubjectId > 0) {
        float idHit = (sid == selectedSubjectId) ? 1.0 : 0.0;
        float nearHit = idHit;
        if (nearHit < 0.5 && matte > 0.08) {
            vec2 e = 2.0 / max(vec2(textureSize(idTex, 0)), vec2(1.0));
            if (sampleSubjectId(idTex, fullUv + vec2(e.x, 0.0)) == selectedSubjectId ||
                sampleSubjectId(idTex, fullUv - vec2(e.x, 0.0)) == selectedSubjectId ||
                sampleSubjectId(idTex, fullUv + vec2(0.0, e.y)) == selectedSubjectId ||
                sampleSubjectId(idTex, fullUv - vec2(0.0, e.y)) == selectedSubjectId) {
                nearHit = 0.85;
            }
        }
        activeAlpha = (nearHit > 0.5) ? max(idHit * 0.96, matte) : 0.0;
    } else {
        // Depth-only background focus: foreground subjects blur naturally.
        activeAlpha = 0.0;
    }

    float keepSharpAmt = smoothstep(0.56, 0.92, brush);
    float forceBlurAmt = 1.0 - smoothstep(0.08, 0.44, brush);
    activeAlpha = clamp(mix(activeAlpha, 1.0, keepSharpAmt) * (1.0 - forceBlurAmt), 0.0, 1.0);

    float coc = 0.0;
    if (blurActive > 0.01) {
        if (activeAlpha < 0.85) {
            float delta = z - focalDepth;
            if (!(activeAlpha >= 0.72 && delta <= sharpBand * 1.8)) {
                float ad = abs(delta);
                if (ad > sharpBand) {
                    float mag = clamp((ad - sharpBand) * cocGain, 0.0, 1.0);
                    float sm = mag * mag * (3.0 - 2.0 * mag);
                    if (delta > 0.0) {
                        coc = clamp(sm * 0.82 * (1.0 - activeAlpha), 0.0, 1.0);
                    } else {
                        coc = -clamp(sm * (1.0 - activeAlpha * 0.90), 0.0, 1.0);
                    }
                }
            }
        }
        if (forceBlurAmt > 0.01) {
            float forcedCoc = -max(abs(coc), 0.88 * blurActive);
            coc = mix(coc, forcedCoc, forceBlurAmt);
        }
        coc *= (1.0 - keepSharpAmt);
    }
    return vec4(coc, activeAlpha, z, brush);
}
"""

    private const val CREAMY_BOKEH_FRAG_SHADER = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColorTex;      // Hardware mipmapped source (tile or full/preview frame)
uniform sampler2D uDepthRgTex;    // R=depthHi, G=depthLo, B=subjectMatte, GL_NEAREST
uniform sampler2D uSubjectIdsTex; // R=subjectId (0..250), GL_NEAREST
uniform sampler2D uBrushMaskTex;  // R=brush (128/255 default, 1=KeepSharp, 0=ForceBlur)
uniform vec2 uFullSizePx;         // Full image dimensions in pixels
uniform vec2 uTileUvOrigin;       // Normalized origin inside full image
uniform vec2 uTileUvScale;        // Normalized span of current tile inside full image
uniform vec2 uTilePixelOffset;    // Global pixel offset for seamless IGN across tiles
uniform vec2 uFocusPoint;         // Normalized focus coordinate [0..1]
uniform float uFocalDepth;
uniform int uSelectedSubjectId;   // -1=auto all, 0=depth-only, >0=specific subject ID
uniform float uApertureFStop;
uniform float uSharpBand;
uniform float uCocGain;
uniform float uMaxBlurRadiusPx;   // In FULL image pixel coordinates
uniform float uBlurActive;
out vec4 fragColor;
$COMMON_GLSL

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    vec2 fullUv = uTileUvOrigin + vUv * uTileUvScale;
    vec2 fullInv = 1.0 / max(uFullSizePx, vec2(1.0));
    vec2 tileUvInv = 1.0 / max(uTileUvScale, vec2(0.0001));

    vec4 st = evalHybridState(
        fullUv, uDepthRgTex, uSubjectIdsTex, uBrushMaskTex,
        uSelectedSubjectId, uFocalDepth, uSharpBand, uCocGain, uBlurActive
    );
    float coc = st.x;
    float rawAlpha = st.y;
    float alpha = smoothstep(0.12, 0.88, rawAlpha);

    float bgCoc = clamp(-coc, 0.0, 1.0);
    float bgRadFullPx = bgCoc * uMaxBlurRadiusPx;
    float selfLod = clamp(log2(max(1.0, bgRadFullPx / 3.8)), 0.0, 3.0);
    vec3 centerLin = srgbToLinear(textureLod(uColorTex, clamp(vUv, vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 bgLin = centerLin;

    // 42-tap Vogel/Poisson optical disc gather with hardware mipmap LOD + IGN angular jitter
    const float GOLDEN = 2.39996323;
    const int TAPS = 42;
    float angleJitter = 6.2831853 * ign(gl_FragCoord.xy + uTilePixelOffset);

    if (bgRadFullPx >= 0.9 && alpha < 0.985) {
        vec3 acc = vec3(0.0);
        float wSum = 0.0;
        float selfW = (1.0 - smoothstep(0.18, 0.72, rawAlpha)) * (coc < -0.02 ? 1.0 : 0.12 * (1.0 - rawAlpha));
        if (selfW > 0.001) {
            float lum = dot(centerLin, vec3(0.2126, 0.7152, 0.0722));
            float w = selfW * highlightSoftKnee(lum);
            acc += srgbToLinear(textureLod(uColorTex, clamp(vUv, vec2(0.0), vec2(1.0)), selfLod * 0.5).rgb) * w;
            wSum += w;
        }
        for (int i = 0; i < TAPS; i++) {
            float frac = sqrt((float(i) + 0.5) / float(TAPS));
            float ang = float(i) * GOLDEN + angleJitter;
            vec2 offFullPx = vec2(cos(ang), sin(ang)) * (frac * bgRadFullPx);
            vec2 sFullUv = clamp(fullUv + offFullPx * fullInv, vec2(0.0), vec2(1.0));
            vec2 sTileUv = clamp((sFullUv - uTileUvOrigin) * tileUvInv, vec2(0.0), vec2(1.0));

            vec4 sst = evalHybridState(
                sFullUv, uDepthRgTex, uSubjectIdsTex, uBrushMaskTex,
                uSelectedSubjectId, uFocalDepth, uSharpBand, uCocGain, uBlurActive
            );
            // Strict bleed blocking: active subject pixels NEVER leak into blurred background!
            float mW = (1.0 - smoothstep(0.16, 0.70, sst.y)) * (sst.x < -0.02 ? 1.0 : 0.08 * (1.0 - sst.y));
            if (mW <= 0.001) continue;

            vec3 sLin = srgbToLinear(textureLod(uColorTex, sTileUv, selfLod).rgb);
            float sLum = dot(sLin, vec3(0.2126, 0.7152, 0.0722));
            float tw = exp(-frac * frac * 0.22) * mW * highlightSoftKnee(sLum);
            acc += sLin * tw;
            wSum += tw;
        }
        if (wSum > 0.0001) bgLin = acc / wSum;
    }

    vec3 compLin = mix(bgLin, centerLin, alpha);
    if (abs(coc) < 0.01 && alpha < 0.10) compLin = centerLin;

    // Soft foreground-in-front-of-focus occlusion scatter (stored coverage in A)
    float fgSearchFullPx = max(2.0, uMaxBlurRadiusPx * 0.65);
    float fgLod = clamp(log2(max(1.0, fgSearchFullPx / 4.2)), 0.0, 3.0);
    float fgCov = 0.0;
    if (uBlurActive > 0.01 && (alpha > 0.05 || coc > 0.04)) {
        vec3 fgAcc = vec3(0.0);
        float fgWSum = 0.0;
        float fgA = 0.0;
        for (int i = 0; i < TAPS; i++) {
            float frac = sqrt((float(i) + 0.5) / float(TAPS));
            float ang = float(i) * GOLDEN + angleJitter;
            vec2 offFullPx = vec2(cos(ang), sin(ang)) * (frac * fgSearchFullPx);
            vec2 sFullUv = clamp(fullUv + offFullPx * fullInv, vec2(0.0), vec2(1.0));
            vec2 sTileUv = clamp((sFullUv - uTileUvOrigin) * tileUvInv, vec2(0.0), vec2(1.0));

            vec4 sst = evalHybridState(
                sFullUv, uDepthRgTex, uSubjectIdsTex, uBrushMaskTex,
                uSelectedSubjectId, uFocalDepth, uSharpBand, uCocGain, uBlurActive
            );
            float fMask = (sst.x > 0.06 && sst.y < 0.35) ? clamp(sst.x, 0.0, 1.0) : 0.0;
            if (fMask <= 0.04) continue;
            float reach = fMask * 0.95;
            if (frac <= reach) {
                float feather = smoothstep(reach, reach * 0.25, frac);
                float tw = exp(-frac * frac * 0.22) * feather * fMask;
                vec3 sLin = srgbToLinear(textureLod(uColorTex, sTileUv, fgLod).rgb);
                float spec = highlightSoftKnee(dot(sLin, vec3(0.2126, 0.7152, 0.0722)));
                fgAcc += sLin * tw * spec;
                fgWSum += tw * spec;
                fgA += feather * fMask * 0.064;
            }
        }
        if (fgWSum > 0.0001 && fgA > 0.001) {
            float ovA = clamp(fgA, 0.0, 0.78);
            compLin = mix(compLin, fgAcc / fgWSum, ovA);
            fgCov = ovA;
        }
    }
    if (coc > 0.08 && rawAlpha < 0.25) fgCov = 1.0;

    fragColor = vec4(linearToSrgb(compLin), clamp(fgCov, 0.0, 1.0));
}
"""

    // Pass 1b: 3x3 tent fill strictly on the background bokeh FBO (glass-smooth bokeh orbs!).
    private const val TENT_FILL_FRAG_SHADER = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uBokehTex;
uniform vec2 uTexelSize;
out vec4 fragColor;
void main() {
    vec2 dx = vec2(uTexelSize.x, 0.0);
    vec2 dy = vec2(0.0, uTexelSize.y);
    vec4 sum =
        texture(uBokehTex, vUv - dx - dy) * 1.0 +
        texture(uBokehTex, vUv      - dy) * 2.0 +
        texture(uBokehTex, vUv + dx - dy) * 1.0 +
        texture(uBokehTex, vUv - dx     ) * 2.0 +
        texture(uBokehTex, vUv          ) * 4.0 +
        texture(uBokehTex, vUv + dx     ) * 2.0 +
        texture(uBokehTex, vUv - dx + dy) * 1.0 +
        texture(uBokehTex, vUv      + dy) * 2.0 +
        texture(uBokehTex, vUv + dx + dy) * 1.0;
    fragColor = sum * (1.0 / 16.0);
}
"""

    // Pass 2 (Single target): Full-res sharp subject composite + Dual .cube 3D LUT + optional brush overlay.
    private const val COMPOSITE_SINGLE_FRAG_SHADER = """#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uBokehTex;
uniform sampler2D uDepthRgTex;
uniform sampler2D uSubjectIdsTex;
uniform sampler2D uBrushMaskTex;
uniform sampler3D uSubjectLut;
uniform sampler3D uBgLut;
uniform vec2 uTileUvOrigin;
uniform vec2 uTileUvScale;
uniform float uFocalDepth;
uniform int uSelectedSubjectId;
uniform float uSharpBand;
uniform float uCocGain;
uniform float uBlurActive;
uniform float uSubjLutScale;
uniform float uSubjLutBias;
uniform float uBgLutScale;
uniform float uBgLutBias;
uniform float uLutIntensity;
uniform float uShowBrushOverlay;
uniform float uShowOriginal;
out vec4 fragColor;
$COMMON_GLSL

void main() {
    if (vUv.x < 0.0 || vUv.x > 1.0 || vUv.y < 0.0 || vUv.y > 1.0) {
        fragColor = vec4(0.04, 0.045, 0.055, 1.0);
        return;
    }
    vec3 sharpSrgb = texture(uColorTex, vUv).rgb;
    if (uShowOriginal > 0.5) {
        fragColor = vec4(sharpSrgb, 1.0);
        return;
    }
    vec2 fullUv = uTileUvOrigin + vUv * uTileUvScale;
    vec4 bokehSample = texture(uBokehTex, vUv);
    vec4 st = evalHybridState(
        fullUv, uDepthRgTex, uSubjectIdsTex, uBrushMaskTex,
        uSelectedSubjectId, uFocalDepth, uSharpBand, uCocGain, uBlurActive
    );
    float coc = st.x;
    float alpha = st.y;

    float sharpMix = 1.0;
    if (uBlurActive > 0.01) {
        if (coc > 0.08 && alpha < 0.25) {
            sharpMix = 0.0;
        } else {
            float focalSharp = 1.0 - smoothstep(0.01, 0.14, abs(coc));
            float baseSharp = max(smoothstep(0.12, 0.88, alpha), focalSharp * (1.0 - smoothstep(0.08, 0.35, coc)));
            sharpMix = clamp(baseSharp * (1.0 - bokehSample.a), 0.0, 1.0);
        }
    }
    vec3 rawSrgb = clamp(mix(bokehSample.rgb, sharpSrgb, sharpMix), 0.0, 1.0);

    // Always use raw subject matte for skin-preserving Dual .cube 3D LUTs.
    float rawMatte = sampleMatteLinear(uDepthRgTex, fullUv);
    float subjMix = smoothstep(0.18, 0.82, rawMatte);
    vec3 outSrgb = rawSrgb;
    if (uLutIntensity > 0.005) {
        vec3 subOut = texture(uSubjectLut, rawSrgb * uSubjLutScale + vec3(uSubjLutBias)).rgb;
        vec3 bgOut = texture(uBgLut, rawSrgb * uBgLutScale + vec3(uBgLutBias)).rgb;
        outSrgb = clamp(mix(rawSrgb, mix(bgOut, subOut, subjMix), clamp(uLutIntensity, 0.0, 1.0)), 0.0, 1.0);
    }

    if (uShowBrushOverlay > 0.5) {
        float brush = st.w;
        float keepAmt = smoothstep(0.56, 0.90, brush);
        float blurAmt = 1.0 - smoothstep(0.10, 0.44, brush);
        outSrgb = mix(outSrgb, vec3(0.18, 0.85, 0.42), keepAmt * 0.38);
        outSrgb = mix(outSrgb, vec3(1.00, 0.62, 0.14), blurAmt * 0.38);
    }
    fragColor = vec4(outSrgb, 1.0);
}
"""

    // Pass 2 (MRT Capture): Simultaneous Neutral RAW + Dual .cube 3D LUT LUMO outputs!
    private const val COMPOSITE_MRT_FRAG_SHADER = """#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uBokehTex;
uniform sampler2D uDepthRgTex;
uniform sampler2D uSubjectIdsTex;
uniform sampler2D uBrushMaskTex;
uniform sampler3D uSubjectLut;
uniform sampler3D uBgLut;
uniform vec2 uTileUvOrigin;
uniform vec2 uTileUvScale;
uniform float uFocalDepth;
uniform int uSelectedSubjectId;
uniform float uSharpBand;
uniform float uCocGain;
uniform float uBlurActive;
uniform float uSubjLutScale;
uniform float uSubjLutBias;
uniform float uBgLutScale;
uniform float uBgLutBias;
uniform float uLutIntensity;
layout(location = 0) out vec4 fragRaw;
layout(location = 1) out vec4 fragLumo;
$COMMON_GLSL

void main() {
    vec3 sharpSrgb = texture(uColorTex, vUv).rgb;
    vec2 fullUv = uTileUvOrigin + vUv * uTileUvScale;
    vec4 bokehSample = texture(uBokehTex, vUv);
    vec4 st = evalHybridState(
        fullUv, uDepthRgTex, uSubjectIdsTex, uBrushMaskTex,
        uSelectedSubjectId, uFocalDepth, uSharpBand, uCocGain, uBlurActive
    );
    float coc = st.x;
    float alpha = st.y;

    float sharpMix = 1.0;
    if (uBlurActive > 0.01) {
        if (coc > 0.08 && alpha < 0.25) {
            sharpMix = 0.0;
        } else {
            float focalSharp = 1.0 - smoothstep(0.01, 0.14, abs(coc));
            float baseSharp = max(smoothstep(0.12, 0.88, alpha), focalSharp * (1.0 - smoothstep(0.08, 0.35, coc)));
            sharpMix = clamp(baseSharp * (1.0 - bokehSample.a), 0.0, 1.0);
        }
    }
    vec3 rawSrgb = clamp(mix(bokehSample.rgb, sharpSrgb, sharpMix), 0.0, 1.0);
    fragRaw = vec4(rawSrgb, 1.0);

    float rawMatte = sampleMatteLinear(uDepthRgTex, fullUv);
    float subjMix = smoothstep(0.18, 0.82, rawMatte);
    vec3 subOut = texture(uSubjectLut, rawSrgb * uSubjLutScale + vec3(uSubjLutBias)).rgb;
    vec3 bgOut = texture(uBgLut, rawSrgb * uBgLutScale + vec3(uBgLutBias)).rgb;
    vec3 lutOut = mix(bgOut, subOut, subjMix);
    fragLumo = vec4(clamp(mix(rawSrgb, lutOut, clamp(uLutIntensity, 0.0, 1.0)), 0.0, 1.0), 1.0);
}
"""

    fun computeFullMaxBlurRadiusPx(fullW: Int, fullH: Int, fStop: Float): Float {
        val blurFactor = BokehRenderer.apertureToBlurFactor(fStop)
        if (blurFactor <= 0.01f) return 0f
        return (minOf(fullW, fullH) * 0.0195f * blurFactor).coerceIn(3f, 68f)
    }

    data class CaptureMrtResult(
        val rawBitmap: Bitmap,
        val lumoBitmap: Bitmap?,
        val backendLabel: String,
        val bokehHalfMs: Long,
        val compositeLutMs: Long
    )

    data class RenderParams(
        val focusX: Float = 0.5f,
        val focusY: Float = 0.45f,
        val focalDepth: Float = 0.72f,
        val selectedSubjectId: Int = -1,
        val fStop: Float = 2.0f,
        val lutIntensity: Float = 1.0f,
        val showBrushOverlay: Boolean = false,
        val showOriginal: Boolean = false,
        val zoom: Float = 1.0f,
        val panNormX: Float = 0.0f,
        val panNormY: Float = 0.0f
    )

    /**
     * **Fast Capture Pipeline** (~0.4–0.6s on Adreno 619):
     * Half-res mipmapped creamy bokeh -> 3×3 tent fill -> full-res MRT Dual `.cube` 3D LUT pass.
     */
    fun renderCaptureDualMrt(
        sharpSource: Bitmap,
        invDepth: FloatArray,
        subjectMatte: FloatArray,
        subjectIds: ByteArray?,
        dmW: Int,
        dmH: Int,
        focalDepth: Float,
        selectedSubjectId: Int,
        fStop: Float,
        subjectLut: CubeLutEngine.CubeLut3D?,
        backgroundLut: CubeLutEngine.CubeLut3D?,
        lutIntensity: Float,
        wantLumo: Boolean,
        focusPoint: Pair<Float, Float> = 0.5f to 0.45f
    ): CaptureMrtResult? {
        val fullW = sharpSource.width
        val fullH = sharpSource.height
        val byteCountLong = fullW.toLong() * fullH.toLong() * 4L
        if (fullW <= 0 || fullH <= 0 || byteCountLong > 128L * 1024L * 1024L) return null
        if (invDepth.size < dmW * dmH || subjectMatte.size < dmW * dmH) return null

        val needLumo = wantLumo && subjectLut != null && backgroundLut != null
        val halfW = (fullW / 2).coerceAtLeast(64)
        val halfH = (fullH / 2).coerceAtLeast(64)

        val egl = EglSession.create(16, 16) ?: return null
        var progBokeh = 0
        var progTent = 0
        var progMrt = 0
        var progSingle = 0
        var fboHalfA = 0
        var fboHalfB = 0
        var fboFull = 0
        var texColor = 0
        var texDepthRg = 0
        var texIds = 0
        var texBrush = 0
        var texHalfA = 0
        var texHalfB = 0
        var texRawOut = 0
        var texLumoOut = 0
        var texSubjLut = 0
        var texBgLut = 0
        var rawBmp: Bitmap? = null
        var lumoBmp: Bitmap? = null

        return try {
            val maxTexArr = IntArray(1)
            GLES30.glGetIntegerv(GLES30.GL_MAX_TEXTURE_SIZE, maxTexArr, 0)
            if (maxOf(fullW, fullH) > maxTexArr[0].coerceAtLeast(2048)) return null

            val maxAttArr = IntArray(1)
            GLES30.glGetIntegerv(GLES30.GL_MAX_COLOR_ATTACHMENTS, maxAttArr, 0)
            val supportsMrt = maxAttArr[0] >= 2

            texColor = createMipmappedBitmapTexture(sharpSource)
            texDepthRg = createDepthRgMatteTexture(invDepth, subjectMatte, dmW, dmH)
            texIds = createByteRTextureNearest(subjectIds ?: ByteArray(dmW * dmH), dmW, dmH)
            texBrush = createDefaultBrushTexture()

            texHalfA = createEmptyRgbaTexture(halfW, halfH)
            texHalfB = createEmptyRgbaTexture(halfW, halfH)
            fboHalfA = createFbo(texHalfA)
            fboHalfB = createFbo(texHalfB)

            val blurFactor = BokehRenderer.apertureToBlurFactor(fStop)
            val sharpBand = BokehRenderer.dofDeadZoneForAperture(fStop) * 1.35f
            val cocGain = BokehRenderer.cocApertureGain(fStop) * 1.10f
            val maxRadiusFull = computeFullMaxBlurRadiusPx(fullW, fullH, fStop)

            // Pass 1: Half-res creamy mipmapped Vogel bokeh
            val tBokeh0 = System.nanoTime()
            progBokeh = compileProgram(VERT_SHADER, CREAMY_BOKEH_FRAG_SHADER) ?: return null
            progTent = compileProgram(VERT_SHADER, TENT_FILL_FRAG_SHADER) ?: return null

            drawCreamyBokehPass(
                prog = progBokeh,
                fbo = fboHalfA,
                viewW = halfW,
                viewH = halfH,
                texColor = texColor,
                texDepthRg = texDepthRg,
                texIds = texIds,
                texBrush = texBrush,
                fullW = fullW,
                fullH = fullH,
                tileOriginX = 0f,
                tileOriginY = 0f,
                tileScaleX = 1f,
                tileScaleY = 1f,
                tilePixelOffsetX = 0f,
                tilePixelOffsetY = 0f,
                focusX = focusPoint.first,
                focusY = focusPoint.second,
                focalDepth = focalDepth,
                selectedSubjectId = selectedSubjectId,
                fStop = fStop,
                sharpBand = sharpBand,
                cocGain = cocGain,
                maxRadiusFull = maxRadiusFull,
                blurFactor = blurFactor
            )

            // Pass 1b: 3x3 tent fill strictly on background bokeh FBO
            drawTentFillPass(progTent, fboHalfB, texHalfA, halfW, halfH)
            GLES30.glFinish()
            val halfMs = ((System.nanoTime() - tBokeh0) / 1_000_000L).coerceAtLeast(1L)

            // Pass 2: Full-res composite + MRT Dual .cube 3D LUT
            val tComp0 = System.nanoTime()
            texRawOut = createEmptyRgbaTexture(fullW, fullH)
            val fallbackLut = if (!needLumo) createIdentityLut3D() else 0
            if (needLumo) {
                texLumoOut = createEmptyRgbaTexture(fullW, fullH)
                texSubjLut = createLut3DTexture(subjectLut!!)
                texBgLut = createLut3DTexture(backgroundLut!!)
            } else {
                texSubjLut = fallbackLut
                texBgLut = fallbackLut
            }

            var usedMrt = false
            val fbos = IntArray(1)
            GLES30.glGenFramebuffers(1, fbos, 0)
            fboFull = fbos[0]
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboFull)
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, texRawOut, 0)

            val subjSize = if (needLumo) subjectLut!!.size else 2
            val bgSize = if (needLumo) backgroundLut!!.size else 2

            if (needLumo && supportsMrt) {
                GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT1, GLES30.GL_TEXTURE_2D, texLumoOut, 0)
                GLES30.glDrawBuffers(2, intArrayOf(GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_COLOR_ATTACHMENT1), 0)
                if (GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE) {
                    progMrt = compileProgram(VERT_SHADER, COMPOSITE_MRT_FRAG_SHADER) ?: 0
                    if (progMrt != 0) {
                        usedMrt = true
                        drawCompositePass(
                            prog = progMrt,
                            viewportW = fullW,
                            viewportH = fullH,
                            quad = QUAD_FBO_COORDS,
                            texColor = texColor,
                            texBokeh = texHalfB,
                            texDepthRg = texDepthRg,
                            texIds = texIds,
                            texBrush = texBrush,
                            texSubjLut = texSubjLut,
                            texBgLut = texBgLut,
                            tileOriginX = 0f,
                            tileOriginY = 0f,
                            tileScaleX = 1f,
                            tileScaleY = 1f,
                            focalDepth = focalDepth,
                            selectedSubjectId = selectedSubjectId,
                            sharpBand = sharpBand,
                            cocGain = cocGain,
                            blurFactor = blurFactor,
                            subjSize = subjSize,
                            bgSize = bgSize,
                            lutIntensity = lutIntensity,
                            showBrushOverlay = false,
                            showOriginal = false
                        )
                    }
                }
            }

            if (!usedMrt) {
                GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT1, GLES30.GL_TEXTURE_2D, 0, 0)
                GLES30.glDrawBuffers(1, intArrayOf(GLES30.GL_COLOR_ATTACHMENT0), 0)
                progSingle = compileProgram(VERT_SHADER, COMPOSITE_SINGLE_FRAG_SHADER) ?: return null
                // Render Neutral RAW first
                drawCompositePass(
                    prog = progSingle, viewportW = fullW, viewportH = fullH, quad = QUAD_FBO_COORDS,
                    texColor = texColor, texBokeh = texHalfB, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                    texSubjLut = texSubjLut, texBgLut = texBgLut,
                    tileOriginX = 0f, tileOriginY = 0f, tileScaleX = 1f, tileScaleY = 1f,
                    focalDepth = focalDepth, selectedSubjectId = selectedSubjectId,
                    sharpBand = sharpBand, cocGain = cocGain, blurFactor = blurFactor,
                    subjSize = subjSize, bgSize = bgSize, lutIntensity = 0f,
                    showBrushOverlay = false, showOriginal = false
                )
                if (needLumo) {
                    // Render LUMO into attachment 0 switched to texLumoOut!
                    // Keep texRawOut intact by reading RAW first.
                    val byteCount = byteCountLong.toInt()
                    val buf = ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder())
                    GLES30.glReadPixels(0, 0, fullW, fullH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
                    if (GLES30.glGetError() != GLES30.GL_NO_ERROR) return null
                    buf.rewind()
                    rawBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888).also { it.copyPixelsFromBuffer(buf) }

                    GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, texLumoOut, 0)
                    drawCompositePass(
                        prog = progSingle, viewportW = fullW, viewportH = fullH, quad = QUAD_FBO_COORDS,
                        texColor = texColor, texBokeh = texHalfB, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                        texSubjLut = texSubjLut, texBgLut = texBgLut,
                        tileOriginX = 0f, tileOriginY = 0f, tileScaleX = 1f, tileScaleY = 1f,
                        focalDepth = focalDepth, selectedSubjectId = selectedSubjectId,
                        sharpBand = sharpBand, cocGain = cocGain, blurFactor = blurFactor,
                        subjSize = subjSize, bgSize = bgSize, lutIntensity = lutIntensity,
                        showBrushOverlay = false, showOriginal = false
                    )
                    buf.clear()
                    GLES30.glReadPixels(0, 0, fullW, fullH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
                    if (GLES30.glGetError() != GLES30.GL_NO_ERROR) return null
                    buf.rewind()
                    lumoBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888).also { it.copyPixelsFromBuffer(buf) }
                }
            }

            if (rawBmp == null) {
                val byteCount = byteCountLong.toInt()
                val buf = ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder())
                if (usedMrt) GLES30.glReadBuffer(GLES30.GL_COLOR_ATTACHMENT0)
                GLES30.glReadPixels(0, 0, fullW, fullH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
                if (GLES30.glGetError() != GLES30.GL_NO_ERROR) return null
                buf.rewind()
                rawBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888).also { it.copyPixelsFromBuffer(buf) }

                if (needLumo) {
                    if (usedMrt) GLES30.glReadBuffer(GLES30.GL_COLOR_ATTACHMENT1)
                    buf.clear()
                    GLES30.glReadPixels(0, 0, fullW, fullH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
                    if (GLES30.glGetError() != GLES30.GL_NO_ERROR) return null
                    buf.rewind()
                    lumoBmp = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888).also { it.copyPixelsFromBuffer(buf) }
                }
            }

            val compMs = ((System.nanoTime() - tComp0) / 1_000_000L).coerceAtLeast(1L)
            val label = when {
                usedMrt -> "GLES30-CreamyMRT"
                needLumo -> "GLES30-Creamy2P"
                else -> "GLES30-CreamyRAW"
            }
            CaptureMrtResult(rawBmp!!, lumoBmp, label, halfMs, compMs)
        } catch (_: Throwable) {
            rawBmp?.let { if (!it.isRecycled) it.recycle() }
            lumoBmp?.let { if (!it.isRecycled) it.recycle() }
            null
        } finally {
            if (fboHalfA != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboHalfA), 0) }
            if (fboHalfB != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboHalfB), 0) }
            if (fboFull != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboFull), 0) }
            val uniqueTex = setOf(texColor, texDepthRg, texIds, texBrush, texHalfA, texHalfB, texRawOut, texLumoOut, texSubjLut, texBgLut)
                .filter { it != 0 }.toIntArray()
            if (uniqueTex.isNotEmpty()) runCatching { GLES30.glDeleteTextures(uniqueTex.size, uniqueTex, 0) }
            if (progBokeh != 0) runCatching { GLES30.glDeleteProgram(progBokeh) }
            if (progTent != 0) runCatching { GLES30.glDeleteProgram(progTent) }
            if (progMrt != 0) runCatching { GLES30.glDeleteProgram(progMrt) }
            if (progSingle != 0) runCatching { GLES30.glDeleteProgram(progSingle) }
            egl.release()
        }
    }

    /**
     * Reusable offscreen EGL session for **`TiledPortraitExporter`** (uploads depth/IDs/brush/LUTs ONCE
     * and renders arbitrarily many apron-padded tiles with the EXACT same GLSL ES 3.00 shader!).
     */
    class TiledExportSession private constructor(
        private val egl: EglSession,
        private val fullW: Int,
        private val fullH: Int,
        private val progBokeh: Int,
        private val progTent: Int,
        private val progSingle: Int,
        private val texDepthRg: Int,
        private val texIds: Int,
        private val texBrush: Int,
        private val texSubjLut: Int,
        private val texBgLut: Int,
        private val subjSize: Int,
        private val bgSize: Int
    ) {
        fun renderTileInner(
            paddedTileBmp: Bitmap,
            paddedX: Int,
            paddedY: Int,
            innerOffX: Int,
            innerOffY: Int,
            innerW: Int,
            innerH: Int,
            params: RenderParams,
            lutIntensityOverride: Float = params.lutIntensity
        ): IntArray? {
            val pw = paddedTileBmp.width
            val ph = paddedTileBmp.height
            val halfW = (pw / TILE_PASS_BOKEH_DIV).coerceAtLeast(32)
            val halfH = (ph / TILE_PASS_BOKEH_DIV).coerceAtLeast(32)

            var texTile = 0
            var texHalfA = 0
            var texHalfB = 0
            var texFullOut = 0
            var fboA = 0
            var fboB = 0
            var fboOut = 0
            return try {
                texTile = createMipmappedBitmapTexture(paddedTileBmp)
                texHalfA = createEmptyRgbaTexture(halfW, halfH)
                texHalfB = createEmptyRgbaTexture(halfW, halfH)
                texFullOut = createEmptyRgbaTexture(pw, ph)
                fboA = createFbo(texHalfA)
                fboB = createFbo(texHalfB)
                fboOut = createFbo(texFullOut)

                val blurFactor = BokehRenderer.apertureToBlurFactor(params.fStop)
                val sharpBand = BokehRenderer.dofDeadZoneForAperture(params.fStop) * 1.35f
                val cocGain = BokehRenderer.cocApertureGain(params.fStop) * 1.10f
                val maxRadiusFull = computeFullMaxBlurRadiusPx(fullW, fullH, params.fStop)

                val origX = paddedX.toFloat() / fullW.toFloat()
                val origY = paddedY.toFloat() / fullH.toFloat()
                val scaleX = pw.toFloat() / fullW.toFloat()
                val scaleY = ph.toFloat() / fullH.toFloat()

                drawCreamyBokehPass(
                    prog = progBokeh, fbo = fboA, viewW = halfW, viewH = halfH,
                    texColor = texTile, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                    fullW = fullW, fullH = fullH,
                    tileOriginX = origX, tileOriginY = origY, tileScaleX = scaleX, tileScaleY = scaleY,
                    tilePixelOffsetX = paddedX.toFloat() / TILE_PASS_BOKEH_DIV,
                    tilePixelOffsetY = paddedY.toFloat() / TILE_PASS_BOKEH_DIV,
                    focusX = params.focusX, focusY = params.focusY,
                    focalDepth = params.focalDepth, selectedSubjectId = params.selectedSubjectId,
                    fStop = params.fStop, sharpBand = sharpBand, cocGain = cocGain,
                    maxRadiusFull = maxRadiusFull, blurFactor = blurFactor
                )
                drawTentFillPass(progTent, fboB, texHalfA, halfW, halfH)

                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboOut)
                drawCompositePass(
                    prog = progSingle, viewportW = pw, viewportH = ph, quad = QUAD_FBO_COORDS,
                    texColor = texTile, texBokeh = texHalfB, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                    texSubjLut = texSubjLut, texBgLut = texBgLut,
                    tileOriginX = origX, tileOriginY = origY, tileScaleX = scaleX, tileScaleY = scaleY,
                    focalDepth = params.focalDepth, selectedSubjectId = params.selectedSubjectId,
                    sharpBand = sharpBand, cocGain = cocGain, blurFactor = blurFactor,
                    subjSize = subjSize, bgSize = bgSize, lutIntensity = lutIntensityOverride,
                    showBrushOverlay = false, showOriginal = false
                )

                // Read back ONLY the inner seam-free region!
                val buf = ByteBuffer.allocateDirect(innerW * innerH * 4).order(ByteOrder.nativeOrder())
                GLES30.glReadPixels(innerOffX, innerOffY, innerW, innerH, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
                if (GLES30.glGetError() != GLES30.GL_NO_ERROR) return null
                buf.rewind()
                val outArgb = IntArray(innerW * innerH)
                for (i in outArgb.indices) {
                    val r = buf.get().toInt() and 0xFF
                    val g = buf.get().toInt() and 0xFF
                    val b = buf.get().toInt() and 0xFF
                    buf.get()
                    outArgb[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                outArgb
            } catch (_: Throwable) {
                null
            } finally {
                if (fboA != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboA), 0) }
                if (fboB != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboB), 0) }
                if (fboOut != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboOut), 0) }
                val texs = intArrayOf(texTile, texHalfA, texHalfB, texFullOut).filter { it != 0 }.toIntArray()
                if (texs.isNotEmpty()) runCatching { GLES30.glDeleteTextures(texs.size, texs, 0) }
            }
        }

        fun close() {
            val unique = setOf(texDepthRg, texIds, texBrush, texSubjLut, texBgLut).filter { it != 0 }.toIntArray()
            if (unique.isNotEmpty()) runCatching { GLES30.glDeleteTextures(unique.size, unique, 0) }
            if (progBokeh != 0) runCatching { GLES30.glDeleteProgram(progBokeh) }
            if (progTent != 0) runCatching { GLES30.glDeleteProgram(progTent) }
            if (progSingle != 0) runCatching { GLES30.glDeleteProgram(progSingle) }
            egl.release()
        }

        companion object {
            fun open(
                fullW: Int,
                fullH: Int,
                depthRgArgb: IntArray,
                matteBytes: ByteArray,
                subjectIds: ByteArray,
                brushMask: ByteArray,
                dmW: Int,
                dmH: Int,
                subjectLut: CubeLutEngine.CubeLut3D?,
                backgroundLut: CubeLutEngine.CubeLut3D?
            ): TiledExportSession? {
                val egl = EglSession.create(16, 16) ?: return null
                return try {
                    val progBokeh = compileProgram(VERT_SHADER, CREAMY_BOKEH_FRAG_SHADER) ?: run { egl.release(); return null }
                    val progTent = compileProgram(VERT_SHADER, TENT_FILL_FRAG_SHADER) ?: run { egl.release(); return null }
                    val progSingle = compileProgram(VERT_SHADER, COMPOSITE_SINGLE_FRAG_SHADER) ?: run { egl.release(); return null }
                    val texDepthRg = createPackedDepthRgTexture(depthRgArgb, matteBytes, dmW, dmH)
                    val texIds = createByteRTextureNearest(subjectIds, dmW, dmH)
                    val texBrush = createBrushTexture(brushMask, dmW, dmH)
                    val hasLuts = subjectLut != null && backgroundLut != null
                    val texSubj = if (hasLuts) createLut3DTexture(subjectLut!!) else createIdentityLut3D()
                    val texBg = if (hasLuts) createLut3DTexture(backgroundLut!!) else texSubj
                    TiledExportSession(
                        egl, fullW, fullH, progBokeh, progTent, progSingle,
                        texDepthRg, texIds, texBrush, texSubj, texBg,
                        if (hasLuts) subjectLut!!.size else 2,
                        if (hasLuts) backgroundLut!!.size else 2
                    )
                } catch (_: Throwable) {
                    egl.release()
                    null
                }
            }
        }
    }

    /**
     * **Live ~1080p OpenGL ES 3.0 `GLSurfaceView.Renderer`** for `PortraitEditorScreen`.
     * Uses the **exact same GLSL ES 3.00 shaders** as Capture & Tiled Export, renders on-demand
     * (`RENDERMODE_WHEN_DIRTY`) at ~60fps during slider/brush drags, and updates `brush_mask` via
     * fast `glTexSubImage2D` in `< 0.5ms`!
     */
    class LiveEditorRenderer : GLSurfaceView.Renderer {
        private class ScenePayload(
            val previewBmp: Bitmap,
            val depthRgArgb: IntArray,
            val matteBytes: ByteArray,
            val subjectIds: ByteArray,
            val brushMask: ByteArray,
            val dmW: Int,
            val dmH: Int,
            val subjLut: CubeLutEngine.CubeLut3D?,
            val bgLut: CubeLutEngine.CubeLut3D?
        )

        private val pendingScene = AtomicReference<ScenePayload?>(null)
        private val pendingBrush = AtomicReference<ByteArray?>(null)
        @Volatile private var params = RenderParams()

        private var viewW = 1
        private var viewH = 1
        private var imgW = 1
        private var imgH = 1
        private var dmW = 1
        private var dmH = 1

        private var progBokeh = 0
        private var progTent = 0
        private var progScreen = 0
        private var texColor = 0
        private var texDepthRg = 0
        private var texIds = 0
        private var texBrush = 0
        private var texSubjLut = 0
        private var texBgLut = 0
        private var subjLutSize = 2
        private var bgLutSize = 2
        private var texHalfA = 0
        private var texHalfB = 0
        private var fboHalfA = 0
        private var fboHalfB = 0
        private var bokehW = 0
        private var bokehH = 0
        private var sceneReady = false

        fun loadScene(
            previewBmp: Bitmap,
            depthRgArgb: IntArray,
            matteBytes: ByteArray,
            subjectIds: ByteArray,
            brushMask: ByteArray,
            dmW: Int,
            dmH: Int,
            subjLut: CubeLutEngine.CubeLut3D?,
            bgLut: CubeLutEngine.CubeLut3D?
        ) {
            pendingScene.set(ScenePayload(previewBmp, depthRgArgb, matteBytes, subjectIds, brushMask, dmW, dmH, subjLut, bgLut))
        }

        fun updateBrushMask(brushMask: ByteArray) {
            pendingBrush.set(brushMask.copyOf())
        }

        fun updateParams(newParams: RenderParams) {
            params = newParams
        }

        override fun onSurfaceCreated(gl: GL10?, config: KhronosEGLConfig?) {
            GLES30.glClearColor(0.04f, 0.045f, 0.055f, 1f)
            progBokeh = compileProgram(VERT_SHADER, CREAMY_BOKEH_FRAG_SHADER) ?: 0
            progTent = compileProgram(VERT_SHADER, TENT_FILL_FRAG_SHADER) ?: 0
            progScreen = compileProgram(VIEWPORT_VERT_SHADER, COMPOSITE_SINGLE_FRAG_SHADER) ?: 0
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            viewW = width.coerceAtLeast(1)
            viewH = height.coerceAtLeast(1)
        }

        override fun onDrawFrame(gl: GL10?) {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(0, 0, viewW, viewH)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

            val incoming = pendingScene.getAndSet(null)
            if (incoming != null) {
                uploadScene(incoming)
            }
            if (!sceneReady || progBokeh == 0 || progTent == 0 || progScreen == 0) return

            val brushUpd = pendingBrush.getAndSet(null)
            if (brushUpd != null && brushUpd.size >= dmW * dmH && texBrush != 0) {
                updateBrushSubImage(texBrush, brushUpd, dmW, dmH)
            }

            val p = params
            val blurFactor = BokehRenderer.apertureToBlurFactor(p.fStop)
            val sharpBand = BokehRenderer.dofDeadZoneForAperture(p.fStop) * 1.35f
            val cocGain = BokehRenderer.cocApertureGain(p.fStop) * 1.10f
            val maxRadiusFull = computeFullMaxBlurRadiusPx(imgW, imgH, p.fStop)

            if (!p.showOriginal) {
                drawCreamyBokehPass(
                    prog = progBokeh, fbo = fboHalfA, viewW = bokehW, viewH = bokehH,
                    texColor = texColor, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                    fullW = imgW, fullH = imgH,
                    tileOriginX = 0f, tileOriginY = 0f, tileScaleX = 1f, tileScaleY = 1f,
                    tilePixelOffsetX = 0f, tilePixelOffsetY = 0f,
                    focusX = p.focusX, focusY = p.focusY,
                    focalDepth = p.focalDepth, selectedSubjectId = p.selectedSubjectId,
                    fStop = p.fStop, sharpBand = sharpBand, cocGain = cocGain,
                    maxRadiusFull = maxRadiusFull, blurFactor = blurFactor
                )
                drawTentFillPass(progTent, fboHalfB, texHalfA, bokehW, bokehH)
            }

            // Aspect-fit image cleanly inside GLSurfaceView!
            val imgAspect = imgW.toFloat() / imgH.coerceAtLeast(1).toFloat()
            val viewAspect = viewW.toFloat() / viewH.coerceAtLeast(1).toFloat()
            val fitW: Int
            val fitH: Int
            if (imgAspect > viewAspect) {
                fitW = viewW
                fitH = (viewW / imgAspect).toInt().coerceAtLeast(1)
            } else {
                fitH = viewH
                fitW = (viewH * imgAspect).toInt().coerceAtLeast(1)
            }
            val vx = (viewW - fitW) / 2
            val vy = (viewH - fitH) / 2

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glViewport(vx, vy, fitW, fitH)
            GLES30.glUseProgram(progScreen)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(progScreen, "uZoom"), p.zoom.coerceIn(1f, 5f))
            GLES30.glUniform2f(GLES30.glGetUniformLocation(progScreen, "uPanNorm"), p.panNormX, p.panNormY)

            drawCompositePass(
                prog = progScreen, viewportW = fitW, viewportH = fitH, quad = QUAD_SCREEN_COORDS,
                texColor = texColor, texBokeh = texHalfB, texDepthRg = texDepthRg, texIds = texIds, texBrush = texBrush,
                texSubjLut = texSubjLut, texBgLut = texBgLut,
                tileOriginX = 0f, tileOriginY = 0f, tileScaleX = 1f, tileScaleY = 1f,
                focalDepth = p.focalDepth, selectedSubjectId = p.selectedSubjectId,
                sharpBand = sharpBand, cocGain = cocGain, blurFactor = blurFactor,
                subjSize = subjLutSize, bgSize = bgLutSize, lutIntensity = p.lutIntensity,
                showBrushOverlay = p.showBrushOverlay, showOriginal = p.showOriginal,
                preserveViewport = true
            )
        }

        private fun uploadScene(s: ScenePayload) {
            releaseTextures()
            imgW = s.previewBmp.width
            imgH = s.previewBmp.height
            dmW = s.dmW
            dmH = s.dmH
            bokehW = (imgW / 2).coerceAtLeast(64)
            bokehH = (imgH / 2).coerceAtLeast(64)

            texColor = createMipmappedBitmapTexture(s.previewBmp)
            texDepthRg = createPackedDepthRgTexture(s.depthRgArgb, s.matteBytes, dmW, dmH)
            texIds = createByteRTextureNearest(s.subjectIds, dmW, dmH)
            texBrush = createBrushTexture(s.brushMask, dmW, dmH)
            val hasLuts = s.subjLut != null && s.bgLut != null
            texSubjLut = if (hasLuts) createLut3DTexture(s.subjLut!!) else createIdentityLut3D()
            texBgLut = if (hasLuts) createLut3DTexture(s.bgLut!!) else texSubjLut
            subjLutSize = if (hasLuts) s.subjLut!!.size else 2
            bgLutSize = if (hasLuts) s.bgLut!!.size else 2

            texHalfA = createEmptyRgbaTexture(bokehW, bokehH)
            texHalfB = createEmptyRgbaTexture(bokehW, bokehH)
            fboHalfA = createFbo(texHalfA)
            fboHalfB = createFbo(texHalfB)
            sceneReady = true
        }

        private fun releaseTextures() {
            if (fboHalfA != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboHalfA), 0) }
            if (fboHalfB != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fboHalfB), 0) }
            val unique = setOf(texColor, texDepthRg, texIds, texBrush, texSubjLut, texBgLut, texHalfA, texHalfB)
                .filter { it != 0 }.toIntArray()
            if (unique.isNotEmpty()) runCatching { GLES30.glDeleteTextures(unique.size, unique, 0) }
            fboHalfA = 0; fboHalfB = 0
            texColor = 0; texDepthRg = 0; texIds = 0; texBrush = 0
            texSubjLut = 0; texBgLut = 0; texHalfA = 0; texHalfB = 0
            sceneReady = false
        }
    }

    // ------------------------------------------------------------------
    // Shared draw routines & GLES 3.0 texture helpers
    // ------------------------------------------------------------------
    private fun drawCreamyBokehPass(
        prog: Int,
        fbo: Int,
        viewW: Int,
        viewH: Int,
        texColor: Int,
        texDepthRg: Int,
        texIds: Int,
        texBrush: Int,
        fullW: Int,
        fullH: Int,
        tileOriginX: Float,
        tileOriginY: Float,
        tileScaleX: Float,
        tileScaleY: Float,
        tilePixelOffsetX: Float,
        tilePixelOffsetY: Float,
        focusX: Float,
        focusY: Float,
        focalDepth: Float,
        selectedSubjectId: Int,
        fStop: Float,
        sharpBand: Float,
        cocGain: Float,
        maxRadiusFull: Float,
        blurFactor: Float
    ) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
        GLES30.glViewport(0, 0, viewW, viewH)
        GLES30.glUseProgram(prog)
        bindQuad(prog, QUAD_FBO_COORDS)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texColor)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uColorTex"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texDepthRg)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uDepthRgTex"), 1)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texIds)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSubjectIdsTex"), 2)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texBrush)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uBrushMaskTex"), 3)

        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uFullSizePx"), fullW.toFloat(), fullH.toFloat())
        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileUvOrigin"), tileOriginX, tileOriginY)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileUvScale"), tileScaleX, tileScaleY)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTilePixelOffset"), tilePixelOffsetX, tilePixelOffsetY)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uFocusPoint"), focusX, focusY)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uFocalDepth"), focalDepth)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSelectedSubjectId"), selectedSubjectId)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uApertureFStop"), fStop)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSharpBand"), sharpBand)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uCocGain"), cocGain)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uMaxBlurRadiusPx"), maxRadiusFull)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBlurActive"), blurFactor)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun drawTentFillPass(progTent: Int, dstFbo: Int, srcTex: Int, w: Int, h: Int) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, dstFbo)
        GLES30.glViewport(0, 0, w, h)
        GLES30.glUseProgram(progTent)
        bindQuad(progTent, QUAD_FBO_COORDS)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTex)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(progTent, "uBokehTex"), 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(progTent, "uTexelSize"), 1f / w.coerceAtLeast(1), 1f / h.coerceAtLeast(1))
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun drawCompositePass(
        prog: Int,
        viewportW: Int,
        viewportH: Int,
        quad: FloatArray,
        texColor: Int,
        texBokeh: Int,
        texDepthRg: Int,
        texIds: Int,
        texBrush: Int,
        texSubjLut: Int,
        texBgLut: Int,
        tileOriginX: Float,
        tileOriginY: Float,
        tileScaleX: Float,
        tileScaleY: Float,
        focalDepth: Float,
        selectedSubjectId: Int,
        sharpBand: Float,
        cocGain: Float,
        blurFactor: Float,
        subjSize: Int,
        bgSize: Int,
        lutIntensity: Float,
        showBrushOverlay: Boolean,
        showOriginal: Boolean,
        preserveViewport: Boolean = false
    ) {
        if (!preserveViewport) GLES30.glViewport(0, 0, viewportW, viewportH)
        GLES30.glUseProgram(prog)
        bindQuad(prog, quad)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texColor)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uColorTex"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texBokeh)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uBokehTex"), 1)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texDepthRg)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uDepthRgTex"), 2)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texIds)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSubjectIdsTex"), 3)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE4)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texBrush)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uBrushMaskTex"), 4)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE5)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, texSubjLut)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSubjectLut"), 5)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE6)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, texBgLut)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uBgLut"), 6)

        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileUvOrigin"), tileOriginX, tileOriginY)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileUvScale"), tileScaleX, tileScaleY)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uFocalDepth"), focalDepth)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSelectedSubjectId"), selectedSubjectId)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSharpBand"), sharpBand)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uCocGain"), cocGain)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBlurActive"), blurFactor)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSubjLutScale"), (subjSize - 1f) / subjSize.toFloat())
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSubjLutBias"), 0.5f / subjSize.toFloat())
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBgLutScale"), (bgSize - 1f) / bgSize.toFloat())
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBgLutBias"), 0.5f / bgSize.toFloat())
        GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uLutIntensity"), lutIntensity.coerceIn(0f, 1f))
        val brushLoc = GLES30.glGetUniformLocation(prog, "uShowBrushOverlay")
        if (brushLoc >= 0) GLES30.glUniform1f(brushLoc, if (showBrushOverlay) 1f else 0f)
        val origLoc = GLES30.glGetUniformLocation(prog, "uShowOriginal")
        if (origLoc >= 0) GLES30.glUniform1f(origLoc, if (showOriginal) 1f else 0f)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun bindQuad(prog: Int, coords: FloatArray) {
        val vb: FloatBuffer = ByteBuffer.allocateDirect(coords.size * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(coords)
                position(0)
            }
        vb.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vb)
        vb.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vb)
    }

    private fun createMipmappedBitmapTexture(bmp: Bitmap): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
        return ids[0]
    }

    private fun createEmptyRgbaTexture(w: Int, h: Int): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
        return ids[0]
    }

    private fun createDepthRgMatteTexture(invDepth: FloatArray, matte: FloatArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) {
            val d16 = (invDepth[i].coerceIn(0f, 1f) * 65535f + 0.5f).toInt().coerceIn(0, 65535)
            buf.put(((d16 ushr 8) and 0xFF).toByte())
            buf.put((d16 and 0xFF).toByte())
            buf.put((matte[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put(0xFF.toByte())
        }
        buf.rewind()
        return uploadRgbaNearest(buf, w, h)
    }

    private fun createPackedDepthRgTexture(depthRgArgb: IntArray, matteBytes: ByteArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) {
            val px = depthRgArgb[i]
            buf.put(((px ushr 16) and 0xFF).toByte()) // depthHi
            buf.put(((px ushr 8) and 0xFF).toByte())  // depthLo
            buf.put(if (i < matteBytes.size) matteBytes[i] else 0)
            buf.put(0xFF.toByte())
        }
        buf.rewind()
        return uploadRgbaNearest(buf, w, h)
    }

    private fun uploadRgbaNearest(buf: ByteBuffer, w: Int, h: Int): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createByteRTextureNearest(bytes: ByteArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h).order(ByteOrder.nativeOrder())
        buf.put(bytes, 0, minOf(bytes.size, w * h))
        while (buf.position() < w * h) buf.put(0)
        buf.rewind()
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8, w, h, 0, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, buf)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
        return ids[0]
    }

    private fun createDefaultBrushTexture(): Int = createBrushTexture(ByteArray(4) { 128.toByte() }, 2, 2)

    private fun createBrushTexture(bytes: ByteArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h).order(ByteOrder.nativeOrder())
        buf.put(bytes, 0, minOf(bytes.size, w * h))
        while (buf.position() < w * h) buf.put(128.toByte())
        buf.rewind()
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_R8, w, h, 0, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, buf)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
        return ids[0]
    }

    private fun updateBrushSubImage(texId: Int, bytes: ByteArray, w: Int, h: Int) {
        val buf = ByteBuffer.allocateDirect(w * h).order(ByteOrder.nativeOrder())
        buf.put(bytes, 0, w * h)
        buf.rewind()
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexSubImage2D(GLES30.GL_TEXTURE_2D, 0, 0, 0, w, h, GLES30.GL_RED, GLES30.GL_UNSIGNED_BYTE, buf)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)
    }

    private fun createLut3DTexture(lut: CubeLutEngine.CubeLut3D): Int {
        val sz = lut.size
        val buf = ByteBuffer.allocateDirect(sz * sz * sz * 4).order(ByteOrder.nativeOrder())
        val tbl = lut.table
        var ptr = 0
        for (i in 0 until sz * sz * sz) {
            buf.put((tbl[ptr++].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put((tbl[ptr++].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put((tbl[ptr++].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put(0xFF.toByte())
        }
        buf.rewind()
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage3D(GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGBA8, sz, sz, sz, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createIdentityLut3D(): Int {
        val buf = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder())
        for (b in 0..1) for (g in 0..1) for (r in 0..1) {
            buf.put((r * 255).toByte())
            buf.put((g * 255).toByte())
            buf.put((b * 255).toByte())
            buf.put(0xFF.toByte())
        }
        buf.rewind()
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage3D(GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGBA8, 2, 2, 2, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createFbo(colorTex: Int): Int {
        val fbos = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbos[0])
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, colorTex, 0)
        return fbos[0]
    }

    private fun compileProgram(vertSrc: String, fragSrc: String): Int? {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertSrc) ?: return null
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragSrc) ?: run {
            GLES30.glDeleteShader(vs)
            return null
        }
        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vs)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        val status = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            GLES30.glDeleteProgram(prog)
            return null
        }
        return prog
    }

    private fun compileShader(type: Int, src: String): Int? {
        val sh = GLES30.glCreateShader(type)
        GLES30.glShaderSource(sh, src)
        GLES30.glCompileShader(sh)
        val status = IntArray(1)
        GLES30.glGetShaderiv(sh, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            GLES30.glDeleteShader(sh)
            return null
        }
        return sh
    }

    private class EglSession(
        val display: EGLDisplay,
        val context: EGLContext,
        val surface: EGLSurface
    ) {
        fun release() {
            runCatching {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                EGL14.eglDestroySurface(display, surface)
                EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }

        companion object {
            fun create(width: Int, height: Int): EglSession? = runCatching {
                val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
                if (display == EGL14.EGL_NO_DISPLAY) return null
                val ver = IntArray(2)
                if (!EGL14.eglInitialize(display, ver, 0, ver, 1)) return null
                val cfgAttribs = intArrayOf(
                    EGL14.EGL_RENDERABLE_TYPE, 0x0040, // EGL_OPENGL_ES3_BIT
                    EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE, 8,
                    EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8,
                    EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_NONE
                )
                val configs = arrayOfNulls<EGLConfig>(1)
                val numCfg = IntArray(1)
                if (!EGL14.eglChooseConfig(display, cfgAttribs, 0, configs, 0, 1, numCfg, 0) || numCfg[0] <= 0) {
                    EGL14.eglTerminate(display)
                    return null
                }
                val cfg = configs[0] ?: return null
                val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
                val ctx = EGL14.eglCreateContext(display, cfg, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
                if (ctx == EGL14.EGL_NO_CONTEXT) {
                    EGL14.eglTerminate(display)
                    return null
                }
                val surfAttribs = intArrayOf(
                    EGL14.EGL_WIDTH, width.coerceIn(1, 16),
                    EGL14.EGL_HEIGHT, height.coerceIn(1, 16),
                    EGL14.EGL_NONE
                )
                val surf = EGL14.eglCreatePbufferSurface(display, cfg, surfAttribs, 0)
                if (surf == EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroyContext(display, ctx)
                    EGL14.eglTerminate(display)
                    return null
                }
                if (!EGL14.eglMakeCurrent(display, surf, surf, ctx)) {
                    EGL14.eglDestroySurface(display, surf)
                    EGL14.eglDestroyContext(display, ctx)
                    EGL14.eglTerminate(display)
                    return null
                }
                EglSession(display, ctx, surf)
            }.getOrNull()
        }
    }
}
