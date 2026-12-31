package com.velaraw.camera.gpu

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import com.velaraw.camera.color.CubeLutEngine
import com.velaraw.camera.color.LumoColorEngine
import com.velaraw.camera.portrait.BokehRenderer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Headless **OpenGL ES 3.0 Offscreen EGL** GPU accelerator tuned for **Qualcomm Adreno 619**:
 *
 * 1. **Pass 1 — Occlusion-Aware Linear-RGB Optical Disc Bokeh Shader** (at <= 1536px long edge):
 *    - 29-tap golden-angle optical aperture disc in true linear RGB with specular highlight bloom.
 *    - Strict background isolation (subject pixels never bleed halos outward into background).
 *    - Scatters foreground occluders closer than `focalDepth` smoothly over sharp subject edges.
 *    - Stores foreground scatter coverage in output alpha channel so full-res 24MP compositing keeps
 *      foreground edges softly feathered over razor-sharp 24MP Level-0 subject pixels.
 * 2. **Pass 2 — Hardware `GL_TEXTURE_3D` Dual `.cube` 3D LUT Grading Shader** (tiled `<= 1536px`
 *    so it never overflows `GL_MAX_TEXTURE_SIZE` and finishes 24MP `4242×5656` in < 1s on Adreno 619):
 *    - Applies Stage A 48-zone residual WB + masked Dual `33³`/`64³` `.cube` 3D LUTs strictly to
 *      **sRGB gamma-encoded `[0..1]`** pixels using `lutIntensity` (ZERO formula double-grading!).
 *
 * Every method cleanly tears down EGL/GLES resources and returns `null` on any driver error so
 * callers seamlessly fall back to parallel multi-core CPU strips without ever failing a save.
 */
object GlesPortraitProcessor {

    private const val TILE_SIZE = 1536

    private val QUAD_COORDS = floatArrayOf(
        -1f, -1f, 0f, 0f,
         1f, -1f, 1f, 0f,
        -1f,  1f, 0f, 1f,
         1f,  1f, 1f, 1f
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

    private const val BOKEH_FRAG_SHADER = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColor;
uniform sampler2D uDepthMatte; // R = inverseDepth [0..1], G = subjectMatte [0..1]
uniform vec2 uTexelSize;
uniform float uFocalDepth;
uniform float uDeadZone;
uniform float uCocGain;
uniform float uMaxRadiusPx;
uniform float uBlurActive;
out vec4 fragColor;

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
float highlightGain(float lum) {
    if (lum <= 0.72) return 1.0;
    float e = (lum - 0.72) / 0.28;
    return 1.0 + e * e * 2.6;
}
float signedCocFn(float z, float alpha) {
    if (uBlurActive <= 0.01) return 0.0;
    float delta = z - uFocalDepth;
    if (alpha >= 0.72 && delta <= uDeadZone * 1.6) return 0.0;
    float ad = abs(delta);
    if (ad <= uDeadZone) return 0.0;
    float mag = clamp((ad - uDeadZone) * uCocGain, 0.0, 1.0);
    float sm = mag * mag * (3.0 - 2.0 * mag);
    if (delta > 0.0) {
        return clamp(sm * 0.82 * (1.0 - alpha), 0.0, 1.0);
    }
    return -clamp(sm * (1.0 - alpha * 0.85), 0.0, 1.0);
}

void main() {
    vec3 centerSrgb = texture(uColor, vUv).rgb;
    vec3 centerLin = srgbToLinear(centerSrgb);
    vec2 dm = texture(uDepthMatte, vUv).rg;
    float z = dm.r;
    float rawAlpha = clamp(dm.g, 0.0, 1.0);
    float alpha = smoothstep(0.10, 0.90, rawAlpha);
    float coc = signedCocFn(z, rawAlpha);

    float bgCoc = clamp(-coc, 0.0, 1.0);
    float bgRad = bgCoc * uMaxRadiusPx;
    vec3 bgLin = centerLin;

    // 28 golden-angle optical aperture disc taps
    const float GOLDEN = 2.39996323;
    if (bgRad >= 0.75 && alpha < 0.985) {
        vec3 acc = vec3(0.0);
        float wSum = 0.0;
        float selfW = (1.0 - smoothstep(0.18, 0.72, rawAlpha)) * (coc < -0.02 ? 1.0 : 0.12 * (1.0 - rawAlpha));
        if (selfW > 0.001) {
            float lum = dot(centerLin, vec3(0.2126, 0.7152, 0.0722));
            float w = selfW * highlightGain(lum);
            acc += centerLin * w;
            wSum += w;
        }
        for (int i = 0; i < 28; i++) {
            float frac = sqrt((float(i) + 0.5) / 28.0);
            float ang = float(i) * GOLDEN;
            vec2 off = vec2(cos(ang), sin(ang)) * (frac * bgRad) * uTexelSize;
            vec2 suv = clamp(vUv + off, vec2(0.0), vec2(1.0));
            vec2 sdm = texture(uDepthMatte, suv).rg;
            float sa = clamp(sdm.g, 0.0, 1.0);
            float sc = signedCocFn(sdm.r, sa);
            float mW = (1.0 - smoothstep(0.18, 0.72, sa)) * (sc < -0.02 ? 1.0 : 0.12 * (1.0 - sa));
            if (mW <= 0.001) continue;
            vec3 sLin = srgbToLinear(texture(uColor, suv).rgb);
            float sLum = dot(sLin, vec3(0.2126, 0.7152, 0.0722));
            float tw = exp(-frac * frac * 0.28) * mW * highlightGain(sLum);
            acc += sLin * tw;
            wSum += tw;
        }
        if (wSum > 0.0001) bgLin = acc / wSum;
    }

    vec3 compLin = mix(bgLin, centerLin, alpha);
    if (abs(coc) < 0.01 && alpha < 0.10) compLin = centerLin;

    // Layer 3: Scatter closer foreground occluders smoothly over sharp subject edges
    float fgSearchRad = max(1.0, uMaxRadiusPx * 0.65);
    float fgCov = 0.0;
    if (alpha > 0.05 || coc > 0.05) {
        vec3 fgAcc = vec3(0.0);
        float fgWSum = 0.0;
        float fgA = 0.0;
        for (int i = 0; i < 28; i++) {
            float frac = sqrt((float(i) + 0.5) / 28.0);
            float ang = float(i) * GOLDEN;
            vec2 off = vec2(cos(ang), sin(ang)) * (frac * fgSearchRad) * uTexelSize;
            vec2 suv = clamp(vUv + off, vec2(0.0), vec2(1.0));
            vec2 sdm = texture(uDepthMatte, suv).rg;
            float sa = clamp(sdm.g, 0.0, 1.0);
            float sc = signedCocFn(sdm.r, sa);
            float fMask = (sc > 0.06 && sa < 0.35) ? clamp(sc, 0.0, 1.0) : 0.0;
            if (fMask <= 0.04) continue;
            float reach = fMask * 0.95;
            if (frac <= reach) {
                float feather = smoothstep(reach, reach * 0.25, frac);
                float tw = exp(-frac * frac * 0.28) * feather * fMask;
                vec3 sLin = srgbToLinear(texture(uColor, suv).rgb);
                float spec = highlightGain(dot(sLin, vec3(0.2126, 0.7152, 0.0722)));
                fgAcc += sLin * tw * spec;
                fgWSum += tw * spec;
                fgA += feather * fMask * 0.09;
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

    private const val LUT_FRAG_SHADER = """#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUv;
uniform sampler2D uTileRgb;      // sRGB gamma-encoded [0..1]
uniform sampler2D uMatteFull;    // R = subjectMatte [0..1] (full-image UVs mapped via tile box)
uniform sampler2D uWbGrid;       // RG = normalized residual WB gain [0.5..1.5] packed as (gain-0.5)
uniform sampler3D uSubjectLut;
uniform sampler3D uBgLut;
uniform vec2 uTileOriginNorm;
uniform vec2 uTileScaleNorm;
uniform float uSubjLutScale;
uniform float uSubjLutBias;
uniform float uBgLutScale;
uniform float uBgLutBias;
uniform float uIntensity;
uniform float uHasMatte;
out vec4 fragColor;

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

void main() {
    vec3 srgb = texture(uTileRgb, vUv).rgb;
    vec2 fullUv = uTileOriginNorm + vUv * uTileScaleNorm;

    // Stage A 48-zone residual WB balance (stored centered at 0.5 -> [0.5..1.5] gain)
    vec2 wbEnc = texture(uWbGrid, fullUv).rg;
    vec2 wbGain = clamp(wbEnc + vec2(0.5), vec2(0.75), vec2(1.30));
    vec3 lin = srgbToLinear(srgb);
    lin.r *= wbGain.r;
    lin.b *= wbGain.g;
    vec3 wbSrgb = linearToSrgb(clamp(lin, 0.0, 1.0));

    float m = (uHasMatte > 0.5) ? texture(uMatteFull, fullUv).r : 0.0;
    float subjMix = smoothstep(0.18, 0.82, clamp(m, 0.0, 1.0));

    // Hardware trilinear 3D texture fetch on sRGB gamma-encoded [0..1] pixels (half-texel centered!)
    vec3 subCoord = wbSrgb * uSubjLutScale + vec3(uSubjLutBias);
    vec3 bgCoord = wbSrgb * uBgLutScale + vec3(uBgLutBias);
    vec3 subOut = texture(uSubjectLut, subCoord).rgb;
    vec3 bgOut = texture(uBgLut, bgCoord).rgb;
    vec3 lutOut = mix(bgOut, subOut, subjMix);

    vec3 finalSrgb = clamp(mix(wbSrgb, lutOut, clamp(uIntensity, 0.0, 1.0)), 0.0, 1.0);
    fragColor = vec4(finalSrgb, 1.0);
}
"""

    /**
     * Renders the occlusion-aware linear-RGB bokeh field (<= 1536px) on Adreno 619 GPU, returning
     * `(bokehSrgbBitmap, fgCoverageByteMask)` — or `null` if EGL/GLES30 is unavailable.
     */
    fun renderBokehFieldGles30(
        workSrc: Bitmap,
        invDepth: FloatArray,
        subjectMatte: FloatArray,
        focalDepth: Float,
        fStop: Float,
        maxRadiusPx: Int
    ): Pair<Bitmap, ByteArray>? {
        val w = workSrc.width
        val h = workSrc.height
        if (w <= 0 || h <= 0 || invDepth.size < w * h || subjectMatte.size < w * h) return null

        val egl = EglSession.create(w, h) ?: return null
        var prog = 0
        var texColor = 0
        var texDM = 0
        var texOut = 0
        var fbo = 0
        return try {
            prog = compileProgram(VERT_SHADER, BOKEH_FRAG_SHADER) ?: return null
            texColor = createRgbaBitmapTexture(workSrc)
            texDM = createDepthMatteTexture(invDepth, subjectMatte, w, h)
            texOut = createEmptyRgbaTexture(w, h)
            fbo = createFbo(texOut)

            val blurFactor = BokehRenderer.apertureToBlurFactor(fStop)
            val deadZone = BokehRenderer.dofDeadZoneForAperture(fStop) * 0.85f
            val gain = BokehRenderer.cocApertureGain(fStop) * 1.15f

            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
            GLES30.glViewport(0, 0, w, h)
            GLES30.glUseProgram(prog)
            bindQuad(prog)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texColor)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uColor"), 0)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texDM)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uDepthMatte"), 1)

            GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTexelSize"), 1f / w, 1f / h)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uFocalDepth"), focalDepth)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uDeadZone"), deadZone)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uCocGain"), gain)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uMaxRadiusPx"), maxRadiusPx.toFloat())
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBlurActive"), blurFactor)

            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

            val readBuf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
            GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuf)
            readBuf.rewind()
            val err = GLES30.glGetError()
            if (err != GLES30.GL_NO_ERROR) return null

            val outPx = IntArray(w * h)
            val fgCov = ByteArray(w * h)
            for (i in 0 until w * h) {
                val r = readBuf.get().toInt() and 0xFF
                val g = readBuf.get().toInt() and 0xFF
                val b = readBuf.get().toInt() and 0xFF
                val a = readBuf.get().toInt() and 0xFF
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                fgCov[i] = a.toByte()
            }
            val outBmp = Bitmap.createBitmap(outPx, w, h, Bitmap.Config.ARGB_8888)
            outBmp to fgCov
        } catch (_: Throwable) {
            null
        } finally {
            deleteResources(prog, fbo, intArrayOf(texColor, texDM, texOut))
            egl.release()
        }
    }

    /**
     * Applies Stage A 48-zone residual WB + masked Dual `.cube` 3D LUTs on the Adreno 619 GPU via
     * hardware `GL_TEXTURE_3D` in `<= 1536×1536` tiles (handles 24MP `4242×5656` in < 1s!).
     * Returns a newly allocated graded `ARGB_8888` Bitmap (leaves [srcBitmap] untouched so RAW
     * and LUMO JPEGs can encode concurrently!), or `null` if EGL/GLES30 fails.
     */
    fun applyDualCubeLutsGles30(
        srcBitmap: Bitmap,
        wbGrid: LumoColorEngine.SpatialWbGrid,
        subjectMatte: FloatArray?,
        matteW: Int,
        matteH: Int,
        subjectLut: CubeLutEngine.CubeLut3D,
        backgroundLut: CubeLutEngine.CubeLut3D,
        lutIntensity: Float
    ): Bitmap? {
        val fullW = srcBitmap.width
        val fullH = srcBitmap.height
        if (fullW <= 0 || fullH <= 0) return null

        val maxTex = TILE_SIZE
        val egl = EglSession.create(minOf(fullW, maxTex), minOf(fullH, maxTex)) ?: return null
        var prog = 0
        var texSubjLut = 0
        var texBgLut = 0
        var texWb = 0
        var texMatte = 0
        var texTileIn = 0
        var texTileOut = 0
        var fbo = 0
        var outBitmap: Bitmap? = null
        return try {
            prog = compileProgram(VERT_SHADER, LUT_FRAG_SHADER) ?: return null
            texSubjLut = createLut3DTexture(subjectLut)
            texBgLut = createLut3DTexture(backgroundLut)
            texWb = createWbGridTexture(wbGrid)
            val hasMatte = subjectMatte != null && matteW > 0 && matteH > 0 && subjectMatte.size >= matteW * matteH
            texMatte = if (hasMatte) createSingleChannelFloatTexture(subjectMatte!!, matteW, matteH) else createSingleChannelFloatTexture(FloatArray(4), 2, 2)

            outBitmap = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)
            val bufCapacity = minOf(fullW, maxTex) * minOf(fullH, maxTex) * 4
            val readBuf = ByteBuffer.allocateDirect(bufCapacity).order(ByteOrder.nativeOrder())

            GLES30.glUseProgram(prog)
            val subjScale = (subjectLut.size - 1f) / subjectLut.size.toFloat()
            val subjBias = 0.5f / subjectLut.size.toFloat()
            val bgScale = (backgroundLut.size - 1f) / backgroundLut.size.toFloat()
            val bgBias = 0.5f / backgroundLut.size.toFloat()

            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSubjLutScale"), subjScale)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uSubjLutBias"), subjBias)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBgLutScale"), bgScale)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uBgLutBias"), bgBias)
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uIntensity"), lutIntensity.coerceIn(0f, 1f))
            GLES30.glUniform1f(GLES30.glGetUniformLocation(prog, "uHasMatte"), if (hasMatte) 1f else 0f)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texMatte)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uMatteFull"), 1)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texWb)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uWbGrid"), 2)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE3)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, texSubjLut)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uSubjectLut"), 3)

            GLES30.glActiveTexture(GLES30.GL_TEXTURE4)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, texBgLut)
            GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uBgLut"), 4)

            var ty = 0
            while (ty < fullH) {
                val th = minOf(maxTex, fullH - ty)
                var tx = 0
                while (tx < fullW) {
                    val tw = minOf(maxTex, fullW - tx)
                    val tileBmp = Bitmap.createBitmap(srcBitmap, tx, ty, tw, th)
                    try {
                        if (texTileIn != 0) GLES30.glDeleteTextures(1, intArrayOf(texTileIn), 0)
                        if (texTileOut != 0) GLES30.glDeleteTextures(1, intArrayOf(texTileOut), 0)
                        if (fbo != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(fbo), 0)

                        texTileIn = createRgbaBitmapTexture(tileBmp)
                        texTileOut = createEmptyRgbaTexture(tw, th)
                        fbo = createFbo(texTileOut)
                    } finally {
                        if (tileBmp !== srcBitmap && !tileBmp.isRecycled) tileBmp.recycle()
                    }

                    GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo)
                    GLES30.glViewport(0, 0, tw, th)
                    bindQuad(prog)

                    GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texTileIn)
                    GLES30.glUniform1i(GLES30.glGetUniformLocation(prog, "uTileRgb"), 0)

                    GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileOriginNorm"), tx.toFloat() / fullW, ty.toFloat() / fullH)
                    GLES30.glUniform2f(GLES30.glGetUniformLocation(prog, "uTileScaleNorm"), tw.toFloat() / fullW, th.toFloat() / fullH)

                    GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

                    readBuf.clear()
                    readBuf.limit(tw * th * 4)
                    GLES30.glReadPixels(0, 0, tw, th, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuf)
                    readBuf.rewind()
                    if (GLES30.glGetError() != GLES30.GL_NO_ERROR) {
                        outBitmap?.recycle()
                        return null
                    }
                    val tileOutPx = IntArray(tw * th)
                    for (i in 0 until tw * th) {
                        val r = readBuf.get().toInt() and 0xFF
                        val g = readBuf.get().toInt() and 0xFF
                        val b = readBuf.get().toInt() and 0xFF
                        readBuf.get() // skip A
                        tileOutPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    outBitmap.setPixels(tileOutPx, 0, tw, tx, ty, tw, th)
                    tx += tw
                }
                ty += th
            }
            outBitmap
        } catch (_: Throwable) {
            outBitmap?.let { if (!it.isRecycled) it.recycle() }
            null
        } finally {
            deleteResources(prog, fbo, intArrayOf(texSubjLut, texBgLut, texWb, texMatte, texTileIn, texTileOut))
            egl.release()
        }
    }

    // ------------------------------------------------------------------
    // Headless EGL14 pbuffer context & GLES 3.0 texture helpers
    // ------------------------------------------------------------------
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

    private fun bindQuad(prog: Int) {
        val vb: FloatBuffer = ByteBuffer.allocateDirect(QUAD_COORDS.size * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(QUAD_COORDS)
                position(0)
            }
        vb.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vb)
        vb.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vb)
    }

    private fun createRgbaBitmapTexture(bmp: Bitmap): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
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

    private fun createDepthMatteTexture(invDepth: FloatArray, matte: FloatArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) {
            buf.put((invDepth[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put((matte[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
            buf.put(0)
            buf.put(0xFF.toByte())
        }
        buf.rewind()
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createSingleChannelFloatTexture(data: FloatArray, w: Int, h: Int): Int {
        val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) {
            val v = (data[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            buf.put(v); buf.put(v); buf.put(v); buf.put(0xFF.toByte())
        }
        buf.rewind()
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
    }

    private fun createWbGridTexture(grid: LumoColorEngine.SpatialWbGrid): Int {
        val w = grid.cols
        val h = grid.rows
        val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        for (i in 0 until w * h) {
            val gr = ((grid.rResidualGain[i] - 0.5f).coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            val gb = ((grid.bResidualGain[i] - 0.5f).coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            buf.put(gr); buf.put(gb); buf.put(0); buf.put(0xFF.toByte())
        }
        buf.rewind()
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
        return ids[0]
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

    private fun createFbo(colorTex: Int): Int {
        val fbos = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbos[0])
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, colorTex, 0)
        return fbos[0]
    }

    private fun deleteResources(prog: Int, fbo: Int, textures: IntArray) {
        if (fbo != 0) runCatching { GLES30.glDeleteFramebuffers(1, intArrayOf(fbo), 0) }
        val nonZero = textures.filter { it != 0 }.toIntArray()
        if (nonZero.isNotEmpty()) runCatching { GLES30.glDeleteTextures(nonZero.size, nonZero, 0) }
        if (prog != 0) runCatching { GLES30.glDeleteProgram(prog) }
    }
}
