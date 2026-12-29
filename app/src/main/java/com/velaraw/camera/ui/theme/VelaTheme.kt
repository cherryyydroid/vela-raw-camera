package com.velaraw.camera.ui.theme

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.velaraw.camera.data.AppThemeMode
import com.velaraw.camera.data.AtmosphericPalette
import com.velaraw.camera.data.ClearChemConfig

@Immutable
data class VelaColorPalette(
    val isDark: Boolean,
    val surfaceBackground: Color,
    val cardBackground: Color,
    val cardDivider: Color,
    val primaryText: Color,
    val secondaryText: Color,
    val sectionHeaderText: Color,
    val glassFill: Color,
    val glassActiveFill: Color,
    val rimLight: Color,
    val rimShadow: Color,
    val activeGreen: Color,
    val inactiveSwitchTrack: Color,
    val accentCyan: Color,
    val highlightRed: Color
)

@Immutable
data class VelaTypography(
    val displayTitle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 28.sp,
        letterSpacing = (-0.5).sp
    ),
    val sectionHeader: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 12.sp,
        letterSpacing = 0.8.sp
    ),
    val itemTitle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        letterSpacing = (-0.2).sp
    ),
    val itemSubtitle: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 13.sp,
        lineHeight = 17.sp
    ),
    val capsuleLabel: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 12.sp,
        letterSpacing = 0.4.sp
    ),
    val microTelemetry: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        letterSpacing = 0.3.sp,
        fontFeatureSettings = "tnum"
    ),
    val numericDial: TextStyle = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        letterSpacing = (-0.2).sp,
        fontFeatureSettings = "tnum"
    )
)

val LocalClearChem = staticCompositionLocalOf { ClearChemConfig() }
val LocalVelaColors = staticCompositionLocalOf { lightPalette(AtmosphericPalette()) }
val LocalVelaType = staticCompositionLocalOf { VelaTypography() }
val LocalAtmosphere = staticCompositionLocalOf { AtmosphericPalette() }

private fun lightPalette(atmosphere: AtmosphericPalette): VelaColorPalette {
    val wash = Color(atmosphere.lightWashArgb)
    return VelaColorPalette(
        isDark = false,
        surfaceBackground = wash.copy(alpha = 1f),
        cardBackground = Color.White.copy(alpha = 0.72f),
        cardDivider = Color(0x14000000),
        primaryText = Color(0xFF101318),
        secondaryText = Color(0xFF5D6472),
        sectionHeaderText = Color(0xFF6B7280),
        glassFill = Color(0x66FFFFFF),
        glassActiveFill = Color(0xCC12161E),
        rimLight = Color(0xCCFFFFFF),
        rimShadow = Color(0x1E000000),
        activeGreen = Color(0xFF34C759),
        inactiveSwitchTrack = Color(0xFFD5DAE1),
        accentCyan = Color(0xFF2EA8D8),
        highlightRed = Color(0xFFFF4F47)
    )
}

private fun darkPalette(atmosphere: AtmosphericPalette, pureBlack: Boolean): VelaColorPalette {
    val bg = if (pureBlack) Color.Black else Color(atmosphere.darkWashArgb)
    return VelaColorPalette(
        isDark = true,
        surfaceBackground = bg,
        cardBackground = if (pureBlack) Color(0xFF111317).copy(alpha = 0.90f) else Color(0xFF1D222B).copy(alpha = 0.68f),
        cardDivider = Color(0x1AFFFFFF),
        primaryText = Color(0xFFF5F7FA),
        secondaryText = Color(0xFFA0A9B8),
        sectionHeaderText = Color(0xFF8A94A6),
        glassFill = Color(0x2EFFFFFF),
        glassActiveFill = Color(0x660B0D12),
        rimLight = Color(0x66FFFFFF),
        rimShadow = Color(0x33000000),
        activeGreen = Color(0xFF34C759),
        inactiveSwitchTrack = Color(0xFF3A414E),
        accentCyan = Color(0xFF56D8FF),
        highlightRed = Color(0xFFFF5E54)
    )
}

@Composable
fun VelaRawTheme(
    clearChem: ClearChemConfig,
    atmosphere: AtmosphericPalette,
    content: @Composable () -> Unit
) {
    val colors = when (clearChem.themeMode) {
        AppThemeMode.DYNAMIC -> lightPalette(atmosphere)
        AppThemeMode.DARK -> darkPalette(atmosphere, pureBlack = false)
        AppThemeMode.PURE_BLACK -> darkPalette(atmosphere, pureBlack = true)
    }

    CompositionLocalProvider(
        LocalClearChem provides clearChem,
        LocalVelaColors provides colors,
        LocalVelaType provides VelaTypography(),
        LocalAtmosphere provides atmosphere,
        content = content
    )
}
