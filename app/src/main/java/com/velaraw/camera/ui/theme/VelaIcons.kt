package com.velaraw.camera.ui.theme

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp

/**
 * Refined hairline minimalist vector icons built from scratch — zero Material Icons imports.
 */
object VelaIcons {

    private fun icon(name: String, block: ImageVector.Builder.() -> Unit): ImageVector {
        return ImageVector.Builder(
            name = name,
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f
        ).apply(block).build()
    }

    val Back: ImageVector by lazy {
        icon("Back") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.9f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(15f, 5f)
                lineTo(8f, 12f)
                lineTo(15f, 19f)
            }
        }
    }

    val Settings: ImageVector by lazy {
        icon("Settings") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(12f, 8.8f)
                arcToRelative(3.2f, 3.2f, 0f, true, false, 0f, 6.4f)
                arcToRelative(3.2f, 3.2f, 0f, true, false, 0f, -6.4f)
                moveTo(12f, 2.8f)
                lineTo(12f, 5.2f)
                moveTo(12f, 18.8f)
                lineTo(12f, 21.2f)
                moveTo(2.8f, 12f)
                lineTo(5.2f, 12f)
                moveTo(18.8f, 12f)
                lineTo(21.2f, 12f)
                moveTo(5.5f, 5.5f)
                lineTo(7.2f, 7.2f)
                moveTo(16.8f, 16.8f)
                lineTo(18.5f, 18.5f)
                moveTo(18.5f, 5.5f)
                lineTo(16.8f, 7.2f)
                moveTo(7.2f, 16.8f)
                lineTo(5.5f, 18.5f)
            }
        }
    }

    val FlashOff: ImageVector by lazy {
        icon("FlashOff") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(13.5f, 2.5f)
                lineTo(6.5f, 12.5f)
                lineTo(11.5f, 12.5f)
                lineTo(10.5f, 21.5f)
                lineTo(17.5f, 11.5f)
                lineTo(12.5f, 11.5f)
                close()
                moveTo(4f, 4f)
                lineTo(20f, 20f)
            }
        }
    }

    val FlashOn: ImageVector by lazy {
        icon("FlashOn") {
            path(
                fill = SolidColor(Color.White),
                stroke = SolidColor(Color.White),
                strokeLineWidth = 0.8f,
                strokeLineJoin = StrokeJoin.Round,
                pathFillType = PathFillType.NonZero
            ) {
                moveTo(13.5f, 2.5f)
                lineTo(6.2f, 12.8f)
                lineTo(11.5f, 12.8f)
                lineTo(10.5f, 21.5f)
                lineTo(17.8f, 11.2f)
                lineTo(12.5f, 11.2f)
                close()
            }
        }
    }

    val FlashAuto: ImageVector by lazy {
        icon("FlashAuto") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(12.2f, 3f)
                lineTo(6f, 12.5f)
                lineTo(10.6f, 12.5f)
                lineTo(9.8f, 20.8f)
                lineTo(16f, 11.3f)
                lineTo(11.4f, 11.3f)
                close()
                moveTo(16.2f, 20.5f)
                lineTo(18.2f, 14.5f)
                lineTo(20.2f, 20.5f)
                moveTo(16.9f, 18.7f)
                lineTo(19.5f, 18.7f)
            }
        }
    }

    val Histogram: ImageVector by lazy {
        icon("Histogram") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(3.5f, 18.5f)
                lineTo(20.5f, 18.5f)
                moveTo(5.5f, 18.5f)
                lineTo(5.5f, 13f)
                moveTo(9f, 18.5f)
                lineTo(9f, 8.5f)
                moveTo(12.5f, 18.5f)
                lineTo(12.5f, 6f)
                moveTo(16f, 18.5f)
                lineTo(16f, 10.5f)
                moveTo(19f, 18.5f)
                lineTo(19f, 14.5f)
            }
        }
    }

    val Sliders: ImageVector by lazy {
        icon("Sliders") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round
            ) {
                moveTo(4f, 7f)
                lineTo(20f, 7f)
                moveTo(4f, 12f)
                lineTo(20f, 12f)
                moveTo(4f, 17f)
                lineTo(20f, 17f)
            }
            path(
                fill = SolidColor(Color.White)
            ) {
                moveTo(9f, 4.7f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, 4.6f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, -4.6f)
                moveTo(15.5f, 9.7f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, 4.6f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, -4.6f)
                moveTo(10.5f, 14.7f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, 4.6f)
                arcToRelative(2.3f, 2.3f, 0f, true, false, 0f, -4.6f)
            }
        }
    }

    val Aperture: ImageVector by lazy {
        icon("Aperture") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.65f,
                strokeLineCap = StrokeCap.Round
            ) {
                moveTo(12f, 3f)
                arcToRelative(9f, 9f, 0f, true, false, 0f, 18f)
                arcToRelative(9f, 9f, 0f, true, false, 0f, -18f)
                moveTo(14.3f, 8.2f)
                lineTo(19.9f, 12f)
                moveTo(9.7f, 8.2f)
                lineTo(15.2f, 4.1f)
                moveTo(8.2f, 12.8f)
                lineTo(8.2f, 5.2f)
                moveTo(10.2f, 15.8f)
                lineTo(4.2f, 12f)
                moveTo(14.2f, 15.8f)
                lineTo(8.8f, 19.9f)
                moveTo(15.8f, 11.2f)
                lineTo(15.8f, 18.8f)
            }
        }
    }

    val SparkGlass: ImageVector by lazy {
        icon("SparkGlass") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(12f, 3.2f)
                lineTo(14.4f, 9.6f)
                lineTo(20.8f, 12f)
                lineTo(14.4f, 14.4f)
                lineTo(12f, 20.8f)
                lineTo(9.6f, 14.4f)
                lineTo(3.2f, 12f)
                lineTo(9.6f, 9.6f)
                close()
            }
        }
    }

    val Share: ImageVector by lazy {
        icon("Share") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(12f, 3.8f)
                lineTo(12f, 14.8f)
                moveTo(8.2f, 7.6f)
                lineTo(12f, 3.8f)
                lineTo(15.8f, 7.6f)
                moveTo(5.5f, 12.2f)
                lineTo(5.5f, 19f)
                arcToRelative(1.5f, 1.5f, 0f, false, false, 1.5f, 1.5f)
                lineTo(17f, 20.5f)
                arcToRelative(1.5f, 1.5f, 0f, false, false, 1.5f, -1.5f)
                lineTo(18.5f, 12.2f)
            }
        }
    }

    val Trash: ImageVector by lazy {
        icon("Trash") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(4.5f, 7f)
                lineTo(19.5f, 7f)
                moveTo(9.2f, 7f)
                lineTo(9.2f, 4.6f)
                arcToRelative(1f, 1f, 0f, false, true, 1f, -1f)
                lineTo(13.8f, 3.6f)
                arcToRelative(1f, 1f, 0f, false, true, 1f, 1f)
                lineTo(14.8f, 7f)
                moveTo(6.5f, 7f)
                lineTo(7.4f, 19.2f)
                arcToRelative(1.5f, 1.5f, 0f, false, false, 1.5f, 1.4f)
                lineTo(15.1f, 20.6f)
                arcToRelative(1.5f, 1.5f, 0f, false, false, 1.5f, -1.4f)
                lineTo(17.5f, 7f)
            }
        }
    }

    val RawSensor: ImageVector by lazy {
        icon("RawSensor") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(4f, 7.5f)
                arcToRelative(2f, 2f, 0f, false, true, 2f, -2f)
                lineTo(18f, 5.5f)
                arcToRelative(2f, 2f, 0f, false, true, 2f, 2f)
                lineTo(20f, 16.5f)
                arcToRelative(2f, 2f, 0f, false, true, -2f, 2f)
                lineTo(6f, 18.5f)
                arcToRelative(2f, 2f, 0f, false, true, -2f, -2f)
                close()
                moveTo(9f, 9f)
                lineTo(9f, 15f)
                moveTo(12f, 9f)
                lineTo(12f, 15f)
                moveTo(15f, 9f)
                lineTo(15f, 15f)
                moveTo(8f, 12f)
                lineTo(16f, 12f)
            }
        }
    }

    val Compare: ImageVector by lazy {
        icon("Compare") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(12f, 3.5f)
                lineTo(12f, 20.5f)
                moveTo(4.5f, 8f)
                lineTo(4.5f, 16f)
                arcToRelative(2f, 2f, 0f, false, false, 2f, 2f)
                lineTo(9.5f, 18f)
                moveTo(19.5f, 8f)
                lineTo(19.5f, 16f)
                arcToRelative(2f, 2f, 0f, false, true, -2f, 2f)
                lineTo(14.5f, 18f)
                moveTo(6.5f, 6f)
                lineTo(9.5f, 6f)
                moveTo(14.5f, 6f)
                lineTo(17.5f, 6f)
            }
        }
    }

    val Check: ImageVector by lazy {
        icon("Check") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 2.0f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(5.5f, 12.5f)
                lineTo(10f, 17f)
                lineTo(18.5f, 7.5f)
            }
        }
    }

    val Reset: ImageVector by lazy {
        icon("Reset") {
            path(
                stroke = SolidColor(Color.White),
                strokeLineWidth = 1.7f,
                strokeLineCap = StrokeCap.Round,
                strokeLineJoin = StrokeJoin.Round
            ) {
                moveTo(5f, 12f)
                arcToRelative(7f, 7f, 0f, true, false, 2.2f, -5.1f)
                moveTo(5f, 5.5f)
                lineTo(5f, 9f)
                lineTo(8.5f, 9f)
            }
        }
    }
}
