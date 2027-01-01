plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.velaraw.camera"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.velaraw.camera"
        minSdk = 31
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"

        vectorDrawables {
            useSupportLibrary = true
        }
    }

    flavorDimensions += "pkg"
    productFlavors {
        create("standard") {
            dimension = "pkg"
            resValue("string", "app_name", "Vela Raw")
        }
        create("aweme") {
            dimension = "pkg"
            applicationId = "com.ss.android.ugc.aweme"
            resValue("string", "app_name", "Vela Raw 64M")
        }
        create("snapcam") {
            dimension = "pkg"
            applicationId = "org.codeaurora.snapcam"
            resValue("string", "app_name", "Vela Raw Snap")
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            isDebuggable = true
            applicationIdSuffix = ""
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Fallback to debug signing so CI builds remain directly installable when no release keystore is configured.
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
        freeCompilerArgs += listOf(
            "-opt-in=kotlinx.coroutines.ExperimentalCoroutinesApi",
            "-opt-in=androidx.compose.animation.ExperimentalAnimationApi"
        )
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    androidResources {
        noCompress += listOf("onnx", "tflite", "cube")
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)

    // Pure Compose Foundation/UI/Animation — intentionally NO Material Design artifacts
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.foundation)
    implementation(libs.androidx.compose.animation)
    implementation(libs.androidx.compose.runtime)
    debugImplementation(libs.androidx.compose.ui.tooling)

    // Imaging, Palette & Metadata
    implementation(libs.androidx.palette.ktx)
    implementation(libs.androidx.exifinterface)
    implementation(libs.coil.compose)

    // Coroutines
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.coroutines.play.services)

    // On-device Portrait Subject Segmentation + Offline Monocular Depth (Depth Anything V2 Small Q8)
    implementation(libs.mlkit.subject.segmentation)
    implementation(libs.onnxruntime.android)

    // Android 14 Foreground WorkManager for crash/process-resilient MFSR & portrait rendering
    implementation(libs.androidx.work.runtime.ktx)

    // JVM Unit Tests
    testImplementation(libs.junit)
}
