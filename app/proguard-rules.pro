# Keep ML Kit Subject Segmentation classes and native hooks
-keep class com.google.mlkit.** { *; }
-keep class com.google.android.gms.internal.mlkit_vision_subject_segmentation.** { *; }
-dontwarn com.google.mlkit.**

# Preserve ExifInterface reflection fields
-keepclassmembers class androidx.exifinterface.media.ExifInterface { *; }

# Keep ONNX Runtime JNI bridge classes for offline Depth Anything V2 model
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
